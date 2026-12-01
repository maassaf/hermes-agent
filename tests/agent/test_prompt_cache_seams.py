"""Context-engine cache seams: a breakpoint on the part an engine keeps stable across rewrites.

A context engine that rewrites the request after the system prompt (a summary layer, a compaction)
leaves content before the rewrite byte-identical. Anthropic writes cache entries only at breakpoints
and looks back at most 20 blocks from each one, and the planner marks only the system prompt and the
last messages, so that content is written again. ``ContextEngine.cache_seams`` names it; the planner
marks it on every request, so the next rewrite reads it and writes only what follows.

The ``_Cache`` below models the documented rules (writes at breakpoints, 20-position lookback,
prefix hashing), so the tests check the cost, not only where the markers land.
"""

import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import prompt_cache_boundary
from agent.context_compressor import ContextCompressor
from agent.prompt_caching import (
    _count_cache_markers,
    apply_anthropic_cache_control,
    build_prompt_cache_plan,
    strip_anthropic_cache_control,
)
from agent.turn_request_assembly import plan_request_cache

STATIC = "You are Hermes. " * 40
SYSTEM = STATIC + "Today is Sunday. Memory: short. " * 10
TOOLS = [{"name": "crumb", "description": "open a crumb", "input_schema": {"type": "object"}}]
NO_SEAMS: frozenset[str] = frozenset()


@pytest.fixture(autouse=True)
def _isolated_prefixes():
    with prompt_cache_boundary._lock:
        prompt_cache_boundary._prefixes.clear()
    yield


def _segment(name: str, size: int) -> str:
    return f"[{name}] " + " ".join(f"{name}-crumb-{i}" for i in range(size))


def _turns(start: int, end: int) -> list[dict]:
    out: list[dict] = []
    for n in range(start, end):
        out.append({"role": "user", "content": f"question {n} " + "detail " * 50})
        out.append({"role": "assistant", "content": f"answer {n} " + "result " * 50})
    return out


def _rewritten(segments: list[str], first_kept: str, kept: list[dict]) -> list[dict]:
    """A summarising engine's output: system | [layer segments..., first kept user text] | kept turns."""
    layer = [{"type": "text", "text": s} for s in segments]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [*layer, {"type": "text", "text": first_kept}]}, *kept]


def _markers(messages: list[dict]) -> list[tuple[int, int | None]]:
    found = []
    for i, m in enumerate(messages):
        if "cache_control" in m:
            found.append((i, None))
        if isinstance(m.get("content"), list):
            found += [(i, j) for j, p in enumerate(m["content"]) if isinstance(p, dict) and "cache_control" in p]
    return found


class _Cache:
    """Anthropic's documented cache rules, small: entries are written only at breakpoints (one per
    prefix), a breakpoint reads the longest prefix whose entry lies within 20 positions at or before
    it, and the hash is cumulative (a changed block changes every later prefix)."""

    LOOKBACK = 20

    def __init__(self):
        self.entries: set[str] = set()

    @staticmethod
    def blocks(messages: list[dict], tools: list[dict] | None = None) -> list[tuple[str, bool]]:
        out = [(json.dumps({k: v for k, v in t.items() if k != "cache_control"}, sort_keys=True), "cache_control" in t)
               for t in tools or []]
        for m in messages:
            content = m.get("content")
            parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            for p in parts:
                out.append((m["role"] + ":" + p.get("text", ""), "cache_control" in p or "cache_control" in m))
        return out

    def send(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[int, int]:
        """(tokens read, tokens written) for one request; ~4 characters a token."""
        blocks = self.blocks(messages, tools)
        digests, h = [], hashlib.sha256()
        for text, _ in blocks:
            h.update(text.encode())
            digests.append(h.copy().hexdigest())
        sizes = [len(text) // 4 for text, _ in blocks]
        breakpoints = [i for i, (_, marked) in enumerate(blocks) if marked]
        read_to = -1
        for bp in breakpoints:
            for q in range(bp, max(-1, bp - self.LOOKBACK), -1):
                if digests[q] in self.entries:
                    read_to = max(read_to, q)
                    break
        last = breakpoints[-1] if breakpoints else -1
        for bp in breakpoints:
            self.entries.add(digests[bp])
        return sum(sizes[: read_to + 1]), sum(sizes[read_to + 1: last + 1])


# ── Layout ──────────────────────────────────────────────────────────────────


def test_without_seams_the_layout_is_unchanged():
    messages = _rewritten([_segment("a", 50)], "first kept", _turns(0, 3))
    planned = apply_anthropic_cache_control(copy.deepcopy(messages), static_system_prefix=STATIC)
    assert _markers(planned) == [(0, 0), (0, 1), (6, 0), (7, 0)]


def test_seam_takes_one_rolling_marker_with_a_static_prefix():
    seg = _segment("a", 50)
    messages = _rewritten([seg], "first kept", _turns(0, 3))
    planned = apply_anthropic_cache_control(copy.deepcopy(messages), static_system_prefix=STATIC,
                                            seams=frozenset({seg}))
    # static prefix, system end, the seam, the last message
    assert _markers(planned) == [(0, 0), (0, 1), (1, 0), (7, 0)]
    assert _count_cache_markers(planned, []) == 4


def test_without_a_static_prefix_two_rolling_markers_remain():
    seg = _segment("a", 50)
    planned = apply_anthropic_cache_control(_rewritten([seg], "first kept", _turns(0, 3)), seams=frozenset({seg}))
    assert _markers(planned) == [(0, 0), (1, 0), (6, 0), (7, 0)]


def test_the_latest_seams_win_and_the_budget_holds():
    segs = [_segment(n, 20) for n in "abcd"]
    planned = apply_anthropic_cache_control(_rewritten(segs, "first kept", _turns(0, 2)), seams=frozenset(segs))
    assert _count_cache_markers(planned, []) == 4
    assert [(i, j) for i, j in _markers(planned) if i == 1] == [(1, 2), (1, 3)]  # c and d, not a and b


def test_a_seam_never_double_marks_the_last_block():
    seg = _segment("a", 50)
    messages = [{"role": "system", "content": SYSTEM}, *_turns(0, 2), {"role": "user", "content": seg}]
    planned = apply_anthropic_cache_control(messages, seams=frozenset({seg}))
    assert _count_cache_markers(planned, []) == 4
    assert _markers(planned) == [(0, 0), (3, 0), (4, 0), (5, 0)]  # the seam is the last block, marked once


def test_tool_results_never_carry_a_seam():
    seg = _segment("a", 50)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function",
                                                                       "function": {"name": "x", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": seg},
                {"role": "user", "content": "next"}]
    planned = apply_anthropic_cache_control(copy.deepcopy(messages), native_anthropic=True, seams=frozenset({seg}))
    assert planned == apply_anthropic_cache_control(copy.deepcopy(messages), native_anthropic=True)  # the old layout


def test_native_tool_cache_layout_gives_the_seam_one_of_two_message_markers():
    seg = _segment("a", 50)
    plan = build_prompt_cache_plan(_rewritten([seg], "first kept", _turns(0, 3)), TOOLS, native_anthropic=True,
                                   static_system_prefix=STATIC, direct_native_tool_cache=True,
                                   seams=frozenset({seg}))
    assert "cache_control" in plan.tools[-1]
    assert _markers(plan.messages) == [(0, 0), (1, 0), (7, 0)]
    assert _count_cache_markers(plan.messages, plan.tools) == 4


def test_strip_keeps_a_seam_split_and_replanning_is_byte_identical():
    seg = _segment("a", 50)
    seams = frozenset({seg})
    messages = _rewritten([seg], "first kept", _turns(0, 1))
    first = apply_anthropic_cache_control(copy.deepcopy(messages), static_system_prefix=STATIC, seams=seams)
    stripped = strip_anthropic_cache_control(copy.deepcopy(first), seams)
    assert stripped[1]["content"] == messages[1]["content"]  # two parts, not joined into a string
    again = apply_anthropic_cache_control(stripped, static_system_prefix=STATIC, seams=seams)
    assert again == first


def test_planning_never_mutates_the_callers_messages():
    seg = _segment("a", 50)
    messages = _rewritten([seg], "first kept", _turns(0, 2))
    before = copy.deepcopy(messages)
    apply_anthropic_cache_control(messages, static_system_prefix=STATIC, seams=frozenset({seg}))
    assert messages == before


# ── Cost across a rewrite ───────────────────────────────────────────────────


def _rewrite_cost(use_seams: bool) -> tuple[int, int]:
    """Write tokens of the request after a rewrite, and of a later steady request.

    Before: layer [a], kept turns 0..6. The rewrite appends segment b (summarising turns 0..2) and keeps
    turns 3..6 exact, so the kept turns move: that rewrite is the floor no layout avoids.
    """
    cache = _Cache()
    a, b = _segment("a", 400), _segment("b", 100)
    seams_before = frozenset({a}) if use_seams else NO_SEAMS
    seams_after = frozenset({a, b}) if use_seams else NO_SEAMS
    before = _rewritten([a], "first kept", _turns(0, 6))
    for extra in range(3):  # warm the cache between rewrites
        cache.send(apply_anthropic_cache_control(before + _turns(10, 10 + extra), static_system_prefix=STATIC,
                                                 seams=seams_before))
    after = _rewritten([a, b], "first kept", _turns(3, 6))
    _, rewrite_write = cache.send(apply_anthropic_cache_control(copy.deepcopy(after), static_system_prefix=STATIC,
                                                                seams=seams_after))
    _, steady_write = cache.send(apply_anthropic_cache_control(after + _turns(10, 11), static_system_prefix=STATIC,
                                                               seams=seams_after))
    return rewrite_write, steady_write


def test_a_rewrite_with_a_seam_writes_only_what_follows_the_old_layer():
    plain_rewrite, plain_steady = _rewrite_cost(use_seams=False)
    seam_rewrite, seam_steady = _rewrite_cost(use_seams=True)
    a_tokens = len(_segment("a", 400)) // 4
    # Without a seam the old layer is written again; with it, it is read.
    assert plain_rewrite - seam_rewrite == pytest.approx(a_tokens, abs=2)
    # Between rewrites both read the whole prefix and write only the new turn.
    assert seam_steady == plain_steady
    assert seam_steady < seam_rewrite


def test_the_seam_entry_is_found_one_block_back_after_a_rewrite():
    """The old layer end was written while it was the seam; the new seam (end of b) is one block
    later, well inside the 20-position lookback, so the rewrite reads it without a fixed marker there."""
    cache = _Cache()
    a, b = _segment("a", 400), _segment("b", 100)
    cache.send(apply_anthropic_cache_control(_rewritten([a], "q", _turns(0, 4)), static_system_prefix=STATIC,
                                             seams=frozenset({a})))
    after = apply_anthropic_cache_control(_rewritten([a, b], "q", _turns(2, 4)), static_system_prefix=STATIC,
                                          seams=frozenset({b}))
    assert _markers(after) == [(0, 0), (0, 1), (1, 1), (len(after) - 1, 0)]  # b holds the seam, a does not
    read, _ = cache.send(after)
    sizes = [len(text) // 4 for text, _ in _Cache.blocks(after)]
    assert read == sum(sizes[:3])  # static prefix, system rest, segment a


# ── The engine declares them: a delegated child's pinned brief ──────────────

GOAL = "Fix the failing test."
CONTEXT = "Repository layout and the failing test. " * 120


def _child_engine(*, pinned: bool) -> ContextCompressor:
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        engine = ContextCompressor(model="test", quiet_mode=True, protect_first_n=3, protect_last_n=4)
    engine.pin_task_turn = pinned
    return engine


def _child_request(brief: str, summary: str | None, kept: list[dict]) -> list[dict]:
    """A subagent's request: system | brief (pinned through compaction) | [summary] | turns."""
    head = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief}]
    return [*head, *([{"role": "assistant", "content": summary}] if summary else []), *kept]


def _brief(context: str | None) -> str:
    from tools.delegate_tool_progress import child_task_message

    return child_task_message(GOAL, context)


@pytest.mark.parametrize("context", [None, CONTEXT])
def test_a_pinned_brief_is_the_engines_seam_and_siblings_share_it(context):
    brief = _brief(context)
    seams = _child_engine(pinned=True).cache_seams(_child_request(brief, "summary", _turns(0, 3)))
    # The context header (shared by siblings given one context) or, without one, the whole goal.
    assert seams == {brief[: len(brief) - len(GOAL)] if context else brief}
    planned = apply_anthropic_cache_control(_child_request(brief, "summary", _turns(0, 3)),
                                            static_system_prefix=STATIC, seams=seams)
    content = planned[1]["content"]
    assert "cache_control" in content[0]  # on the brief although it is outside the rolling window
    assert "".join(p["text"] for p in content) == brief
    assert _count_cache_markers(planned, []) <= 4
    assert strip_anthropic_cache_control(copy.deepcopy(planned), seams)[1]["content"] == brief


def test_an_unpinned_engine_declares_nothing_and_the_default_leaves_the_request_alone():
    request = _child_request(_brief(CONTEXT), None, _turns(0, 2))
    assert _child_engine(pinned=False).cache_seams(request) == NO_SEAMS
    assert apply_anthropic_cache_control(copy.deepcopy(request), static_system_prefix=STATIC,
                                         seams=_child_engine(pinned=False).cache_seams(request)) \
        == apply_anthropic_cache_control(copy.deepcopy(request), static_system_prefix=STATIC)


def test_seams_belong_to_the_engine_that_declared_them():
    """Nothing is shared between engines, so one session's seam never marks another's request."""
    request = _child_request(_brief(CONTEXT), None, _turns(0, 2))
    pinned, other = _child_engine(pinned=True), _child_engine(pinned=False)
    assert pinned.cache_seams(request)
    assert other.cache_seams(request) == NO_SEAMS
    assert other.cache_seams([{"role": "user", "content": "   "}]) == NO_SEAMS


def test_an_engine_without_the_hook_declares_no_seams():
    from agent.turn_request_assembly import engine_cache_seams

    request = _child_request(_brief(None), None, _turns(0, 2))
    assert engine_cache_seams(SimpleNamespace(), request) == NO_SEAMS  # no engine at all
    assert engine_cache_seams(SimpleNamespace(context_compressor=SimpleNamespace()), request) == NO_SEAMS
    assert engine_cache_seams(SimpleNamespace(context_compressor=_child_engine(pinned=True)), request)


def test_the_agents_engine_seams_reach_the_planner():
    brief = _brief(None)
    request = _child_request(brief, "summary", _turns(0, 3))

    def plan(engine):
        agent = SimpleNamespace(
            _cached_system_prompt_static=STATIC, _cached_system_prompt=SYSTEM, _cache_ttl="5m",
            _cache_ttl_auto=False, provider="anthropic", model="claude-sonnet-4-6",
            base_url="https://api.anthropic.com", _use_native_cache_layout=True,
            _direct_native_anthropic_tool_cache_capability=lambda: False, context_compressor=engine,
        )
        return plan_request_cache(agent, copy.deepcopy(request), []).messages

    assert (1, 0) in _markers(plan(_child_engine(pinned=True)))
    assert (1, 0) not in _markers(plan(_child_engine(pinned=False)))


def _child_compaction_cost(use_seams: bool) -> tuple[int, int]:
    """Write tokens of the request right after a child's compaction, and the brief's size."""
    brief = _brief(CONTEXT)
    engine = _child_engine(pinned=use_seams)
    cache = _Cache()

    def send(request: list[dict]) -> tuple[int, int]:
        return cache.send(apply_anthropic_cache_control(request, static_system_prefix=STATIC,
                                                        seams=engine.cache_seams(request)))

    for n in range(1, 8):  # the child works: one exchange per request
        send(_child_request(brief, None, _turns(0, n)))
    _, written = send(_child_request(brief, "summary of turns 0-4 " * 20, _turns(5, 7)))
    return written, len(brief) // 4


def test_a_child_compaction_reads_the_brief_instead_of_writing_it():
    plain, brief_tokens = _child_compaction_cost(use_seams=False)
    seamed, _ = _child_compaction_cost(use_seams=True)
    # Everything but the short TASK line is read: within 1% of the whole brief.
    assert brief_tokens * 0.99 <= plain - seamed <= brief_tokens
