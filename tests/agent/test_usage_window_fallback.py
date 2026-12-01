"""Opt-in ``fallback.on_usage_window`` (#149706): a Nous usage-window 402 walks fallback_providers."""

from unittest.mock import MagicMock, patch

import pytest

from agent import turn_recovery
from agent.error_classifier import classify_api_error

_NOUS_URL = "https://inference-api.nousresearch.com/v1"
_RESET_AT = 1_900_000_000.0


def _usage_window_402():
    exc = Exception("HTTP 402: Your included Hermes usage for today is used up.")
    exc.status_code = 402
    exc.code = "usage_window_and_credits_exhausted"
    exc.body = {"code": "usage_window_and_credits_exhausted",
                "message": "Your included Hermes usage for today is used up."}
    return exc


def _route(config):
    exc = _usage_window_402()
    classified = classify_api_error(exc, provider="nous", model="z-ai/glm-5.3-flash", base_url=_NOUS_URL)
    assert (classified.error_context or {}).get("usage_window")
    agent = MagicMock()
    agent._fallback_chain = [{"provider": "openai-codex", "model": "gpt-5.5"}]
    agent._fallback_index = 0
    agent._credential_pool = None
    agent.compression_enabled = True
    agent._try_activate_fallback = MagicMock(return_value=True)
    with (
        patch("hermes_cli.config.load_config", return_value=config),
        patch.object(turn_recovery, "_usage_window_reset_context", return_value={"reset_at": _RESET_AT}),
        patch("agent.conversation_loop._arm_fallback_restart", return_value="system"),
        patch("agent.conversation_loop._ra") as ra,
    ):
        ra.return_value._pool_may_recover_from_rate_limit.return_value = False
        verdict = turn_recovery.route_classified_error(
            agent, exc, classified, MagicMock(), error_msg=str(exc), error_context={},
            recovered_with_pool=False, base_url=_NOUS_URL, model="z-ai/glm-5.3-flash",
            messages=[], api_messages=[], system_message="", active_system_prompt="",
            conversation_history=[], retry_count=0, max_retries=3, compression_attempts=0,
            max_compression_attempts=3, api_call_count=1, effective_task_id=None,
        ) if config.get("fallback", {}).get("on_usage_window") else None
    return agent, verdict, exc, classified


def test_opt_in_walks_the_chain_and_benches_the_primary_until_the_plan_resets():
    agent, verdict, _, _ = _route({"fallback": {"on_usage_window": True}})
    agent._try_activate_fallback.assert_called_once()
    assert agent._try_activate_fallback.call_args.kwargs["reset_at"] == _RESET_AT
    assert verdict.action == "break"


@pytest.mark.parametrize("config", [{}, {"fallback": {"on_usage_window": False}}])
def test_default_never_switches_models_on_a_plan_limit(config):
    exc = _usage_window_402()
    classified = classify_api_error(exc, provider="nous", model="z-ai/glm-5.3-flash", base_url=_NOUS_URL)
    agent = MagicMock()
    agent._fallback_chain = [{"provider": "openai-codex", "model": "gpt-5.5"}]
    agent._fallback_index = 0
    agent._try_activate_fallback = MagicMock(return_value=True)
    with patch("hermes_cli.config.load_config", return_value=config):
        try:
            turn_recovery.route_classified_error(
                agent, exc, classified, MagicMock(), error_msg=str(exc), error_context={},
                recovered_with_pool=False, base_url=_NOUS_URL, model="z-ai/glm-5.3-flash",
                messages=[], api_messages=[], system_message="", active_system_prompt="",
                conversation_history=[], retry_count=0, max_retries=3, compression_attempts=0,
                max_compression_attempts=3, api_call_count=1, effective_task_id=None,
            )
        except Exception:
            pass  # later recovery steps on a mock agent are out of scope; only the switch matters
    agent._try_activate_fallback.assert_not_called()


def test_unreadable_config_keeps_the_default():
    with patch("hermes_cli.config.load_config", side_effect=OSError("unreadable")):
        assert turn_recovery._fallback_on_usage_window() is False
