"""Unit tests for the shared provider-dispatch helpers in llm.provider_failover.

resolve_runtime_profile is patched — no config/DB access.
Run from repo root:  venv/bin/python -m unittest discover tests -v
"""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import llm.runtime_profile as runtime_profile
from llm.provider_failover import resolve_deepseek_failover_model
from llm.provider_registry import kimi_openai_tool_options


def _fake_profile(model_id):
    async def _resolve(kind, **kwargs):
        return SimpleNamespace(model_id=model_id, requested=(kind, kwargs))
    return _resolve


class TestKimiToolOptions(unittest.TestCase):
    def test_contract_has_no_content_filter_fallback(self):
        # The Kimi→DeepSeek content-filter switching machinery was removed
        # 2026-08-04; the contract is now static provider options only.
        opts = kimi_openai_tool_options()
        self.assertNotIn("content_filter_fallback_client", opts)
        self.assertEqual(opts["sdk_max_token_param"], "max_tokens")
        self.assertFalse(opts["include_parallel_tool_calls"])
        self.assertTrue(opts["preserve_reasoning_content"])


class TestDeepseekFailoverModel(unittest.TestCase):
    def test_no_openai_client_disables_failover(self):
        self.assertIsNone(asyncio.run(resolve_deepseek_failover_model("chat", None)))

    def test_resolves_openai_medium_tier(self):
        with patch.object(runtime_profile, "resolve_runtime_profile",
                          _fake_profile("gpt-5.6-terra")):
            model = asyncio.run(resolve_deepseek_failover_model("task", object()))
        self.assertEqual(model, "gpt-5.6-terra")

    def test_resolution_failure_returns_none(self):
        async def _boom(kind, **kwargs):
            raise RuntimeError("config unavailable")

        with patch.object(runtime_profile, "resolve_runtime_profile", _boom):
            model = asyncio.run(resolve_deepseek_failover_model("chat", object()))
        self.assertIsNone(model)


if __name__ == "__main__":
    unittest.main()


class TestClaudeSpendStops(unittest.TestCase):
    def setUp(self):
        import llm.provider_failover as pf
        self.pf = pf
        pf._claude_paused_until = 0.0
        self.addCleanup(setattr, pf, "_claude_paused_until", 0.0)

    def test_daily_cap_and_empty_balance_are_spend_stops(self):
        pf = self.pf
        self.assertTrue(pf.is_claude_spend_stop(RuntimeError(
            "LLM call denied: daily claude budget $6.50 exhausted ($6.71)")))
        self.assertFalse(pf.is_claude_spend_stop(RuntimeError(
            "LLM call denied: daily budget $100.00 exhausted ($100.20)")))
        self.assertFalse(pf.is_claude_spend_stop(ValueError("tool_choice not supported")))
        self.assertIsNone(self._reason(None))
        self.assertTrue(pf.is_claude_spend_stop(RuntimeError(
            "Your credit balance is too low to access the Anthropic API.")))
        # An empty balance keeps later turns off Claude without another call.
        self.assertEqual(self._reason(None), "Claude API credits exhausted")

    def test_turn_start_follows_the_claude_cap_only(self):
        self.assertIn("claude budget", self._reason(
            "daily claude budget $6.50 exhausted ($6.50)"))
        self.assertIsNone(self._reason("daily budget $100.00 exhausted ($100.00)"))
        self.assertIsNone(self._reason(
            "daily claude budget $6.50 exhausted ($6.50)", enforce=False))

    def _reason(self, policy_reason, enforce=True):
        with patch("llm.gateway.evaluate_policy", return_value=(policy_reason, enforce)):
            return self.pf.claude_stop_reason("claude-opus-5-6")
