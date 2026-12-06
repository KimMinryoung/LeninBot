import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from llm import adhoc, call_registry
from llm.call_registry import GenerationResult


def _result(text="ok", tokens_out=1000, **kw):
    return GenerationResult(text=text, usage={"tokens_in": 1000, "tokens_out": tokens_out}, **kw)


class ProfileTest(unittest.TestCase):
    def test_deepseek_takes_the_thinking_off_endpoint(self):
        profile = adhoc.profile_for("deepseek-flash")
        self.assertEqual(profile.provider, "deepseek_anthropic")
        self.assertEqual(profile.feature, "adhoc")

    def test_kimi_and_extra_options(self):
        profile = adhoc.profile_for("kimi-k3", max_tokens=9000, reasoning_effort="low")
        self.assertEqual((profile.provider, profile.model, profile.max_tokens),
                         ("kimi", "kimi-k3", 9000))
        self.assertEqual(profile.extra, {"reasoning_effort": "low"})

    def test_model_without_executor_is_refused(self):
        with self.assertRaises(ValueError):
            adhoc.profile_for("qwen-local")
        with self.assertRaises(ValueError):
            adhoc.profile_for("mystery-model")


class AskTest(unittest.TestCase):
    def test_goes_through_generate_detailed_with_label_and_cost(self):
        with mock.patch.object(call_registry, "generate_detailed", return_value=_result()) as gen:
            answer = adhoc.ask("hi", model="kimi-k3", label="probe")
        args, kwargs = gen.call_args
        self.assertEqual(args, ("adhoc", "hi"))
        self.assertEqual(kwargs["label"], "probe")
        self.assertEqual(kwargs["profile"].model, "kimi-k3")
        self.assertTrue(answer.ok)
        self.assertAlmostEqual(answer.cost_usd, 0.018)  # 1k in at $3 + 1k out at $15 per MTok

    def test_truncated_or_failed_is_not_ok(self):
        with mock.patch.object(call_registry, "generate_detailed",
                               return_value=_result(truncated=True)):
            self.assertFalse(adhoc.ask("hi", model="kimi-k3").ok)
        with mock.patch.object(call_registry, "generate_detailed",
                               return_value=GenerationResult(error_kind="server", error="boom")):
            answer = adhoc.ask("hi", model="kimi-k3")
        self.assertFalse(answer.ok)
        self.assertIsNone(answer.cost_usd)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "sub" / "out.jsonl"

    def _run(self, items, results, **kw):
        lock = threading.Lock()
        calls = []

        def fake(feature, prompt, **kwargs):
            with lock:
                calls.append(prompt)
            value = results(prompt) if callable(results) else results
            return value

        with mock.patch.object(call_registry, "generate_detailed", side_effect=fake):
            summary = adhoc.run(items, prompt=lambda it: f"p:{it}", model="kimi-k3",
                                out=self.out, **{"budget_usd": 10.0, **kw})
        return summary, calls

    def _rows(self):
        return [json.loads(line) for line in self.out.read_text(encoding="utf-8").splitlines()]

    def test_writes_rows_and_rerun_skips_finished(self):
        summary, calls = self._run(["a", "b", "a"], _result())
        self.assertEqual((summary.done, summary.failed, len(calls)), (2, 0, 2))
        self.assertEqual({r["item"] for r in self._rows()}, {"a", "b"})
        summary, calls = self._run(["a", "b", "c"], _result())
        self.assertEqual((summary.done, summary.skipped, calls), (1, 2, ["p:c"]))

    def test_failures_are_recorded_and_retried(self):
        summary, _ = self._run(["a"], _result(truncated=True))
        self.assertEqual((summary.done, summary.failed), (0, 1))
        row = self._rows()[0]
        self.assertEqual((row["text"], row["partial_text"], row["error_kind"]),
                         (None, "ok", "truncated"))
        summary, calls = self._run(["a"], _result())
        self.assertEqual((summary.done, summary.skipped, len(calls)), (1, 0, 1))

    def test_budget_stops_new_calls(self):
        # Each call is estimated at $0.018; a $0.03 budget is reached by the second.
        summary, calls = self._run(list("abcdef"), _result(), budget_usd=0.03, workers=1)
        self.assertEqual((len(calls), summary.done, summary.not_started), (2, 2, 4))
        self.assertIn("budget", summary.stopped)

    def test_policy_denial_stops_the_batch(self):
        denied = GenerationResult(error_kind="policy", error="LLM call denied: budget")
        summary, calls = self._run(list("abcd"), denied, workers=1)
        self.assertEqual((len(calls), summary.failed, summary.not_started), (1, 1, 3))
        self.assertIn("policy", summary.stopped)

    def test_unpriced_model_is_refused_before_any_call(self):
        with mock.patch.object(adhoc, "estimate_cost_usd", return_value=None), \
                mock.patch.object(call_registry, "generate_detailed") as gen:
            with self.assertRaises(ValueError):
                adhoc.run(["a"], prompt=str, model="kimi-k3", out=self.out, budget_usd=1.0)
        gen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
