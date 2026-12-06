"""One-off LLM scripts through the call registry.

    from llm import adhoc

    answer = adhoc.ask("이 문단을 번역해", model="kimi-k3", max_tokens=4000)
    print(answer.text, answer.cost_usd)

    adhoc.run(rows, prompt=lambda row: f"번역: {row['text']}",
              model="kimi-k3", out="out.jsonl", budget_usd=2.0)

Every call is ``call_registry.generate_detailed``, so the gateway policy, the
proxy's key injection, the audit ledger and each provider's request contract
apply exactly as they do to a registered call site. The model ID alone picks the
provider. Audit rows carry caller ``adhoc`` and the script's file name as label.
One-shot text generation only: no tools, no multi-turn loop.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from llm import call_registry
from llm.gateway import estimate_cost_usd, infer_provider

FEATURE = "adhoc"

# DeepSeek one-shots take the Anthropic-compatible endpoint: thinking can only
# be switched off there, and the executor switches it off by default.
_ONESHOT_PROVIDER = {"deepseek": "deepseek_anthropic"}
_TOKEN_SEMANTICS = {"deepseek_anthropic": "anthropic", "claude": "anthropic", "gemini": "gemini"}
# The next call would fail the same way, so a batch stops at the first one.
_FATAL_KINDS = frozenset({"policy", "authentication", "quota", "configuration"})


@dataclass(frozen=True)
class Answer:
    text: str | None
    model: str
    cost_usd: float | None = None
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    truncated: bool = False
    error_kind: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.text) and not self.truncated and not self.error_kind


@dataclass
class RunSummary:
    out: str
    done: int = 0
    skipped: int = 0
    failed: int = 0
    not_started: int = 0
    cost_usd: float = 0.0
    stopped: str | None = None


def profile_for(model: str, *, provider: str | None = None, max_tokens: int = 4096,
                timeout: float = 300.0, temperature: float = 0.0, json_mode: bool = False,
                **extra) -> call_registry.CallSiteProfile:
    """Registry profile for ``model``; ``extra`` passes provider options such as
    ``reasoning_effort`` or ``thinking`` to the executor."""
    provider = provider or infer_provider(model)
    provider = _ONESHOT_PROVIDER.get(provider, provider)
    if provider not in call_registry._EXECUTORS:
        raise ValueError(f"no one-shot executor for model {model!r} (provider {provider!r})")
    from llm.provider_registry import current_text_model

    billing_provider = "deepseek" if provider == "deepseek_anthropic" else provider
    return call_registry.CallSiteProfile(
        feature=FEATURE,
        provider=provider,
        model=current_text_model(billing_provider, model) or model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        json_mode=json_mode,
        extra=extra,
    )


def _default_label() -> str:
    return Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "interactive"


def _cost(profile: call_registry.CallSiteProfile, usage: dict) -> float | None:
    return estimate_cost_usd(
        profile.model,
        token_semantics=_TOKEN_SEMANTICS.get(profile.provider, "openai"),
        **{k: usage.get(k, 0) for k in ("tokens_in", "tokens_out", "cache_read", "cache_create")},
    )


def _ask(profile: call_registry.CallSiteProfile, prompt: str, system: str | None,
         label: str, response_schema: dict | None) -> Answer:
    result = call_registry.generate_detailed(
        FEATURE, prompt, system=system, profile=profile, label=label,
        response_schema=response_schema,
    )
    return Answer(
        text=result.text,
        model=profile.model,
        cost_usd=_cost(profile, result.usage) if result.usage else None,
        usage=result.usage,
        latency_ms=result.latency_ms,
        truncated=result.truncated,
        error_kind=result.error_kind,
        error=result.error,
    )


def ask(prompt: str, *, model: str, system: str | None = None, label: str | None = None,
        response_schema: dict | None = None, **profile_options) -> Answer:
    """One call. A failure comes back in ``error_kind``/``error``, not as an exception."""
    return _ask(profile_for(model, **profile_options), prompt, system,
                label or _default_label(), response_schema)


def _key(profile: call_registry.CallSiteProfile, system: str | None, prompt: str) -> str:
    raw = json.dumps([profile.provider, profile.model, system or "", prompt], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _finished_keys(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut short by an interrupted run
            if row.get("text") and not row.get("error_kind"):
                done.add(row.get("key"))
    return done


def run(items: Iterable[Any], *, prompt: Callable[[Any], str], model: str, out: str | Path,
        budget_usd: float, system: str | None = None, label: str | None = None,
        workers: int = 4, response_schema: dict | None = None,
        **profile_options) -> RunSummary:
    """Call ``model`` once per item and append one JSON line per attempt to ``out``.

    A rerun skips items whose line already holds a complete answer; the key is a
    hash of model, system and prompt, so an edited prompt runs again. No new call
    starts once estimated spend reaches ``budget_usd``; calls already in flight
    finish, so the overshoot is at most ``workers`` calls. Truncated or empty
    output is a failure and is retried by the next run.
    """
    profile = profile_for(model, **profile_options)
    if _cost(profile, {"tokens_in": 1000, "tokens_out": 1000}) is None:
        raise ValueError(f"no price on record for {profile.model!r}; the budget cannot be enforced")
    label = label or _default_label()
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = _finished_keys(out_path)
    summary = RunSummary(out=str(out_path))
    lock = threading.Lock()

    pending = []
    for item in items:
        text = prompt(item)
        key = _key(profile, system, text)
        if key in finished:
            summary.skipped += 1
            continue
        finished.add(key)  # the same prompt twice in one run is one call
        pending.append((key, item, text))

    def work(key: str, item: Any, text: str) -> None:
        answer = _ask(profile, text, system, label, response_schema)
        row = {"key": key, "item": item, **asdict(answer)}
        if not answer.ok:
            row["partial_text"], row["text"] = answer.text, None
            row["error_kind"] = answer.error_kind or ("truncated" if answer.truncated else "empty")
        with lock:
            summary.cost_usd += answer.cost_usd or 0.0
            if answer.ok:
                summary.done += 1
            else:
                summary.failed += 1
                if row["error_kind"] in _FATAL_KINDS and not summary.stopped:
                    summary.stopped = f"{row['error_kind']}: {answer.error}"
            if summary.cost_usd >= budget_usd and not summary.stopped:
                summary.stopped = f"budget ${budget_usd:.2f} reached"
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    queue = iter(pending)
    started = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        running = set()
        while True:
            while len(running) < max(1, workers) and not summary.stopped:
                job = next(queue, None)
                if job is None:
                    break
                running.add(pool.submit(work, *job))
                started += 1
            if not running:
                break
            finished_now, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished_now:
                future.result()
    summary.not_started = len(pending) - started

    print(
        f"[adhoc] {profile.model}: done {summary.done}, skipped {summary.skipped}, "
        f"failed {summary.failed}, not started {summary.not_started}, "
        f"est. ${summary.cost_usd:.4f} of ${budget_usd:.2f} -> {out_path}"
        + (f" (stopped: {summary.stopped})" if summary.stopped else ""),
        file=sys.stderr, flush=True,
    )
    return summary
