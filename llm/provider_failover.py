"""DeepSeek 장애 시 2차 공급자로 넘기는 턴 단위 페일오버.

DeepSeek은 Anthropic 호환 엔드포인트(claude_loop)를, GPT-5.6은 OpenAI
프로토콜(openai_tool_loop)을 쓴다. 두 루프는 메시지·툴 표현이 서로 달라서
진행 중인 루프를 중간에 옮길 수 없다 — kimi→deepseek 폴백이 openai_tool_loop
안에서만 움직이는 것과 다른 점이다.

그래서 여기서는 **턴 전체를 다시 돌린다**. 두 루프 모두 같은 정규 history를
입력으로 받으므로, 실패한 부분 실행의 툴 결과만 버리고 처음부터 다시 시작한다.
이미 실행된 툴의 부수효과는 되돌리지 않는다 (되돌릴 수 없다) — 재실행되는
쪽이 같은 툴을 다시 부를 수 있다는 뜻이다. 쓰기 툴이 멱등하지 않은 경로에는
쓰지 말 것.

claude_loop는 transient 오류를 이미 3회 재시도한다. 여기까지 예외가 올라왔다면
그 3회가 전부 실패한 것이다.
"""

from __future__ import annotations

import logging
import time

# 같은 판정을 두 벌 유지하면 어긋난다 — 두 루프가 공유하는 술어를 그대로
# 재사용한다 (429/5xx/타임아웃/커넥션 계열).
from llm.tool_loop_common import emit_progress, is_transient_provider_error

logger = logging.getLogger(__name__)


async def resolve_deepseek_failover_model(runtime_kind: str, openai_client) -> str | None:
    """DeepSeek 장애 시 턴을 다시 돌릴 2차 모델 (OpenAI medium 티어 = Terra).

    openai 클라이언트가 없거나 해상 실패면 None — 페일오버 없이 원래 오류가
    그대로 올라간다.
    """
    if not openai_client:
        return None
    from llm.runtime_profile import resolve_runtime_profile
    try:
        profile = await resolve_runtime_profile(
            runtime_kind, provider_override="openai", tier_override="medium",
        )
        return profile.model_id
    except Exception as exc:
        logger.warning("DeepSeek failover model unresolved; failover disabled: %s", exc)
        return None


# ── Claude → DeepSeek when Claude cannot be paid for ─────────────────
# Claude runs on monthly API credits that expire unused, behind a daily
# gateway cap (config/llm_gateway.local.json, daily_budget_per_provider.claude).
# When the cap is spent or the credits run out, turns go to DeepSeek rather
# than fail. The cap resets at 00:00 UTC; a credit refusal pauses Claude in
# this process for an hour, since Anthropic has no balance endpoint to poll.
CLAUDE_CREDIT_PAUSE_SEC = 3600.0
_claude_paused_until = 0.0


def claude_stop_reason(model: str | None) -> str | None:
    """Why this turn should not start on Claude, or None when it may."""
    if time.monotonic() < _claude_paused_until:
        return "Claude API credits exhausted"
    from llm.gateway import evaluate_policy
    reason, enforce = evaluate_policy(provider="claude", model=model)
    if enforce and reason and "claude budget" in reason:
        return reason
    return None


def is_claude_spend_stop(exc: Exception) -> bool:
    """A Claude call refused for money: the daily cap or an empty balance."""
    global _claude_paused_until
    text = str(exc).lower()
    if "credit balance is too low" in text:
        _claude_paused_until = time.monotonic() + CLAUDE_CREDIT_PAUSE_SEC
        return True
    return "daily claude budget" in text


def is_claude_failover_error(exc: Exception) -> bool:
    return is_claude_spend_stop(exc) or is_transient_provider_error(exc)


# Share of the turn budget a failover retry always gets, so a turn costs at
# most (1 + ratio) × budget instead of 2 × budget.
FALLBACK_BUDGET_FLOOR_RATIO = 0.25


async def run_with_provider_failover(
    primary,
    fallback,
    *,
    primary_label: str,
    fallback_label: str,
    budget_tracker: dict | None = None,
    on_progress=None,
    budget_usd: float | None = None,
    should_failover=None,
):
    """primary()를 돌리고, 공급자 장애면 fallback()으로 턴을 다시 돈다.

    primary/fallback은 코루틴을 반환하는 **thunk**다. fallback 코루틴은 실제로
    필요할 때만 만들어진다. budget_usd를 주면 fallback(budget_usd=남은 예산)으로
    부른다 — 1차가 쓴 비용을 빼서 턴 전체가 예산의 두 배를 쓰지 않게 한다.

    fallback이 None이거나 오류가 공급자 장애 계열이 아니면 그대로 올려보낸다 —
    설정 오류·예산 초과·툴 실패까지 2차 공급자로 넘겨서 돈을 두 번 쓰면 안 된다.
    """
    try:
        return await primary()
    except Exception as err:
        if fallback is None or not (should_failover or is_transient_provider_error)(err):
            raise

        # 실패한 1차 실행이 이미 쓴 비용. budget_tracker는 라운드마다
        # .update()로 덮어써지는 out-param이라, 그대로 두면 2차 실행 결과가
        # 1차 비용을 지워버린다.
        carried_cost = 0.0
        if budget_tracker is not None:
            try:
                carried_cost = float(budget_tracker.get("total_cost") or 0.0)
            except (TypeError, ValueError):
                carried_cost = 0.0

        logger.warning(
            "Provider failover: %s unavailable (%s: %s); retrying whole turn on %s"
            " (discarding partial run, carrying $%.4f already spent)",
            primary_label, type(err).__name__, err, fallback_label, carried_cost,
        )
        await emit_progress(
            on_progress, "provider_failover",
            f"{primary_label} 응답 없음 — {fallback_label}로 턴을 다시 시작합니다.",
        )

        if budget_usd is not None:
            # The turn budget covers both attempts; the floor keeps the retry
            # able to answer when the failed attempt already spent most of it.
            remaining = max(float(budget_usd) * FALLBACK_BUDGET_FLOOR_RATIO, float(budget_usd) - carried_cost)
            result = await fallback(budget_usd=remaining)
        else:
            result = await fallback()

        if budget_tracker is not None and carried_cost:
            try:
                budget_tracker["total_cost"] = (
                    float(budget_tracker.get("total_cost") or 0.0) + carried_cost
                )
            except (TypeError, ValueError):
                pass
        return result
