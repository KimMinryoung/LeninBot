"""Expected provider bill under the subscribed plans. Pure: no I/O, no gateway state.

The ledger prices every request at the pay-as-you-go rate (``accounted_usd``),
which is a budget guard, not what the provider charges. This module applies the
plan in ``config/web_research.json`` ("plans") to the same ``/usage`` rows.
"""
from __future__ import annotations

import math
from calendar import monthrange
from datetime import date, timedelta

RATE_WINDOW_DAYS = 30
# Covers the longest billing cycle plus the rate window.
USAGE_DAYS = 62


def billing_cycle(today: date, reset_day: int) -> tuple[date, date]:
    """(cycle start, next reset). A reset day past the month's end falls on its last day."""
    def anchor(year: int, month: int) -> date:
        return date(year, month, min(reset_day, monthrange(year, month)[1]))

    def shift(day: date, months: int) -> tuple[int, int]:
        index = day.year * 12 + day.month - 1 + months
        return index // 12, index % 12 + 1

    start = anchor(today.year, today.month)
    if start > today:
        start = anchor(*shift(today, -1))
    return start, anchor(*shift(start, 1))


def _forecast(daily: dict[date, float], today: date, reset_day: int) -> dict:
    start, reset = billing_cycle(today, reset_day)
    used = sum(v for day, v in daily.items() if start <= day <= today)
    window_start = today - timedelta(days=RATE_WINDOW_DAYS - 1)
    rate = sum(v for day, v in daily.items() if window_start <= day <= today) / RATE_WINDOW_DAYS
    days_left = (reset - today).days - 1  # whole days after today, before the reset
    return {"cycle_start": start, "next_reset": reset, "used": used, "daily_rate": rate,
            "projected": used + rate * days_left}


def expected_bill(rows: list[dict], config: dict, today: date) -> dict:
    """Expected charge for the current billing cycles from ``/usage`` rows.

    ``rows`` must reach back ``USAGE_DAYS``. Tavily units are credits (accounted
    USD / credit price, so unknown outcomes keep their reservation); Brave units
    are requests. Usage beyond a Tavily quota with no overage price is not billed:
    Tavily refuses it and the gateway sends those searches to Brave, so they are
    added to Brave's projection one request per credit (an upper bound).
    """
    plans = config["plans"]
    tavily_plan, brave_plan = plans["tavily"], plans["brave"]
    credit_price, brave_price = config["tavily_credit_usd"], config["brave_search_usd"]

    tavily_daily: dict[date, float] = {}
    brave_daily: dict[date, float] = {}
    for row in rows:
        day = date.fromisoformat(row["day"])
        if row["provider"] == "tavily":
            tavily_daily[day] = tavily_daily.get(day, 0.0) + row["accounted_usd"] / credit_price
        elif row["provider"] == "brave":
            brave_daily[day] = brave_daily.get(day, 0.0) + row["requests"]

    tavily = _forecast(tavily_daily, today, tavily_plan["reset_day"])
    quota = tavily_plan["monthly_credits"]
    overflow = max(0.0, tavily["projected"] - quota)
    overage_price = tavily_plan.get("overage_credit_usd")
    exhausted_on = None
    remaining = max(0.0, quota - tavily["used"])
    if overflow and tavily["daily_rate"] > 0:
        exhausted_on = today + timedelta(days=math.ceil(remaining / tavily["daily_rate"]))

    brave = _forecast(brave_daily, today, brave_plan["reset_day"])
    brave_requests = brave["projected"] + (0.0 if overage_price is not None else overflow)
    free_usd = brave_plan["monthly_free_usd"]

    tavily_bill = overflow * overage_price if overage_price is not None else 0.0
    brave_bill = max(0.0, brave_requests * brave_price - free_usd)
    return {
        "as_of_utc": today.isoformat(),
        "expected_bill_usd": round(tavily_bill + brave_bill, 2),
        "tavily": {
            "plan": tavily_plan["name"],
            "cycle_start": tavily["cycle_start"].isoformat(),
            "next_reset": tavily["next_reset"].isoformat(),
            "quota_credits": quota,
            "used_credits": round(tavily["used"], 1),
            "remaining_credits": round(remaining, 1),
            "daily_rate_credits": round(tavily["daily_rate"], 1),
            "projected_credits": round(tavily["projected"], 1),
            "projected_overflow_credits": round(overflow, 1),
            "quota_exhausted_on": exhausted_on.isoformat() if exhausted_on else None,
            "overage": "billed" if overage_price is not None else "refused by provider; falls back to brave",
            "expected_bill_usd": round(tavily_bill, 2),
        },
        "brave": {
            "cycle_start": brave["cycle_start"].isoformat(),
            "next_reset": brave["next_reset"].isoformat(),
            "free_usd": free_usd,
            "used_requests": round(brave["used"]),
            "projected_requests": round(brave_requests, 1),
            "projected_usd_before_credit": round(brave_requests * brave_price, 2),
            "expected_bill_usd": round(brave_bill, 2),
        },
        "note": (f"Projection = cycle usage so far + trailing {RATE_WINDOW_DAYS}-day daily rate x days left. "
                 "From the gateway ledger only; use of the same keys elsewhere is not counted."),
    }
