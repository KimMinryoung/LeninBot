import unittest
from datetime import date, timedelta

from web_gateway.plan import billing_cycle, expected_bill

CONFIG = {"tavily_credit_usd": 0.008, "brave_search_usd": 0.005, "plans": {
    "tavily": {"name": "free", "monthly_credits": 1000, "reset_day": 31, "overage_credit_usd": None},
    "brave": {"monthly_free_usd": 5.0, "reset_day": 1}}}


def tavily_rows(first: date, last: date, credits_per_day: float):
    days = (last - first).days + 1
    return [{"day": (first + timedelta(days=i)).isoformat(), "provider": "tavily",
             "requests": credits_per_day, "accounted_usd": credits_per_day * 0.008} for i in range(days)]


class BillingCycleTest(unittest.TestCase):
    def test_reset_day_clamps_to_month_end(self):
        self.assertEqual(billing_cycle(date(2026, 12, 31), 31), (date(2026, 12, 31), date(2027, 1, 31)))
        self.assertEqual(billing_cycle(date(2027, 1, 31), 31), (date(2027, 1, 31), date(2027, 2, 28)))
        self.assertEqual(billing_cycle(date(2027, 3, 15), 31), (date(2027, 2, 28), date(2027, 3, 31)))
        self.assertEqual(billing_cycle(date(2027, 1, 1), 1), (date(2027, 1, 1), date(2027, 2, 1)))


class ExpectedBillTest(unittest.TestCase):
    def test_within_free_quota_costs_nothing(self):
        today = date(2027, 1, 14)
        result = expected_bill(tavily_rows(date(2026, 12, 1), today, 30), CONFIG, today)
        self.assertEqual(result["tavily"]["used_credits"], 450)  # Dec 31 .. Jan 14
        self.assertEqual(result["tavily"]["projected_credits"], 930)  # + 16 days left
        self.assertIsNone(result["tavily"]["quota_exhausted_on"])
        self.assertEqual(result["expected_bill_usd"], 0)

    def test_free_plan_overflow_moves_to_brave_and_uses_its_credit_first(self):
        today = date(2027, 1, 14)
        result = expected_bill(tavily_rows(date(2026, 12, 1), today, 100), CONFIG, today)
        self.assertEqual(result["tavily"]["projected_overflow_credits"], 2100)
        self.assertEqual(result["tavily"]["quota_exhausted_on"], "2027-01-14")
        self.assertEqual(result["tavily"]["expected_bill_usd"], 0)
        self.assertEqual(result["brave"]["expected_bill_usd"], 5.5)  # 2100 * 0.005 - 5
        self.assertEqual(result["expected_bill_usd"], 5.5)

    def test_paid_overage_is_billed_by_tavily(self):
        today = date(2027, 1, 14)
        config = {**CONFIG, "plans": {**CONFIG["plans"], "tavily": {
            **CONFIG["plans"]["tavily"], "overage_credit_usd": 0.008}}}
        result = expected_bill(tavily_rows(date(2026, 12, 1), today, 100), config, today)
        self.assertEqual(result["tavily"]["expected_bill_usd"], 16.8)
        self.assertEqual(result["brave"]["expected_bill_usd"], 0)

    def test_brave_requests_count_against_monthly_credit(self):
        today = date(2027, 1, 30)
        rows = [{"day": "2027-01-10", "provider": "brave", "requests": 1500, "accounted_usd": 7.5}]
        result = expected_bill(rows, CONFIG, today)
        self.assertEqual(result["brave"]["used_requests"], 1500)
        self.assertEqual(result["brave"]["expected_bill_usd"], 2.75)  # (1500 + 50/day * 1 day) * 0.005 - 5


if __name__ == "__main__":
    unittest.main()
