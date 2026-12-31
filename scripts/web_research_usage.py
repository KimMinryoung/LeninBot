#!/usr/bin/env python3
"""Paid search/extraction usage by service or task; --plan bill forecast; --probe live provider check."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web_gateway.client import probe, usage
from web_gateway.plan import USAGE_DAYS, expected_bill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--by", choices=("service", "task"), default="service")
    parser.add_argument("--plan", action="store_true",
                        help="expected bill for the current billing cycles under config/web_research.json plans")
    parser.add_argument("--probe", choices=("tavily", "brave"),
                        help="send ONE real search to this provider (1 Tavily credit or 1 Brave request)")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe), ensure_ascii=False, indent=2))
        return
    if args.plan:
        from datetime import datetime, timezone
        from web_gateway.budget import CONFIG_PATH
        today = datetime.now(timezone.utc).date()
        result = expected_bill(usage(USAGE_DAYS, "service")["rows"], json.loads(CONFIG_PATH.read_text()), today)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if not 1 <= args.days <= 366:
        parser.error("--days must be between 1 and 366")
    print(json.dumps(usage(args.days, args.by), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
