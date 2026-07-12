from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.config import load_config
from src.data.pipeline import next_update_start, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update ETF daily data")
    parser.add_argument("--symbol", required=True, help="six-digit ETF code")
    parser.add_argument("--config", default=str(ROOT / "config" / "assets.yaml"))
    parser.add_argument("--end", help="optional YYYYMMDD override for reproducible runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config, args.symbol)
    start = next_update_start(config, ROOT)
    end = args.end or datetime.now(ZoneInfo(config.timezone)).strftime("%Y%m%d")
    if start > end:
        print(f"already current through {end}; no request made")
        return
    report = run_pipeline(config, start, end, ROOT)
    print(f"completed: range={start}:{end}, rows={report['raw_daily_rows']}, failures={len(report['failed_requests'])}")


if __name__ == "__main__":
    main()

