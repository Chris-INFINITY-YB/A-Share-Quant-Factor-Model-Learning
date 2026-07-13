from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

import pandas as pd
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.config import load_config
from src.data.pipeline import next_update_start, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update ETF daily data")
    parser.add_argument("--symbol", help="must match the six-digit code fixed in config")
    parser.add_argument("--config", default=str(ROOT / "config" / "assets.yaml"))
    parser.add_argument("--end", help="optional YYYYMMDD override for reproducible runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config, args.symbol)
    next_start = next_update_start(config, ROOT)
    end = args.end or datetime.now(ZoneInfo(config.timezone)).strftime("%Y%m%d")
    if next_start > end:
        print(f"already current through {end}; no request made")
        return
    # Overlap the last stored calendar day so weekend/holiday runs do not request an empty range.
    overlap = (pd.Timestamp(next_start) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    start = max(config.start_date, overlap)
    report = run_pipeline(config, start, end, ROOT)
    print(f"completed: status={report['status']}, range={start}:{end}, rows={report['row_counts']['raw_daily']}, failures={len(report['failed_requests'])}")


if __name__ == "__main__":
    main()
