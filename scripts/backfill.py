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
from src.data.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill traceable ETF daily data")
    parser.add_argument("--symbol", help="must match the six-digit code fixed in config")
    parser.add_argument("--start", help="YYYYMMDD; defaults to configured listing date")
    parser.add_argument("--end", help="YYYYMMDD; defaults to today in Asia/Shanghai")
    parser.add_argument("--config", default=str(ROOT / "config" / "assets.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config, args.symbol)
    start = args.start or config.start_date
    end = args.end or datetime.now(ZoneInfo(config.timezone)).strftime("%Y%m%d")
    report = run_pipeline(config, start, end, ROOT)
    print(f"completed: status={report['status']}, rows={report['row_counts']['raw_daily']}, failures={len(report['failed_requests'])}")


if __name__ == "__main__":
    main()
