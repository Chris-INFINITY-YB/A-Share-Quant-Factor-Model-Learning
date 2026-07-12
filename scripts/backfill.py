from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.config import load_config
from src.data.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill traceable ETF daily data")
    parser.add_argument("--symbol", required=True, help="six-digit ETF code")
    parser.add_argument("--start", required=True, help="YYYYMMDD")
    parser.add_argument("--end", required=True, help="YYYYMMDD")
    parser.add_argument("--config", default=str(ROOT / "config" / "assets.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    report = run_pipeline(load_config(args.config, args.symbol), args.start, args.end, ROOT)
    print(f"completed: rows={report['raw_daily_rows']}, failures={len(report['failed_requests'])}")


if __name__ == "__main__":
    main()

