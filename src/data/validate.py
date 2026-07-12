from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def validate_unique_sorted(frame: pd.DataFrame, keys: list[str], date_column: str) -> list[str]:
    errors: list[str] = []
    if frame.duplicated(keys).any():
        errors.append(f"duplicate keys: {keys}")
    if not frame[date_column].is_monotonic_increasing:
        errors.append(f"{date_column} is not sorted")
    return errors


def validate_ohlc(frame: pd.DataFrame) -> pd.Series:
    return ~(
        frame["high"].ge(frame[["open", "close"]].max(axis=1))
        & frame["low"].le(frame[["open", "close"]].min(axis=1))
        & frame["high"].ge(frame["low"])
        & frame["volume"].ge(0)
        & frame["amount"].ge(0)
    )


def longest_missing_run(series: pd.Series) -> int:
    missing = series.isna()
    if not missing.any():
        return 0
    groups = missing.ne(missing.shift()).cumsum()
    return int(missing.groupby(groups).sum().max())


def quality_report(symbol: str, benchmark_symbol: str, raw: pd.DataFrame, hfq: pd.DataFrame,
                   nav: pd.DataFrame, benchmark: pd.DataFrame, shares: pd.DataFrame,
                   dataset: pd.DataFrame, failures: list[dict], generated_at: datetime) -> dict:
    etf_dates = set(raw["trade_date"])
    hfq_dates = set(hfq["trade_date"])
    bench_dates = set(benchmark["trade_date"])
    returns = raw.set_index("trade_date")["close"].pct_change()
    premium = dataset.set_index("trade_date")["premium_rate_raw"]
    duplicate_dates = sum(x.duplicated().sum() for x in [raw["trade_date"], hfq["trade_date"], benchmark["trade_date"]])
    report = {
        "symbol": symbol, "benchmark": benchmark_symbol,
        "start_date": str(dataset["trade_date"].min().date()) if not dataset.empty else None,
        "end_date": str(dataset["trade_date"].max().date()) if not dataset.empty else None,
        "raw_daily_rows": len(raw), "hfq_daily_rows": len(hfq), "nav_rows": len(nav),
        "benchmark_rows": len(benchmark), "shares_rows": len(shares),
        "duplicate_dates": int(duplicate_dates),
        "raw_hfq_date_mismatch": sorted(str(x.date()) for x in etf_dates.symmetric_difference(hfq_dates)),
        "etf_dates_outside_benchmark": sorted(str(x.date()) for x in etf_dates.difference(bench_dates)),
        "missing_etf_dates": int(dataset["close"].isna().sum()),
        "missing_nav_dates": int(dataset["nav"].isna().sum()),
        "max_consecutive_missing_nav": longest_missing_run(dataset["nav"]),
        "missing_shares_dates": int(dataset["shares_outstanding"].isna().sum()),
        "max_nav_age_days": None if dataset["nav_age_days"].dropna().empty else int(dataset["nav_age_days"].max()),
        "max_shares_age_days": None if dataset["shares_age_days"].dropna().empty else int(dataset["shares_age_days"].max()),
        "ohlc_errors": int(validate_ohlc(raw).sum()),
        "non_positive_nav_rows": int(nav["nav"].le(0).sum()),
        "non_positive_shares_rows": int(shares["shares_outstanding"].le(0).sum()),
        "extreme_return_dates": [str(x.date()) for x in returns.index[returns.abs().gt(0.2).fillna(False)]],
        "extreme_premium_dates": [str(x.date()) for x in premium.index[premium.abs().gt(0.2).fillna(False)]],
        "failed_requests": failures, "generated_at": generated_at.isoformat(),
    }
    return report


def write_quality_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)

