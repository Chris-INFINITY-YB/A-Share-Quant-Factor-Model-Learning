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


def _future_value_count(dataset: pd.DataFrame) -> int:
    if "decision_time" not in dataset:
        return 0
    total = 0
    available_columns = [column for column in dataset if column.endswith("available_at")]
    for column in available_columns:
        present = dataset[column].notna()
        if present.any():
            total += int(dataset.loc[present, column].gt(dataset.loc[present, "decision_time"]).sum())
    return total


def _missing_summary(frame: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float | int]]:
    if frame.empty:
        return {column: {"missing_rate": 1.0, "max_consecutive_missing": 0} for column in columns}
    return {
        column: {
            "missing_rate": float(frame[column].isna().mean()) if column in frame else 1.0,
            "max_consecutive_missing": longest_missing_run(frame[column]) if column in frame else len(frame),
        }
        for column in columns
    }


def quality_report(
    symbol: str,
    benchmark_symbol: str,
    raw: pd.DataFrame,
    hfq: pd.DataFrame,
    nav: pd.DataFrame,
    benchmark: pd.DataFrame,
    shares: pd.DataFrame,
    dataset: pd.DataFrame,
    failures: list[dict],
    generated_at: datetime,
    *,
    market_index: pd.DataFrame | None = None,
    exogenous: pd.DataFrame | None = None,
    buy_hold: pd.DataFrame | None = None,
    requested_end: str | None = None,
) -> dict:
    market_index = pd.DataFrame() if market_index is None else market_index
    exogenous = pd.DataFrame() if exogenous is None else exogenous
    buy_hold = pd.DataFrame() if buy_hold is None else buy_hold
    etf_dates = set(raw["trade_date"])
    hfq_dates = set(hfq["trade_date"])
    bench_dates = set(benchmark["trade_date"])
    returns = hfq.set_index("trade_date")["close"].pct_change()
    premium = dataset.set_index("trade_date")["premium_rate_raw"] if "premium_rate_raw" in dataset else pd.Series(dtype=float)
    duplicate_rows = int(raw.duplicated(["symbol", "trade_date"]).sum() + hfq.duplicated(["symbol", "trade_date"]).sum())
    future_count = _future_value_count(dataset)
    benchmark_return_consistent = True
    benchmark_starts_at_one = False
    if not buy_hold.empty:
        benchmark_starts_at_one = bool(abs(float(buy_hold["benchmark_nav"].iloc[0]) - 1.0) < 1e-12)
        expected = hfq.drop_duplicates("trade_date").sort_values("trade_date")["close"].pct_change().fillna(0.0).reset_index(drop=True)
        observed = buy_hold.sort_values("trade_date")["benchmark_daily_return"].reset_index(drop=True)
        benchmark_return_consistent = len(expected) == len(observed) and bool(expected.sub(observed).abs().fillna(0).le(1e-12).all())

    hard_errors = {
        "invalid_symbol": not (len(str(symbol)) == 6 and str(symbol).isdigit()),
        "duplicate_etf_rows": duplicate_rows > 0,
        "raw_not_sorted": bool(validate_unique_sorted(raw, ["symbol", "trade_date"], "trade_date")),
        "hfq_not_sorted": bool(validate_unique_sorted(hfq, ["symbol", "trade_date"], "trade_date")),
        "raw_hfq_date_mismatch": etf_dates != hfq_dates,
        "raw_ohlc_errors": int(validate_ohlc(raw).sum()) > 0,
        "hfq_ohlc_errors": int(validate_ohlc(hfq).sum()) > 0,
        "future_data_rows": future_count > 0,
        "buy_hold_start": not benchmark_starts_at_one,
        "buy_hold_return_consistency": not benchmark_return_consistent,
    }
    last_trade_date = raw["trade_date"].max() if not raw.empty else pd.NaT
    report = {
        "status": "fail" if any(hard_errors.values()) else "pass",
        "symbol": str(symbol).zfill(6),
        "underlying_index": str(benchmark_symbol).zfill(6),
        "start_date": str(dataset["trade_date"].min().date()) if not dataset.empty else None,
        "end_date": str(dataset["trade_date"].max().date()) if not dataset.empty else None,
        "requested_end": requested_end,
        "latest_trade_date_updated": bool(pd.notna(last_trade_date)),
        "history_trading_days": len(raw),
        "short_history_warning": len(raw) < 504,
        "row_counts": {
            "raw_daily": len(raw), "hfq_daily": len(hfq), "nav": len(nav),
            "underlying_index": len(benchmark), "market_index": len(market_index),
            "shares": len(shares), "exogenous": len(exogenous), "buy_hold": len(buy_hold),
        },
        "hard_checks": hard_errors,
        "duplicate_rows": duplicate_rows,
        "raw_hfq_date_mismatch": sorted(str(value.date()) for value in etf_dates.symmetric_difference(hfq_dates)),
        "etf_dates_outside_underlying_index": sorted(str(value.date()) for value in etf_dates.difference(bench_dates)),
        "ohlc_errors": {"raw": int(validate_ohlc(raw).sum()), "hfq": int(validate_ohlc(hfq).sum())},
        "future_data_rows": future_count,
        "non_positive_nav_rows": int(nav["nav"].le(0).sum()),
        "non_positive_shares_rows": int(shares["shares_outstanding"].le(0).sum()) if "shares_outstanding" in shares else 0,
        "external_missingness": _missing_summary(
            exogenous,
            ["underlying_close", "market_close", "market_turnover_total_amount", "northbound_net_buy_cny", "interest_rate"],
        ),
        "max_age_days": {
            "nav": None if dataset.get("nav_age_days", pd.Series(dtype=float)).dropna().empty else int(dataset["nav_age_days"].max()),
            "shares": None if dataset.get("shares_age_days", pd.Series(dtype=float)).dropna().empty else int(dataset["shares_age_days"].max()),
            "interest_rate": None if exogenous.get("rate_age_days", pd.Series(dtype=float)).dropna().empty else int(exogenous["rate_age_days"].max()),
        },
        "buy_hold": {
            "starts_at_one": benchmark_starts_at_one,
            "return_matches_hfq": benchmark_return_consistent,
        },
        "extreme_return_dates": [str(value.date()) for value in returns.index[returns.abs().gt(0.2).fillna(False)]],
        "extreme_premium_dates": [str(value.date()) for value in premium.index[premium.abs().gt(0.2).fillna(False)]],
        "failed_requests": failures,
        "generated_at": generated_at.isoformat(),
    }
    return report


def write_quality_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
