from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from src.data.validate import validate_ohlc, write_quality_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_INPUTS = ("daily_dataset.parquet", "etf_daily.parquet")
OPTIONAL_FEATURES = ("shares_outstanding", "northbound_net_buy_cny")


class Day2InputValidationError(RuntimeError):
    """Raised when curated data is unsafe to use for Day 2 work."""


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _read_parquet(path: Path, root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    label = _display_path(path, root)
    try:
        table = pq.read_table(path)
    except Exception as exc:
        raise Day2InputValidationError(
            f"PyArrow could not read required Day 2 input {label}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise Day2InputValidationError(
            f"Pandas could not read required Day 2 input {label}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return frame, {
        "path": label,
        "pyarrow_readable": True,
        "pandas_readable": True,
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "schema": str(table.schema),
    }


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise Day2InputValidationError(f"{label} is missing required columns: {missing}")


def _validate_symbols(frame: pd.DataFrame, label: str, expected_symbol: str) -> None:
    _require_columns(frame, {"symbol"}, label)
    if frame["symbol"].isna().any():
        raise Day2InputValidationError(f"{label} contains missing symbol values")
    symbols = set(frame["symbol"].astype("string").str.zfill(6).unique())
    if symbols != {expected_symbol}:
        raise Day2InputValidationError(
            f"{label} symbols {sorted(symbols)} do not match expected [{expected_symbol}]"
        )


def _validated_dates(
    frame: pd.DataFrame,
    label: str,
    cutoff: date,
) -> pd.Series:
    _require_columns(frame, {"trade_date"}, label)
    timestamps = pd.to_datetime(frame["trade_date"], errors="coerce")
    if timestamps.isna().any():
        raise Day2InputValidationError(f"{label} contains invalid or missing trade_date values")
    dates = timestamps.dt.date
    if dates.duplicated().any():
        raise Day2InputValidationError(f"{label} contains duplicate trade_date values")
    if not dates.is_monotonic_increasing:
        raise Day2InputValidationError(f"{label} trade_date is not strictly ascending")
    future_count = int(dates.gt(cutoff).sum())
    if future_count:
        raise Day2InputValidationError(
            f"{label} contains {future_count} future trade_date values after {cutoff.isoformat()}"
        )
    return timestamps


def _validate_ohlc(frame: pd.DataFrame, label: str) -> None:
    _require_columns(frame, {"open", "high", "low", "close", "volume", "amount"}, label)
    invalid_count = int(validate_ohlc(frame).sum())
    if invalid_count:
        raise Day2InputValidationError(f"{label} contains {invalid_count} invalid OHLC/volume/amount rows")


def validate_day2_input(
    root: str | Path | None = None,
    *,
    expected_symbol: str = "588170",
    as_of_date: date | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate curated inputs before any Day 2 feature engineering begins.

    The function fails immediately on missing or unreadable files, unexpected
    symbols, unsafe dates, invalid OHLC data, or fewer than 252 trading days.
    Missing shares and northbound data are reported as optional warnings.
    """

    project_root = Path(root).resolve() if root is not None else PROJECT_ROOT
    curated = project_root / "data" / "curated"
    paths = {name: curated / name for name in REQUIRED_INPUTS}
    missing_files = [_display_path(path, project_root) for path in paths.values() if not path.is_file()]
    if missing_files:
        raise Day2InputValidationError(f"required Day 2 input files are missing: {missing_files}")

    frames: dict[str, pd.DataFrame] = {}
    file_checks: list[dict[str, Any]] = []
    for name, path in paths.items():
        frame, check = _read_parquet(path, project_root)
        if frame.empty:
            raise Day2InputValidationError(f"{check['path']} contains no rows")
        frames[name] = frame
        file_checks.append(check)

    daily = frames["daily_dataset.parquet"]
    etf_daily = frames["etf_daily.parquet"]
    cutoff = as_of_date or date.today()

    _validate_symbols(daily, "daily_dataset.parquet", expected_symbol)
    _validate_symbols(etf_daily, "etf_daily.parquet", expected_symbol)
    daily_dates = _validated_dates(daily, "daily_dataset.parquet", cutoff)
    _validate_ohlc(daily, "daily_dataset.parquet")

    _require_columns(etf_daily, {"adjustment"}, "etf_daily.parquet")
    adjustments = set(etf_daily["adjustment"].dropna().astype(str).unique())
    if adjustments != {"raw", "hfq"}:
        raise Day2InputValidationError(
            f"etf_daily.parquet adjustments {sorted(adjustments)} do not match expected ['hfq', 'raw']"
        )
    adjustment_dates: dict[str, set[date]] = {}
    for adjustment in ("raw", "hfq"):
        subset = etf_daily.loc[etf_daily["adjustment"].eq(adjustment)].reset_index(drop=True)
        timestamps = _validated_dates(subset, f"etf_daily.parquet[{adjustment}]", cutoff)
        _validate_ohlc(subset, f"etf_daily.parquet[{adjustment}]")
        adjustment_dates[adjustment] = set(timestamps.dt.date)
    if adjustment_dates["raw"] != adjustment_dates["hfq"]:
        raise Day2InputValidationError("etf_daily.parquet raw and hfq trade_date sets do not match")

    history_trading_days = int(daily_dates.dt.date.nunique())
    if history_trading_days < 252:
        raise Day2InputValidationError(
            f"daily_dataset.parquet has only {history_trading_days} trading days; at least 252 are required"
        )
    short_history_warning = history_trading_days < 504

    missing_optional_features: list[str] = []
    optional_missingness: dict[str, dict[str, float | int]] = {}
    for column in OPTIONAL_FEATURES:
        missing_rows = int(daily[column].isna().sum()) if column in daily else len(daily)
        optional_missingness[column] = {
            "missing_rows": missing_rows,
            "missing_rate": float(missing_rows / len(daily)),
        }
        if missing_rows:
            missing_optional_features.append(column)

    warnings: list[str] = []
    if short_history_warning:
        warnings.append("history contains between 252 and 503 trading days")
    if missing_optional_features:
        warnings.append(f"optional features contain missing values: {missing_optional_features}")

    result: dict[str, Any] = {
        "validation_result": "pass",
        "data_paths": [check["path"] for check in file_checks],
        "file_checks": file_checks,
        "symbol": expected_symbol,
        "date_range": {
            "start": str(daily_dates.min().date()),
            "end": str(daily_dates.max().date()),
        },
        "rows": int(len(daily)),
        "history_trading_days": history_trading_days,
        "short_history_warning": short_history_warning,
        "missing_optional_features": missing_optional_features,
        "optional_missingness": optional_missingness,
        "warnings": warnings,
        "checks": {
            "required_files_exist": True,
            "pyarrow_readable": True,
            "pandas_readable": True,
            "symbol_exact": True,
            "trade_date_unique": True,
            "trade_date_strictly_ascending": True,
            "future_trade_dates": 0,
            "raw_hfq_date_sets_equal": True,
            "ohlc_valid": True,
            "volume_amount_nonnegative": True,
            "minimum_history_met": True,
        },
    }
    if report_path is not None:
        write_quality_report(Path(report_path), result)
    return result

