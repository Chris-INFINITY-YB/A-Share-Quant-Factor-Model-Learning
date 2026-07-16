from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.data_validation import Day2InputValidationError, validate_day2_input


AS_OF_DATE = date(2026, 7, 15)


def _daily_frame(dates: pd.DatetimeIndex, symbol: str = "588170") -> pd.DataFrame:
    values = pd.Series(range(len(dates)), dtype="float64") / 1000 + 1.0
    return pd.DataFrame({
        "symbol": symbol,
        "trade_date": dates,
        "open": values,
        "high": values + 0.1,
        "low": values - 0.1,
        "close": values + 0.02,
        "volume": 100,
        "amount": 1000.0,
        "shares_outstanding": pd.NA,
        "northbound_net_buy_cny": pd.NA,
    })


def _write_inputs(root: Path, daily: pd.DataFrame) -> None:
    curated = root / "data" / "curated"
    curated.mkdir(parents=True)
    daily.to_parquet(curated / "daily_dataset.parquet", index=False)
    etf_daily = pd.concat([
        daily.drop(columns=["shares_outstanding", "northbound_net_buy_cny"]).assign(adjustment="raw"),
        daily.drop(columns=["shares_outstanding", "northbound_net_buy_cny"]).assign(adjustment="hfq"),
    ], ignore_index=True).sort_values(["trade_date", "adjustment"]).reset_index(drop=True)
    etf_daily.to_parquet(curated / "etf_daily.parquet", index=False)


def _valid_dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2025-04-08", periods=300)


def test_corrupt_parquet_fails_fast(tmp_path: Path) -> None:
    _write_inputs(tmp_path, _daily_frame(_valid_dates()))
    (tmp_path / "data" / "curated" / "daily_dataset.parquet").write_bytes(b"not parquet")

    with pytest.raises(Day2InputValidationError, match="PyArrow could not read"):
        validate_day2_input(tmp_path, as_of_date=AS_OF_DATE)


def test_wrong_symbol_fails(tmp_path: Path) -> None:
    _write_inputs(tmp_path, _daily_frame(_valid_dates(), symbol="000001"))

    with pytest.raises(Day2InputValidationError, match="do not match expected"):
        validate_day2_input(tmp_path, as_of_date=AS_OF_DATE)


def test_duplicate_trade_date_fails(tmp_path: Path) -> None:
    daily = _daily_frame(_valid_dates())
    daily = pd.concat([daily, daily.iloc[[-1]]], ignore_index=True)
    _write_inputs(tmp_path, daily)

    with pytest.raises(Day2InputValidationError, match="duplicate trade_date"):
        validate_day2_input(tmp_path, as_of_date=AS_OF_DATE)


def test_future_trade_date_fails(tmp_path: Path) -> None:
    dates = _valid_dates().append(pd.DatetimeIndex(["2027-01-04"]))
    _write_inputs(tmp_path, _daily_frame(dates))

    with pytest.raises(Day2InputValidationError, match="future trade_date"):
        validate_day2_input(tmp_path, as_of_date=AS_OF_DATE)


def test_valid_588170_input_passes_with_optional_warnings(tmp_path: Path) -> None:
    _write_inputs(tmp_path, _daily_frame(_valid_dates()))

    result = validate_day2_input(tmp_path, as_of_date=AS_OF_DATE)

    assert result["validation_result"] == "pass"
    assert result["symbol"] == "588170"
    assert result["history_trading_days"] == 300
    assert result["short_history_warning"] is True
    assert result["missing_optional_features"] == [
        "shares_outstanding",
        "northbound_net_buy_cny",
    ]
