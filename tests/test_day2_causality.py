from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.audit_day2_features import (
    PRODUCTION_FEATURES,
    build_day2_feature_frame,
    scan_forbidden_patterns,
)


def _ohlcv_frame(rows: int = 300) -> pd.DataFrame:
    positions = np.arange(rows, dtype="float64")
    hfq_close = 10.0 * np.exp(0.001 * positions + 0.015 * np.sin(positions / 9))
    hfq_open = hfq_close * (1.0 + 0.002 * np.sin(positions / 5))
    raw_close = hfq_close / 10.0
    raw_open = hfq_open / 10.0
    volume = (100_000 + positions * 73 + (positions % 11) * 509).astype("int64")
    return pd.DataFrame(
        {
            "symbol": "588170",
            "trade_date": pd.bdate_range("2025-01-02", periods=rows),
            "open": raw_open,
            "high": np.maximum(raw_open, raw_close) * 1.01,
            "low": np.minimum(raw_open, raw_close) * 0.99,
            "close": raw_close,
            "volume": volume,
            "amount": volume * raw_close,
            "turnover_rate": 0.01 + positions / 1_000_000,
            "hfq_open": hfq_open,
            "hfq_high": np.maximum(hfq_open, hfq_close) * 1.01,
            "hfq_low": np.minimum(hfq_open, hfq_close) * 0.99,
            "hfq_close": hfq_close,
        }
    )


def test_all_production_features_are_invariant_to_future_changes() -> None:
    data = _ohlcv_frame()
    cutoff = 269
    changed = data.copy(deep=True)
    later = changed.index > cutoff
    factors = np.linspace(1.5, 2.5, int(later.sum()))
    for column in (
        "open",
        "high",
        "low",
        "close",
        "hfq_open",
        "hfq_high",
        "hfq_low",
        "hfq_close",
    ):
        changed.loc[later, column] *= factors
    changed.loc[later, "volume"] *= 3
    changed.loc[later, "amount"] *= 4
    changed.loc[later, "turnover_rate"] *= 2

    original = build_day2_feature_frame(data)
    recalculated = build_day2_feature_frame(changed)
    compared = [*PRODUCTION_FEATURES, "available_at"]

    pd.testing.assert_frame_equal(
        original.loc[:cutoff, compared],
        recalculated.loc[:cutoff, compared],
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        original.loc[:cutoff, PRODUCTION_FEATURES].isna(),
        recalculated.loc[:cutoff, PRODUCTION_FEATURES].isna(),
        check_exact=True,
    )


def test_integrated_interface_has_stable_columns_and_time_semantics() -> None:
    data = _ohlcv_frame()
    result = build_day2_feature_frame(data)
    expected_available_at = (
        result["trade_date"].dt.tz_localize("Asia/Shanghai").dt.normalize()
        + pd.Timedelta(hours=16)
    )

    assert len(PRODUCTION_FEATURES) == 30
    assert len(set(PRODUCTION_FEATURES)) == 30
    assert result.columns.tolist() == [
        "trade_date",
        "symbol",
        "available_at",
        *PRODUCTION_FEATURES,
    ]
    assert len(result) == len(data)
    assert result["trade_date"].equals(data["trade_date"])
    assert set(result["symbol"]) == {"588170"}
    assert str(result["available_at"].dt.tz) == "Asia/Shanghai"
    assert result["available_at"].eq(expected_available_at).all()
    assert result["garch_volatility_forecast"].notna().any()


def test_production_modules_contain_no_forbidden_causal_patterns() -> None:
    result = scan_forbidden_patterns()

    assert result["result"] == "passed"
    assert result["matches"] == []
