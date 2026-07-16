from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from src.features.time_series import build_price_volume_features


EXPECTED_FEATURES = {
    "simple_return_1d",
    "simple_return_5d",
    "simple_return_10d",
    "simple_return_20d",
    "log_return_1d",
    "macd_dif_12_26",
    "macd_dea_9",
    "macd_hist_12_26_9",
    "macd_hist_normalized",
    "rsi_14",
    "bollinger_mid_20",
    "bollinger_upper_20_2",
    "bollinger_lower_20_2",
    "bollinger_bandwidth_20_2",
    "bollinger_position_20_2",
    "true_range",
    "atr_14",
    "natr_14",
    "realized_volatility_20d",
    "realized_volatility_60d",
    "volume_ratio_5d",
    "volume_ratio_20d",
    "amount_change_1d",
    "turnover_mean_5d",
    "turnover_mean_20d",
    "return_volume_corr_20d",
}


def _input_frame(rows: int = 100, *, close: np.ndarray | None = None) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=rows)
    values = close if close is not None else 10 + np.arange(rows) * 0.03 + np.sin(np.arange(rows) / 4) * 0.2
    values = np.asarray(values, dtype="float64")
    raw_close = values / 10
    raw_open = raw_close * 0.995
    hfq_open = values * 0.995
    volume = 10_000 + np.arange(rows) * 17 + (np.arange(rows) % 7) * 101
    return pd.DataFrame({
        "symbol": "588170",
        "trade_date": dates,
        "open": raw_open,
        "high": np.maximum(raw_open, raw_close) * 1.01,
        "low": np.minimum(raw_open, raw_close) * 0.99,
        "close": raw_close,
        "volume": volume,
        "amount": volume * raw_close,
        "turnover_rate": 0.01 + np.arange(rows) / 100_000,
        "hfq_open": hfq_open,
        "hfq_high": np.maximum(hfq_open, values) * 1.01,
        "hfq_low": np.minimum(hfq_open, values) * 0.99,
        "hfq_close": values,
    })


def test_normal_output_is_sorted_complete_and_does_not_modify_input() -> None:
    data = _input_frame().sample(frac=1, random_state=7).reset_index(drop=True)
    original = data.copy(deep=True)

    result = build_price_volume_features(data)

    pd.testing.assert_frame_equal(data, original)
    assert len(result) == len(data)
    assert set(result["symbol"]) == {"588170"}
    assert result["trade_date"].is_monotonic_increasing
    assert EXPECTED_FEATURES.issubset(result.columns)
    assert str(result["available_at"].dt.tz) == "Asia/Shanghai"
    assert result["available_at"].dt.hour.eq(16).all()


def test_indicator_warmups_remain_missing() -> None:
    result = build_price_volume_features(_input_frame())

    assert result["simple_return_5d"].iloc[:5].isna().all()
    assert result["simple_return_5d"].iloc[5:].notna().all()
    assert result["simple_return_10d"].iloc[:10].isna().all()
    assert result["simple_return_20d"].iloc[:20].isna().all()
    assert result["rsi_14"].iloc[:14].isna().all()
    assert result["rsi_14"].iloc[14:].notna().all()
    assert result["bollinger_mid_20"].iloc[:19].isna().all()
    assert result["bollinger_mid_20"].iloc[19:].notna().all()
    assert result["atr_14"].iloc[:13].isna().all()
    assert result["atr_14"].iloc[13:].notna().all()
    assert result["realized_volatility_20d"].iloc[:20].isna().all()
    assert result["realized_volatility_60d"].iloc[:60].isna().all()


@pytest.mark.parametrize(
    ("close", "expected"),
    [
        (np.linspace(10, 20, 40), 100.0),
        (np.linspace(20, 10, 40), 0.0),
        (np.full(40, 10.0), 50.0),
    ],
)
def test_rsi_boundaries_and_flat_price_definition(close: np.ndarray, expected: float) -> None:
    rsi = build_price_volume_features(_input_frame(40, close=close))["rsi_14"].dropna()

    assert rsi.between(0, 100).all()
    assert np.allclose(rsi.to_numpy(), expected)


def test_bollinger_and_atr_boundaries_have_no_infinities() -> None:
    result = build_price_volume_features(_input_frame())

    valid_bands = result.dropna(subset=["bollinger_upper_20_2", "bollinger_lower_20_2"])
    assert valid_bands["bollinger_upper_20_2"].ge(valid_bands["bollinger_lower_20_2"]).all()
    assert valid_bands["bollinger_bandwidth_20_2"].ge(0).all()
    assert result["true_range"].ge(0).all()
    assert result["atr_14"].dropna().ge(0).all()
    assert result["natr_14"].dropna().ge(0).all()
    numeric = result.select_dtypes(include="number")
    assert not np.isinf(numeric.to_numpy()).any()


def _duplicate_date(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([frame, frame.iloc[[-1]]], ignore_index=True)


def _set_value(column: str, value: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def mutate(frame: pd.DataFrame) -> pd.DataFrame:
        frame.loc[3, column] = value
        return frame

    return mutate


def _high_below_open(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[3, "high"] = frame.loc[3, "open"] * 0.9
    return frame


def _high_below_close(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[3, "high"] = frame.loc[3, "close"] * 0.9
    return frame


def _low_above_open(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[3, "low"] = frame.loc[3, "open"] * 1.1
    return frame


def _low_above_close(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[3, "low"] = frame.loc[3, "close"] * 1.1
    return frame


def _drop_amount(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns="amount")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_duplicate_date, "trade_date must be unique"),
        (_set_value("hfq_close", 0), "post-adjusted open/high/low/close must all be positive"),
        (_high_below_open, "raw OHLC relationship"),
        (_high_below_close, "raw OHLC relationship"),
        (_low_above_open, "raw OHLC relationship"),
        (_low_above_close, "raw OHLC relationship"),
        (_set_value("volume", -1), "volume must be nonnegative"),
        (_set_value("amount", -1), "amount must be nonnegative"),
        (_drop_amount, "missing required columns"),
    ],
)
def test_invalid_inputs_fail_fast(
    mutate: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_price_volume_features(mutate(_input_frame()))


def test_all_features_are_invariant_to_changes_after_cutoff() -> None:
    data = _input_frame(120)
    cutoff = 70
    original = build_price_volume_features(data)
    changed = data.copy(deep=True)
    later = changed.index > cutoff
    for column in ["open", "high", "low", "close", "hfq_open", "hfq_high", "hfq_low", "hfq_close"]:
        changed.loc[later, column] *= 1.8
    changed.loc[later, "volume"] *= 3
    changed.loc[later, "amount"] *= 4
    changed.loc[later, "turnover_rate"] *= 2

    recalculated = build_price_volume_features(changed)

    pd.testing.assert_frame_equal(
        original.loc[:cutoff].reset_index(drop=True),
        recalculated.loc[:cutoff].reset_index(drop=True),
        check_exact=False,
        rtol=1e-13,
        atol=1e-13,
    )
