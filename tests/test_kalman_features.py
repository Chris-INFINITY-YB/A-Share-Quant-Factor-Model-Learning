from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.kalman import build_kalman_trend_features


def _price_frame(prices: np.ndarray | list[float]) -> pd.DataFrame:
    values = np.asarray(prices, dtype="float64")
    return pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2025-01-02", periods=len(values)),
            "symbol": "588170",
            "hfq_close": values,
        }
    )


def test_basic_output_preserves_rows_dates_symbol_and_input() -> None:
    data = _price_frame(10.0 * np.exp(np.linspace(0.0, 0.15, 80)))
    original = data.copy(deep=True)

    result = build_kalman_trend_features(data)

    pd.testing.assert_frame_equal(data, original)
    assert len(result) == len(data)
    pd.testing.assert_series_equal(result["trade_date"], data["trade_date"], check_names=False)
    pd.testing.assert_series_equal(
        result["symbol"].astype("object"), data["symbol"], check_names=False
    )
    assert result["trade_date"].max() == data["trade_date"].max()
    assert str(result["available_at"].dt.tz) == "Asia/Shanghai"
    assert result["available_at"].dt.hour.eq(16).all()
    assert result["available_at"].dt.date.tolist() == result["trade_date"].dt.date.tolist()
    assert {
        "kalman_level",
        "kalman_trend",
        "kalman_price_deviation",
    } <= set(result.columns)
    assert np.isfinite(
        result[["kalman_level", "kalman_trend", "kalman_price_deviation"]].to_numpy()
    ).all()


def test_outputs_are_invariant_to_prices_after_cutoff() -> None:
    positions = np.arange(120, dtype="float64")
    data = _price_frame(12.0 * np.exp(0.001 * positions + 0.01 * np.sin(positions / 7)))
    cutoff = 70
    changed = data.copy(deep=True)
    changed.loc[changed.index > cutoff, "hfq_close"] *= np.linspace(
        1.5, 3.0, len(changed) - cutoff - 1
    )

    original_features = build_kalman_trend_features(data)
    changed_features = build_kalman_trend_features(changed)

    columns = [
        "kalman_level",
        "kalman_trend",
        "kalman_price_deviation",
        "available_at",
    ]
    pd.testing.assert_frame_equal(
        original_features.loc[:cutoff, columns],
        changed_features.loc[:cutoff, columns],
        check_exact=True,
    )


@pytest.mark.parametrize(
    ("prices", "expected_trend_sign"),
    [
        (np.full(60, 10.0), 0),
        (10.0 * np.exp(np.linspace(0.0, 0.2, 60)), 1),
        (10.0 * np.exp(np.linspace(0.0, -0.2, 60)), -1),
    ],
)
def test_constant_and_monotonic_price_boundaries(
    prices: np.ndarray, expected_trend_sign: int
) -> None:
    result = build_kalman_trend_features(_price_frame(prices))

    assert np.isfinite(
        result[["kalman_level", "kalman_trend", "kalman_price_deviation"]].to_numpy()
    ).all()
    final_trend = float(result["kalman_trend"].iloc[-1])
    if expected_trend_sign == 0:
        assert abs(final_trend) < 1e-12
        assert result["kalman_price_deviation"].abs().max() < 1e-12
    else:
        assert np.sign(final_trend) == expected_trend_sign


def test_single_observation_is_supported() -> None:
    result = build_kalman_trend_features(_price_frame([10.0]))

    assert len(result) == 1
    assert result.loc[0, "kalman_level"] == pytest.approx(np.log(10.0))
    assert result.loc[0, "kalman_trend"] == pytest.approx(0.0)
    assert result.loc[0, "kalman_price_deviation"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("parameter", "message"),
    [
        ({"level_process_variance": -1.0}, "level_process_variance"),
        ({"trend_process_variance": -1.0}, "trend_process_variance"),
        ({"observation_variance": 0.0}, "observation_variance"),
        ({"initial_covariance": 0.0}, "initial_covariance"),
    ],
)
def test_invalid_covariance_parameters_fail_fast(
    parameter: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_kalman_trend_features(_price_frame([10.0, 10.1]), **parameter)
