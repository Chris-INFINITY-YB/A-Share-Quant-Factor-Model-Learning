"""Causal Kalman-filter trend features for Day 2 Stage E."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_KALMAN_PARAMETERS = {
    "level_process_variance": 1e-5,
    "trend_process_variance": 1e-7,
    "observation_variance": 1e-4,
    "initial_covariance": 1.0,
    "initial_trend": 0.0,
}

REQUIRED_COLUMNS = {"symbol", "trade_date", "hfq_close"}


def _require_finite_nonnegative(value: float, name: str, *, positive: bool = False) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric value") from exc
    if not np.isfinite(converted) or converted < 0 or (positive and converted == 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a finite {qualifier} value")
    return converted


def _prepare_input(data: pd.DataFrame, expected_symbol: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame")
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(f"data is missing required columns: {missing}")
    if len(expected_symbol) != 6 or not expected_symbol.isdigit():
        raise ValueError("expected_symbol must contain exactly six digits")

    frame = data.loc[:, ["trade_date", "symbol", "hfq_close"]].copy(deep=True)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    if frame["trade_date"].isna().any():
        raise ValueError("trade_date must contain parseable values without missing rows")
    if frame["trade_date"].duplicated().any():
        raise ValueError("trade_date must be unique")
    frame = frame.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    if not frame["trade_date"].is_monotonic_increasing:
        raise ValueError("trade_date must be strictly ascending")

    if frame["symbol"].isna().any():
        raise ValueError("symbol must not contain missing values")
    frame["symbol"] = frame["symbol"].astype("string").str.zfill(6)
    symbols = set(frame["symbol"].unique())
    if symbols != {expected_symbol}:
        raise ValueError(f"symbol set {sorted(symbols)} does not match expected [{expected_symbol}]")

    prices = pd.to_numeric(frame["hfq_close"], errors="coerce").astype("float64")
    if prices.isna().any() or not np.isfinite(prices.to_numpy()).all():
        raise ValueError("hfq_close must contain finite numeric values without missing rows")
    if prices.le(0).any():
        raise ValueError("hfq_close must be strictly positive")
    frame["hfq_close"] = prices
    return frame


def _available_at(trade_date: pd.Series, timezone: str, available_hour: int) -> pd.Series:
    if isinstance(available_hour, bool) or not isinstance(available_hour, int):
        raise ValueError("available_hour must be an integer between 0 and 23")
    if not 0 <= available_hour <= 23:
        raise ValueError("available_hour must be an integer between 0 and 23")
    if not isinstance(timezone, str) or not timezone:
        raise ValueError("timezone must be a non-empty string")
    if trade_date.dt.tz is None:
        localized = trade_date.dt.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    else:
        localized = trade_date.dt.tz_convert(timezone)
    return localized.dt.normalize() + pd.Timedelta(hours=available_hour)


def build_kalman_trend_features(
    data: pd.DataFrame,
    *,
    level_process_variance: float = DEFAULT_KALMAN_PARAMETERS["level_process_variance"],
    trend_process_variance: float = DEFAULT_KALMAN_PARAMETERS["trend_process_variance"],
    observation_variance: float = DEFAULT_KALMAN_PARAMETERS["observation_variance"],
    initial_covariance: float = DEFAULT_KALMAN_PARAMETERS["initial_covariance"],
    initial_trend: float = DEFAULT_KALMAN_PARAMETERS["initial_trend"],
    available_hour: int = 16,
    timezone: str = "Asia/Shanghai",
    expected_symbol: str = "588170",
) -> pd.DataFrame:
    """Build one-sided local-linear-trend Kalman features from ``log(hfq_close)``.

    The state is ``[level_t, trend_t]`` with transition matrix
    ``[[1, 1], [0, 1]]`` and observation matrix ``[1, 0]``. Process and
    observation covariances are fixed function parameters; they are never
    estimated from the full sample. Each row is a filtered update using only
    observations through T. No smoother is used.

    ``kalman_level`` and ``kalman_price_deviation`` are in log-price units;
    ``kalman_trend`` is log-price change per trading day.
    """

    level_variance = _require_finite_nonnegative(
        level_process_variance, "level_process_variance"
    )
    trend_variance = _require_finite_nonnegative(
        trend_process_variance, "trend_process_variance"
    )
    measurement_variance = _require_finite_nonnegative(
        observation_variance, "observation_variance", positive=True
    )
    starting_covariance = _require_finite_nonnegative(
        initial_covariance, "initial_covariance", positive=True
    )
    starting_trend = _require_finite_nonnegative(abs(initial_trend), "abs(initial_trend)")
    starting_trend = float(np.copysign(starting_trend, float(initial_trend)))

    frame = _prepare_input(data, expected_symbol)
    observations = np.log(frame["hfq_close"].to_numpy(dtype="float64"))
    transition = np.array([[1.0, 1.0], [0.0, 1.0]], dtype="float64")
    observation = np.array([[1.0, 0.0]], dtype="float64")
    process_covariance = np.diag([level_variance, trend_variance])
    identity = np.eye(2, dtype="float64")

    state = np.array([observations[0], starting_trend], dtype="float64")
    covariance = identity * starting_covariance
    levels = np.empty(len(frame), dtype="float64")
    trends = np.empty(len(frame), dtype="float64")

    for position, price in enumerate(observations):
        if position:
            predicted_state = transition @ state
            predicted_covariance = (
                transition @ covariance @ transition.T + process_covariance
            )
        else:
            predicted_state = state
            predicted_covariance = covariance

        innovation = float(price - (observation @ predicted_state)[0])
        innovation_variance = float(
            (observation @ predicted_covariance @ observation.T)[0, 0]
            + measurement_variance
        )
        kalman_gain = predicted_covariance @ observation.T / innovation_variance
        state = predicted_state + kalman_gain[:, 0] * innovation

        # Joseph form preserves a symmetric positive-semidefinite covariance.
        residual_transform = identity - kalman_gain @ observation
        covariance = (
            residual_transform @ predicted_covariance @ residual_transform.T
            + kalman_gain * measurement_variance @ kalman_gain.T
        )
        covariance = (covariance + covariance.T) / 2.0
        levels[position] = state[0]
        trends[position] = state[1]

    output = frame.loc[:, ["trade_date", "symbol"]].copy()
    output["available_at"] = _available_at(frame["trade_date"], timezone, available_hour)
    output["kalman_level"] = levels
    output["kalman_trend"] = trends
    output["kalman_price_deviation"] = observations - levels
    return output
