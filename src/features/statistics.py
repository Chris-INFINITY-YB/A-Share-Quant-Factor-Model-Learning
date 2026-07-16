"""Statistical diagnostics and causal volatility forecasts for Day 2.

The GARCH output is indexed by forecast origin: a row whose
``training_end_date`` is T contains the T+1 | T forecast and never uses an
observation after T. Volatility values are decimal, annualized standard
deviations; model fitting uses returns expressed in percent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.tsa.stattools import adfuller


ADF_NULL_HYPOTHESIS = "存在单位根"
GARCH_OUTPUT_COLUMNS = [
    "training_end_date",
    "forecast_date",
    "nobs",
    "fit_end_date",
    "fit_nobs",
    "garch_volatility_forecast",
    "omega",
    "alpha",
    "beta",
    "alpha_beta_sum",
    "converged",
    "failure_reason",
]


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def run_adf_diagnostics(
    series: pd.Series,
    *,
    name: str,
    significance: float = 0.05,
    min_observations: int = 20,
) -> dict[str, Any]:
    """Run an Augmented Dickey-Fuller unit-root diagnostic."""

    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    if not 0 < significance < 1:
        raise ValueError("significance must be between 0 and 1")
    _positive_integer(min_observations, "min_observations")

    numeric = pd.to_numeric(series, errors="coerce").dropna().astype("float64")
    if numeric.empty:
        raise ValueError(f"ADF diagnostic for {name!r} requires non-missing observations")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(f"ADF diagnostic for {name!r} requires finite observations")
    if len(numeric) < min_observations:
        raise ValueError(
            f"ADF diagnostic for {name!r} requires at least {min_observations} "
            f"observations; received {len(numeric)}"
        )
    if numeric.nunique(dropna=True) <= 1 or np.isclose(float(numeric.var(ddof=0)), 0.0):
        raise ValueError(f"ADF diagnostic for {name!r} is undefined for a constant series")

    try:
        statistic, pvalue, usedlag, nobs, critical_values, _ = adfuller(
            numeric.to_numpy(), autolag="AIC"
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"ADF diagnostic for {name!r} failed: {exc}") from exc

    return {
        "name": name,
        "statistic": float(statistic),
        "pvalue": float(pvalue),
        "usedlag": int(usedlag),
        "nobs": int(nobs),
        "critical_values": {str(key): float(value) for key, value in critical_values.items()},
        "null_hypothesis": ADF_NULL_HYPOTHESIS,
        "significance": float(significance),
        "conclusion": "拒绝原假设" if pvalue < significance else "不能拒绝原假设",
    }


@dataclass(frozen=True)
class _GarchFit:
    omega: float
    alpha: float
    beta: float
    converged: bool
    failure_reason: str | None


def _unpack_parameters(theta: np.ndarray) -> tuple[float, float, float]:
    omega = float(np.exp(np.clip(theta[0], -30.0, 30.0)))
    logits = np.array([0.0, theta[1], theta[2]], dtype="float64")
    logits -= float(logits.max())
    weights = np.exp(logits)
    weights /= weights.sum()
    alpha = float(0.999 * weights[1])
    beta = float(0.999 * weights[2])
    return omega, alpha, beta


def _conditional_variances(
    percent_returns: np.ndarray, omega: float, alpha: float, beta: float
) -> np.ndarray:
    unconditional = omega / max(1.0 - alpha - beta, 1e-6)
    sample_variance = float(np.var(percent_returns, ddof=1)) if len(percent_returns) > 1 else 0.0
    variances = np.empty(len(percent_returns), dtype="float64")
    variances[0] = max(sample_variance, unconditional, 1e-10)
    for position in range(1, len(percent_returns)):
        variances[position] = max(
            omega
            + alpha * percent_returns[position - 1] ** 2
            + beta * variances[position - 1],
            1e-10,
        )
    return variances


def _fit_garch_qmle(percent_returns: np.ndarray) -> _GarchFit:
    variance = max(float(np.var(percent_returns, ddof=1)), 1e-8)
    alpha_start, beta_start = 0.05, 0.90
    slack = 0.999 - alpha_start - beta_start
    initial = np.array(
        [
            np.log(max(variance * (1.0 - alpha_start - beta_start), 1e-8)),
            np.log(alpha_start / slack),
            np.log(beta_start / slack),
        ],
        dtype="float64",
    )

    def objective(theta: np.ndarray) -> float:
        omega, alpha, beta = _unpack_parameters(theta)
        conditional = _conditional_variances(percent_returns, omega, alpha, beta)
        value = 0.5 * np.sum(np.log(conditional) + percent_returns**2 / conditional)
        return float(value) if np.isfinite(value) else 1e100

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=[(-30.0, 30.0), (-20.0, 20.0), (-20.0, 20.0)],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    omega, alpha, beta = _unpack_parameters(np.asarray(result.x, dtype="float64"))
    valid = bool(
        result.success
        and np.isfinite(result.fun)
        and omega > 0
        and alpha >= 0
        and beta >= 0
        and alpha + beta < 1
    )
    reason = None if valid else str(result.message)[:300]
    return _GarchFit(omega, alpha, beta, valid, reason)


def _prepare_returns_and_dates(
    returns: pd.Series, dates: pd.Series | pd.Index | None
) -> tuple[pd.Series, pd.DatetimeIndex]:
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    if returns.empty:
        raise ValueError("returns must not be empty")
    numeric = pd.to_numeric(returns, errors="coerce").astype("float64").reset_index(drop=True)
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("returns must not contain infinite values")
    first_valid = numeric.first_valid_index()
    if first_valid is None:
        raise ValueError("returns must contain at least one non-missing observation")
    if numeric.iloc[first_valid:].isna().any():
        raise ValueError("returns may contain leading missing values but no internal missing values")

    if dates is None:
        if isinstance(returns.index, pd.DatetimeIndex):
            parsed = pd.DatetimeIndex(returns.index)
        else:
            raise ValueError("dates are required when returns does not have a DatetimeIndex")
    else:
        if len(dates) != len(returns):
            raise ValueError("dates and returns must have the same length")
        parsed_values = pd.to_datetime(pd.Series(dates).reset_index(drop=True), errors="coerce")
        if parsed_values.isna().any():
            raise ValueError("dates must contain parseable, non-missing values")
        parsed = pd.DatetimeIndex(parsed_values)
    if parsed.has_duplicates:
        raise ValueError("dates must be unique")
    if not parsed.is_monotonic_increasing:
        raise ValueError("dates must be strictly ascending")
    return numeric, parsed


def _forecast_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if len(dates) == 1:
        return pd.DatetimeIndex([dates[0] + pd.offsets.BDay(1)])
    values = list(dates[1:])
    values.append(dates[-1] + pd.offsets.BDay(1))
    return pd.DatetimeIndex(values)


def forecast_garch_volatility(
    returns: pd.Series,
    *,
    dates: pd.Series | pd.Index | None = None,
    min_history: int = 252,
    refit_interval: int = 20,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """Produce causal GARCH(1,1) T+1 | T forecasts on every input row.

    Parameters are estimated through T at the first eligible origin and every
    ``refit_interval`` origins thereafter. Between fits, variance is recursively
    updated with returns observed through T. Leading missing rows are retained.
    """

    _positive_integer(min_history, "min_history")
    _positive_integer(refit_interval, "refit_interval")
    _positive_integer(annualization_factor, "annualization_factor")
    numeric, parsed_dates = _prepare_returns_and_dates(returns, dates)
    output = pd.DataFrame(index=pd.RangeIndex(len(numeric)), columns=GARCH_OUTPUT_COLUMNS)
    output["training_end_date"] = parsed_dates
    output["forecast_date"] = _forecast_dates(parsed_dates)
    output["nobs"] = pd.Series(pd.NA, index=output.index, dtype="Int64")
    output["fit_nobs"] = pd.Series(pd.NA, index=output.index, dtype="Int64")
    for column in (
        "garch_volatility_forecast",
        "omega",
        "alpha",
        "beta",
        "alpha_beta_sum",
    ):
        output[column] = np.nan
    output["fit_end_date"] = pd.NaT
    output["converged"] = pd.Series(pd.NA, index=output.index, dtype="boolean")
    output["failure_reason"] = pd.Series(pd.NA, index=output.index, dtype="string")

    first_valid = int(numeric.first_valid_index())
    latest_fit: _GarchFit | None = None
    fit_end_date: pd.Timestamp | None = None
    fit_nobs: int | None = None
    for position in range(first_valid, len(numeric)):
        history = numeric.iloc[first_valid : position + 1].to_numpy(dtype="float64")
        nobs = len(history)
        output.at[position, "nobs"] = nobs
        if nobs < min_history:
            output.at[position, "failure_reason"] = (
                f"insufficient history: {nobs} < min_history {min_history}"
            )
            continue

        forecast_number = nobs - min_history
        should_refit = (
            latest_fit is None
            or not latest_fit.converged
            or forecast_number % refit_interval == 0
        )
        if should_refit:
            latest_fit = _fit_garch_qmle(history * 100.0)
            fit_end_date = parsed_dates[position]
            fit_nobs = nobs

        assert latest_fit is not None and fit_end_date is not None and fit_nobs is not None
        output.at[position, "fit_end_date"] = fit_end_date
        output.at[position, "fit_nobs"] = fit_nobs
        output.at[position, "omega"] = latest_fit.omega
        output.at[position, "alpha"] = latest_fit.alpha
        output.at[position, "beta"] = latest_fit.beta
        output.at[position, "alpha_beta_sum"] = latest_fit.alpha + latest_fit.beta
        output.at[position, "converged"] = latest_fit.converged
        output.at[position, "failure_reason"] = latest_fit.failure_reason
        if not latest_fit.converged:
            continue

        percent_history = history * 100.0
        conditional = _conditional_variances(
            percent_history, latest_fit.omega, latest_fit.alpha, latest_fit.beta
        )
        next_variance = max(
            latest_fit.omega
            + latest_fit.alpha * percent_history[-1] ** 2
            + latest_fit.beta * conditional[-1],
            0.0,
        )
        output.at[position, "garch_volatility_forecast"] = (
            np.sqrt(next_variance) / 100.0 * np.sqrt(annualization_factor)
        )
    return output


def compare_volatility_methods(
    returns: pd.Series,
    *,
    dates: pd.Series | pd.Index | None = None,
    min_history: int = 252,
    refit_interval: int = 20,
    realized_window: int = 20,
    ewma_decay: float = 0.94,
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """Compare causal GARCH, realized, and EWMA risk estimates.

    All estimates use data through origin T and are labeled for T+1. EWMA uses
    ``adjust=False`` and ``ewma_decay``; all volatility columns are annualized.
    """

    _positive_integer(realized_window, "realized_window")
    if not 0 < ewma_decay < 1:
        raise ValueError("ewma_decay must be between 0 and 1")
    numeric, parsed_dates = _prepare_returns_and_dates(returns, dates)
    output = forecast_garch_volatility(
        numeric,
        dates=parsed_dates,
        min_history=min_history,
        refit_interval=refit_interval,
        annualization_factor=annualization_factor,
    )
    annualizer = np.sqrt(annualization_factor)
    output["realized_volatility_20d"] = (
        numeric.rolling(realized_window, min_periods=realized_window).std(ddof=1) * annualizer
    )
    ewma_variance = numeric.pow(2).ewm(
        alpha=1.0 - ewma_decay, adjust=False, min_periods=realized_window
    ).mean()
    output["ewma_volatility"] = np.sqrt(ewma_variance) * annualizer
    output["ewma_decay"] = float(ewma_decay)
    output["annualization_factor"] = int(annualization_factor)
    output["annualized"] = True
    return output
