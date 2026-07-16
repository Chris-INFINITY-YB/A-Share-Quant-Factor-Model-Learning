from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.statistics import (
    compare_volatility_methods,
    forecast_garch_volatility,
    run_adf_diagnostics,
)


def _stationary_returns(size: int, seed: int = 20260715) -> pd.Series:
    rng = np.random.default_rng(seed)
    values = np.empty(size, dtype="float64")
    values[0] = rng.normal(0.0, 0.01)
    for position in range(1, size):
        values[position] = 0.15 * values[position - 1] + rng.normal(0.0, 0.01)
    return pd.Series(values, index=pd.bdate_range("2025-01-02", periods=size))


def test_adf_returns_complete_diagnostic_for_stationary_series() -> None:
    result = run_adf_diagnostics(_stationary_returns(300), name="log_return_1d")

    assert {
        "name",
        "statistic",
        "pvalue",
        "usedlag",
        "nobs",
        "critical_values",
        "null_hypothesis",
        "significance",
        "conclusion",
    } <= result.keys()
    assert result["null_hypothesis"] == "存在单位根"
    assert result["conclusion"] in {"拒绝原假设", "不能拒绝原假设"}
    assert 0.0 <= result["pvalue"] <= 1.0


def test_adf_rejects_constant_series() -> None:
    with pytest.raises(ValueError, match="constant series"):
        run_adf_diagnostics(pd.Series(np.ones(100)), name="constant")


def test_adf_rejects_short_series() -> None:
    with pytest.raises(ValueError, match="at least 20 observations"):
        run_adf_diagnostics(pd.Series(np.arange(10.0)), name="short")


def test_garch_insufficient_history_preserves_rows_without_predictions() -> None:
    returns = _stationary_returns(251)
    result = forecast_garch_volatility(returns)

    assert len(result) == 251
    assert result["garch_volatility_forecast"].isna().all()
    assert result["converged"].isna().all()
    assert result["failure_reason"].dropna().str.contains("insufficient history").all()


def test_garch_output_structure_warmup_and_parameter_boundaries() -> None:
    returns = _stationary_returns(280)
    result = forecast_garch_volatility(returns, refit_interval=20)

    required = {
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
    }
    assert required <= set(result.columns)
    assert result.loc[:250, "garch_volatility_forecast"].isna().all()
    assert result.loc[251:, "garch_volatility_forecast"].notna().all()

    fitted = result.loc[result["converged"].fillna(False)]
    assert not fitted.empty
    assert fitted["omega"].gt(0).all()
    assert fitted["alpha"].ge(0).all()
    assert fitted["beta"].ge(0).all()
    assert fitted["alpha_beta_sum"].lt(1).all()
    assert fitted["training_end_date"].lt(fitted["forecast_date"]).all()
    assert fitted["fit_end_date"].le(fitted["training_end_date"]).all()


def test_garch_is_invariant_to_changes_after_cutoff() -> None:
    original = _stationary_returns(300)
    changed = original.copy()
    cutoff_position = 269
    changed.iloc[cutoff_position + 1 :] = changed.iloc[cutoff_position + 1 :] * -25 + 0.15

    first = forecast_garch_volatility(original, refit_interval=20)
    second = forecast_garch_volatility(changed, refit_interval=20)
    columns = [
        "garch_volatility_forecast",
        "omega",
        "alpha",
        "beta",
        "alpha_beta_sum",
        "converged",
        "fit_end_date",
        "fit_nobs",
    ]
    pd.testing.assert_frame_equal(
        first.loc[:cutoff_position, columns],
        second.loc[:cutoff_position, columns],
        check_exact=True,
    )


def test_volatility_comparison_uses_same_causal_timeline() -> None:
    returns = _stationary_returns(270)
    result = compare_volatility_methods(returns, ewma_decay=0.94)

    assert {
        "garch_volatility_forecast",
        "realized_volatility_20d",
        "ewma_volatility",
        "ewma_decay",
        "annualization_factor",
        "annualized",
    } <= set(result.columns)
    assert result["ewma_decay"].eq(0.94).all()
    assert result["annualization_factor"].eq(252).all()
    assert result["annualized"].all()
    assert result.loc[19:, "realized_volatility_20d"].notna().all()
    assert result.loc[19:, "ewma_volatility"].notna().all()
