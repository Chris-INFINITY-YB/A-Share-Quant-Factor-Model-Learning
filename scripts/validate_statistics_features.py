"""Generate the Stage D statistical-feature validation report."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.features.statistics import (
    compare_volatility_methods,
    run_adf_diagnostics,
)
from src.features.time_series import build_price_volume_features


DEFAULT_DATA_PATH = Path("data/curated/daily_dataset.parquet")
DEFAULT_REPORT_PATH = Path("data/reports/statistics_features_d_validation_20260715.json")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parameter_range(frame: pd.DataFrame, column: str) -> dict[str, float | None]:
    values = frame.loc[frame["converged"].fillna(False), column].dropna()
    if values.empty:
        return {"min": None, "max": None}
    return {"min": float(values.min()), "max": float(values.max())}


def build_report(data_path: Path) -> dict[str, object]:
    data = pd.read_parquet(data_path)
    features = build_price_volume_features(data)
    log_amount = np.log(pd.to_numeric(data["amount"], errors="raise"))
    if not np.isfinite(log_amount).all():
        raise ValueError("amount must be positive and finite for log(amount) ADF diagnostics")

    adf_series = {
        "hfq_close": pd.to_numeric(data["hfq_close"], errors="raise"),
        "log_hfq_close": np.log(pd.to_numeric(data["hfq_close"], errors="raise")),
        "log_return_1d": features["log_return_1d"],
        "log_amount": log_amount,
        "diff_log_amount": log_amount.diff(),
        "realized_volatility_20d": features["realized_volatility_20d"],
    }
    adf_results = [run_adf_diagnostics(series, name=name) for name, series in adf_series.items()]

    comparison = compare_volatility_methods(
        features["log_return_1d"],
        dates=features["trade_date"],
        min_history=252,
        refit_interval=20,
        realized_window=20,
        ewma_decay=0.94,
        annualization_factor=252,
    )
    successful = comparison["garch_volatility_forecast"].notna()
    eligible = comparison["nobs"].ge(252).fillna(False)
    converged = comparison.loc[eligible, "converged"].fillna(False)
    successful_rows = comparison.loc[successful]

    arch_version = _package_version("arch")
    return {
        "stage": "Day 2 Stage D",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "data": {
            "path": data_path.as_posix(),
            "symbol": sorted(data["symbol"].astype("string").unique().tolist()),
            "rows": int(len(data)),
            "date_range": {
                "start": pd.Timestamp(data["trade_date"].min()).date().isoformat(),
                "end": pd.Timestamp(data["trade_date"].max()).date().isoformat(),
            },
            "read_only_validation": True,
        },
        "dependencies": {
            "statsmodels": _package_version("statsmodels"),
            "arch": arch_version,
            "arch_status": "available" if arch_version else "not installed; no installation attempted",
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scipy": _package_version("scipy"),
        },
        "adf": {
            "series_count": len(adf_results),
            "null_hypothesis": "存在单位根",
            "results": adf_results,
        },
        "garch": {
            "model": "GARCH(1,1) Gaussian QMLE",
            "implementation": "NumPy/SciPy constrained parameterization",
            "forecast_semantics": "T+1 | T; observations after T are never used",
            "input_scale": "log returns multiplied by 100 for fitting",
            "output_scale": "decimal annualized volatility",
            "min_history": 252,
            "refit_interval": 20,
            "annualization_factor": 252,
            "input_rows": int(len(comparison)),
            "valid_return_observations": int(features["log_return_1d"].notna().sum()),
            "prediction_count": int(successful.sum()),
            "first_training_end_date": (
                pd.Timestamp(successful_rows["training_end_date"].iloc[0]).date().isoformat()
                if not successful_rows.empty
                else None
            ),
            "first_forecast_date": (
                pd.Timestamp(successful_rows["forecast_date"].iloc[0]).date().isoformat()
                if not successful_rows.empty
                else None
            ),
            "last_training_end_date": (
                pd.Timestamp(successful_rows["training_end_date"].iloc[-1]).date().isoformat()
                if not successful_rows.empty
                else None
            ),
            "last_forecast_date": (
                pd.Timestamp(successful_rows["forecast_date"].iloc[-1]).date().isoformat()
                if not successful_rows.empty
                else None
            ),
            "missing_prediction_count": int(comparison["garch_volatility_forecast"].isna().sum()),
            "refit_count": int(comparison.loc[eligible, "fit_end_date"].nunique()),
            "parameter_ranges": {
                name: _parameter_range(comparison, name)
                for name in ("omega", "alpha", "beta", "alpha_beta_sum")
            },
            "eligible_origin_count": int(eligible.sum()),
            "converged_origin_count": int(converged.sum()),
            "convergence_ratio": float(converged.mean()) if len(converged) else None,
            "failure_reasons": sorted(
                comparison.loc[eligible, "failure_reason"].dropna().astype(str).unique().tolist()
            ),
        },
        "volatility_comparison": {
            "purpose": "risk-state method comparison only; no investment conclusion",
            "timeline": "all estimates use information through T and are labeled for T+1",
            "realized_window": 20,
            "realized_annualized": True,
            "ewma_decay": 0.94,
            "ewma_adjust": False,
            "ewma_annualized": True,
            "realized_non_missing": int(comparison["realized_volatility_20d"].notna().sum()),
            "ewma_non_missing": int(comparison["ewma_volatility"].notna().sum()),
        },
        "validation_result": "passed" if successful.any() and bool(converged.all()) else "failed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    report = build_report(args.data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["validation_result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
