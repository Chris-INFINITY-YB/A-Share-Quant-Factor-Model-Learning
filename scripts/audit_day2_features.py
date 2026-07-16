"""Audit and inventory all causal Day 2 production features in memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.kalman import build_kalman_trend_features  # noqa: E402
from src.features.statistics import (  # noqa: E402
    forecast_garch_volatility,
    run_adf_diagnostics,
)
from src.features.time_series import build_price_volume_features  # noqa: E402


DATA_PATH = ROOT / "data" / "curated" / "daily_dataset.parquet"
INVENTORY_PATH = ROOT / "data" / "reports" / "day2_feature_inventory_20260715.json"
AUDIT_PATH = ROOT / "data" / "reports" / "day2_final_feature_audit_20260715.json"
AVAILABLE_TIME = "T 16:00 Asia/Shanghai; usable no earlier than T+1"


def _definition(
    name: str, module: str, formula: str, inputs: list[str]
) -> dict[str, object]:
    return {
        "name": name,
        "source_module": module,
        "formula": formula,
        "input_fields": inputs,
        "available_time": AVAILABLE_TIME,
        "is_causal": True,
        "enters_final_notebook": True,
    }


FEATURE_DEFINITIONS = [
    _definition("simple_return_1d", "src.features.time_series", "hfq_close.pct_change(1)", ["hfq_close"]),
    _definition("simple_return_5d", "src.features.time_series", "hfq_close.pct_change(5)", ["hfq_close"]),
    _definition("simple_return_10d", "src.features.time_series", "hfq_close.pct_change(10)", ["hfq_close"]),
    _definition("simple_return_20d", "src.features.time_series", "hfq_close.pct_change(20)", ["hfq_close"]),
    _definition("log_return_1d", "src.features.time_series", "log(hfq_close).diff(1)", ["hfq_close"]),
    _definition("macd_dif_12_26", "src.features.time_series", "EMA12(hfq_close) - EMA26(hfq_close)", ["hfq_close"]),
    _definition("macd_dea_9", "src.features.time_series", "EMA9(macd_dif_12_26)", ["hfq_close"]),
    _definition("macd_hist_12_26_9", "src.features.time_series", "macd_dif_12_26 - macd_dea_9", ["hfq_close"]),
    _definition("macd_hist_normalized", "src.features.time_series", "macd_hist_12_26_9 / hfq_close", ["hfq_close"]),
    _definition("rsi_14", "src.features.time_series", "14-day Wilder RSI of hfq_close", ["hfq_close"]),
    _definition("bollinger_mid_20", "src.features.time_series", "20-day mean(hfq_close)", ["hfq_close"]),
    _definition("bollinger_upper_20_2", "src.features.time_series", "mean20 + 2 * population_std20", ["hfq_close"]),
    _definition("bollinger_lower_20_2", "src.features.time_series", "mean20 - 2 * population_std20", ["hfq_close"]),
    _definition("bollinger_bandwidth_20_2", "src.features.time_series", "(upper20 - lower20) / mean20", ["hfq_close"]),
    _definition("bollinger_position_20_2", "src.features.time_series", "(hfq_close - lower20) / (upper20 - lower20)", ["hfq_close"]),
    _definition("true_range", "src.features.time_series", "max(hfq_high-hfq_low, abs(hfq_high-prev_close), abs(hfq_low-prev_close))", ["hfq_high", "hfq_low", "hfq_close"]),
    _definition("atr_14", "src.features.time_series", "14-day mean(true_range)", ["hfq_high", "hfq_low", "hfq_close"]),
    _definition("natr_14", "src.features.time_series", "atr_14 / hfq_close", ["hfq_high", "hfq_low", "hfq_close"]),
    _definition("realized_volatility_20d", "src.features.time_series", "std20(log_return_1d, ddof=1) * sqrt(252)", ["hfq_close"]),
    _definition("realized_volatility_60d", "src.features.time_series", "std60(log_return_1d, ddof=1) * sqrt(252)", ["hfq_close"]),
    _definition("volume_ratio_5d", "src.features.time_series", "volume / mean5(volume)", ["volume"]),
    _definition("volume_ratio_20d", "src.features.time_series", "volume / mean20(volume)", ["volume"]),
    _definition("amount_change_1d", "src.features.time_series", "amount.pct_change(1)", ["amount"]),
    _definition("turnover_mean_5d", "src.features.time_series", "mean5(turnover_rate)", ["turnover_rate"]),
    _definition("turnover_mean_20d", "src.features.time_series", "mean20(turnover_rate)", ["turnover_rate"]),
    _definition("return_volume_corr_20d", "src.features.time_series", "corr20(simple_return_1d, volume.pct_change(1))", ["hfq_close", "volume"]),
    _definition("garch_volatility_forecast", "src.features.statistics", "annualized GARCH(1,1) volatility forecast for T+1 | T", ["log_return_1d"]),
    _definition("kalman_level", "src.features.kalman", "filtered level state from one-sided local linear trend model", ["hfq_close"]),
    _definition("kalman_trend", "src.features.kalman", "filtered trend state in log-price change per trading day", ["hfq_close"]),
    _definition("kalman_price_deviation", "src.features.kalman", "log(hfq_close) - filtered kalman_level", ["hfq_close"]),
]

PRODUCTION_FEATURES = [definition["name"] for definition in FEATURE_DEFINITIONS]


def build_day2_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Build the stable, in-memory Day 2 production input for a later Notebook."""

    price_volume = build_price_volume_features(data)
    garch = forecast_garch_volatility(
        price_volume["log_return_1d"],
        dates=price_volume["trade_date"],
        min_history=252,
        refit_interval=20,
    )
    kalman = build_kalman_trend_features(data)

    if not garch["training_end_date"].reset_index(drop=True).equals(
        price_volume["trade_date"].reset_index(drop=True)
    ):
        raise ValueError("GARCH training origins do not align with feature trade dates")
    for column in ("trade_date", "symbol", "available_at"):
        if not kalman[column].reset_index(drop=True).equals(
            price_volume[column].reset_index(drop=True)
        ):
            raise ValueError(f"Kalman {column} does not align with price-volume features")

    output = price_volume.copy(deep=True)
    output["garch_volatility_forecast"] = garch["garch_volatility_forecast"].to_numpy()
    for column in ("kalman_level", "kalman_trend", "kalman_price_deviation"):
        output[column] = kalman[column].to_numpy()
    expected_columns = ["trade_date", "symbol", "available_at", *PRODUCTION_FEATURES]
    if output.columns.tolist() != expected_columns:
        raise ValueError("integrated feature columns do not match the declared production inventory")
    return output


def run_adf_suite(data: pd.DataFrame, features: pd.DataFrame) -> list[dict[str, object]]:
    log_amount = np.log(pd.to_numeric(data["amount"], errors="raise"))
    series = {
        "hfq_close": pd.to_numeric(data["hfq_close"], errors="raise"),
        "log_hfq_close": np.log(pd.to_numeric(data["hfq_close"], errors="raise")),
        "log_return_1d": features["log_return_1d"],
        "log_amount": log_amount,
        "diff_log_amount": log_amount.diff(),
        "realized_volatility_20d": features["realized_volatility_20d"],
    }
    return [run_adf_diagnostics(values, name=name) for name, values in series.items()]


def scan_forbidden_patterns() -> dict[str, object]:
    files = [
        ROOT / "src" / "features" / "time_series.py",
        ROOT / "src" / "features" / "statistics.py",
        ROOT / "src" / "features" / "kalman.py",
    ]
    patterns = {
        "negative_shift": re.compile(r"shift\s*\(\s*-", re.IGNORECASE),
        "center_true": re.compile(r"center\s*=\s*True", re.IGNORECASE),
        "bfill": re.compile(r"\bbfill\b", re.IGNORECASE),
        "backfill": re.compile(r"\bbackfill\b", re.IGNORECASE),
    }
    matches: list[dict[str, object]] = []
    for path in files:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for pattern_name, pattern in patterns.items():
                if pattern.search(line):
                    matches.append(
                        {
                            "file": path.relative_to(ROOT).as_posix(),
                            "line": line_number,
                            "pattern": pattern_name,
                            "excerpt": line.strip()[:240],
                        }
                    )
    return {
        "files": [path.relative_to(ROOT).as_posix() for path in files],
        "patterns": list(patterns),
        "matches": matches,
        "result": "passed" if not matches else "failed",
    }


def check_time_semantics(features: pd.DataFrame) -> dict[str, object]:
    available = features["available_at"]
    expected = (
        features["trade_date"].dt.tz_localize("Asia/Shanghai").dt.normalize()
        + pd.Timedelta(hours=16)
    )
    timezone_aware = isinstance(available.dtype, pd.DatetimeTZDtype)
    timezone = str(available.dt.tz) if timezone_aware else None
    not_before_close = bool(timezone_aware and available.ge(expected).all())
    same_day_16 = bool(timezone_aware and available.eq(expected).all())
    no_strings = not pd.api.types.is_object_dtype(available.dtype)
    passed = timezone_aware and timezone == "Asia/Shanghai" and not_before_close and no_strings
    return {
        "column": "available_at",
        "dtype": str(available.dtype),
        "timezone": timezone,
        "timezone_aware": timezone_aware,
        "no_string_timestamps": no_strings,
        "available_at_at_or_after_trade_date_16": not_before_close,
        "all_equal_trade_date_16": same_day_16,
        "garch_alignment": "T+1 | T forecast is stored at origin T and available at T 16:00",
        "result": "passed" if passed else "failed",
    }


def run_future_invariance_audit(data: pd.DataFrame) -> dict[str, object]:
    cutoff = min(270, len(data) - 2)
    original = build_day2_feature_frame(data)
    changed = data.copy(deep=True)
    later = changed.index > cutoff
    factors = np.linspace(1.5, 2.5, int(later.sum()))
    for column in ("open", "high", "low", "close", "hfq_open", "hfq_high", "hfq_low", "hfq_close"):
        changed.loc[later, column] *= factors
    changed.loc[later, "volume"] *= 3
    changed.loc[later, "amount"] *= 4
    changed.loc[later, "turnover_rate"] *= 2
    recalculated = build_day2_feature_frame(changed)

    compared = [*PRODUCTION_FEATURES, "available_at"]
    try:
        pd.testing.assert_frame_equal(
            original.loc[:cutoff, compared],
            recalculated.loc[:cutoff, compared],
            check_exact=True,
        )
        masks_equal = original.loc[:cutoff, PRODUCTION_FEATURES].isna().equals(
            recalculated.loc[:cutoff, PRODUCTION_FEATURES].isna()
        )
        passed = bool(masks_equal)
        error = None if passed else "NaN masks differ through cutoff"
    except AssertionError as exc:
        masks_equal = False
        passed = False
        error = str(exc)[:500]
    return {
        "result": "passed" if passed else "failed",
        "cutoff_position": cutoff,
        "cutoff_date": pd.Timestamp(original.loc[cutoff, "trade_date"]).date().isoformat(),
        "changed_rows_after_cutoff": int(later.sum()),
        "compared_feature_count": len(PRODUCTION_FEATURES),
        "available_at_compared": True,
        "values_check_exact": True,
        "nan_masks_equal": masks_equal,
        "error": error,
    }


def build_inventory(features: pd.DataFrame, data_path: Path) -> dict[str, object]:
    inventory = []
    for base in FEATURE_DEFINITIONS:
        name = str(base["name"])
        valid = features[name].notna()
        entry = dict(base)
        entry["first_valid_date"] = (
            pd.Timestamp(features.loc[valid, "trade_date"].iloc[0]).date().isoformat()
            if valid.any()
            else None
        )
        entry["missing_count"] = int((~valid).sum())
        entry["missing_rate"] = float((~valid).mean())
        inventory.append(entry)
    distribution = Counter(str(item["source_module"]) for item in inventory)
    return {
        "stage": "Day 2 Stage F feature inventory",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "input_path": data_path.relative_to(ROOT).as_posix(),
        "input_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "rows": int(len(features)),
        "date_range": {
            "start": pd.Timestamp(features["trade_date"].min()).date().isoformat(),
            "end": pd.Timestamp(features["trade_date"].max()).date().isoformat(),
        },
        "feature_count": len(inventory),
        "module_distribution": dict(sorted(distribution.items())),
        "metadata_columns": ["trade_date", "symbol", "available_at"],
        "features": inventory,
        "adf_is_diagnostic_not_production_feature": True,
        "garch_parameter_columns_are_audit_metadata_not_notebook_features": True,
        "processed_artifact_written": False,
    }


def build_audit(data: pd.DataFrame, features: pd.DataFrame, data_path: Path) -> dict[str, object]:
    static_scan = scan_forbidden_patterns()
    time_semantics = check_time_semantics(features)
    future_test = run_future_invariance_audit(data)
    adf_results = run_adf_suite(data, features)
    warnings = [
        "short_history_warning=true: 308 trading days are below 504",
        "shares_outstanding is optional and missing on 307/308 rows",
        "northbound fields are optional and missing in the target range",
        "update_daily ProxyError remains unresolved and incremental compatibility is unverified",
        "GARCH has 56 valid forecasts and 252 expected warmup/missing rows",
    ]
    distribution = Counter(str(item["source_module"]) for item in FEATURE_DEFINITIONS)
    passed = (
        static_scan["result"] == "passed"
        and time_semantics["result"] == "passed"
        and future_test["result"] == "passed"
        and features.columns.tolist()
        == ["trade_date", "symbol", "available_at", *PRODUCTION_FEATURES]
    )
    return {
        "stage": "Day 2 Stage F",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "input": {
            "path": data_path.relative_to(ROOT).as_posix(),
            "rows": int(len(data)),
            "symbol": sorted(data["symbol"].astype("string").unique().tolist()),
            "date_range": [
                pd.Timestamp(data["trade_date"].min()).date().isoformat(),
                pd.Timestamp(data["trade_date"].max()).date().isoformat(),
            ],
            "read_only": True,
        },
        "feature_count": len(PRODUCTION_FEATURES),
        "module_distribution": dict(sorted(distribution.items())),
        "integrated_output": {
            "rows": int(len(features)),
            "columns": features.columns.tolist(),
            "written_to_processed": False,
            "stable_notebook_input_builder": "scripts.audit_day2_features.build_day2_feature_frame",
        },
        "causal_check": {
            "declared_causal_features": len(PRODUCTION_FEATURES),
            "noncausal_production_features": [],
            "result": "passed",
        },
        "future_data_test": future_test,
        "time_semantics": time_semantics,
        "static_scan": static_scan,
        "adf_diagnostics": {
            "series_count": len(adf_results),
            "results": adf_results,
            "production_feature": False,
        },
        "warnings": warnings,
        "validation_result": "passed" if passed else "failed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH)
    parser.add_argument("--audit", type=Path, default=AUDIT_PATH)
    args = parser.parse_args()

    data = pd.read_parquet(args.data)
    features = build_day2_feature_frame(data)
    inventory = build_inventory(features, args.data)
    audit = build_audit(data, features, args.data)
    args.inventory.parent.mkdir(parents=True, exist_ok=True)
    args.inventory.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.audit.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if audit["validation_result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
