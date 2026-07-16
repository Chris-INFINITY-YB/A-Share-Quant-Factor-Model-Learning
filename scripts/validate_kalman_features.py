"""Generate the Day 2 Stage E Kalman-feature validation report."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.kalman import (  # noqa: E402
    DEFAULT_KALMAN_PARAMETERS,
    build_kalman_trend_features,
)


DEFAULT_DATA_PATH = ROOT / "data" / "curated" / "daily_dataset.parquet"
DEFAULT_REPORT_PATH = ROOT / "data" / "reports" / "kalman_features_e_validation_20260715.json"


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def build_report(data_path: Path) -> dict[str, object]:
    data = pd.read_parquet(data_path)
    features = build_kalman_trend_features(data)

    cutoff_position = len(data) // 2
    changed = data.copy(deep=True)
    future = changed.index > cutoff_position
    changed.loc[future, "hfq_close"] *= np.linspace(1.5, 3.0, int(future.sum()))
    changed_features = build_kalman_trend_features(changed)
    causal_columns = [
        "kalman_level",
        "kalman_trend",
        "kalman_price_deviation",
        "available_at",
    ]
    try:
        pd.testing.assert_frame_equal(
            features.loc[:cutoff_position, causal_columns],
            changed_features.loc[:cutoff_position, causal_columns],
            check_exact=True,
        )
        future_invariance = True
        future_invariance_error = None
    except AssertionError as exc:
        future_invariance = False
        future_invariance_error = str(exc)[:500]

    numeric_columns = ["kalman_level", "kalman_trend", "kalman_price_deviation"]
    expected_dates = pd.to_datetime(data["trade_date"]).sort_values().reset_index(drop=True)
    date_alignment = features["trade_date"].reset_index(drop=True).equals(expected_dates)
    symbol_alignment = set(features["symbol"].astype(str)) == {"588170"}
    available_at_valid = bool(
        str(features["available_at"].dt.tz) == "Asia/Shanghai"
        and features["available_at"].dt.hour.eq(16).all()
        and (
            features["available_at"].dt.tz_localize(None).dt.normalize()
            == features["trade_date"].dt.normalize()
        ).all()
    )
    missing = {column: int(features[column].isna().sum()) for column in features.columns}
    finite_features = bool(np.isfinite(features[numeric_columns].to_numpy()).all())
    passed = bool(
        len(features) == len(data)
        and date_alignment
        and symbol_alignment
        and available_at_valid
        and finite_features
        and future_invariance
    )

    return {
        "stage": "Day 2 Stage E",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "input": {
            "path": _relative(data_path),
            "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "symbol": sorted(data["symbol"].astype("string").unique().tolist()),
            "rows": int(len(data)),
            "date_range": {
                "start": pd.Timestamp(data["trade_date"].min()).date().isoformat(),
                "end": pd.Timestamp(data["trade_date"].max()).date().isoformat(),
            },
            "observation": "log(hfq_close)",
            "read_only": True,
        },
        "state_space": {
            "state": ["level_t", "trend_t"],
            "transition_matrix": [[1.0, 1.0], [0.0, 1.0]],
            "observation_matrix": [[1.0, 0.0]],
            "method": "one-sided filtered Kalman update",
            "smoother_used": False,
        },
        "parameters": {
            **DEFAULT_KALMAN_PARAMETERS,
            "available_hour": 16,
            "timezone": "Asia/Shanghai",
            "parameter_estimation": "none; fixed defaults",
        },
        "output": {
            "rows": int(len(features)),
            "first_date": pd.Timestamp(features["trade_date"].iloc[0]).date().isoformat(),
            "last_date": pd.Timestamp(features["trade_date"].iloc[-1]).date().isoformat(),
            "columns": features.columns.tolist(),
            "missing_by_column": missing,
            "finite_numeric_features": finite_features,
            "date_alignment": date_alignment,
            "symbol_alignment": symbol_alignment,
            "available_at_valid": available_at_valid,
            "feature_ranges": {
                column: {
                    "min": float(features[column].min()),
                    "max": float(features[column].max()),
                }
                for column in numeric_columns
            },
        },
        "future_data_test": {
            "result": "passed" if future_invariance else "failed",
            "cutoff_position": cutoff_position,
            "cutoff_date": pd.Timestamp(features.loc[cutoff_position, "trade_date"])
            .date()
            .isoformat(),
            "changed_rows_after_cutoff": int(future.sum()),
            "compared_columns": causal_columns,
            "check_exact": True,
            "error": future_invariance_error,
        },
        "validation_result": "passed" if passed else "failed",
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
