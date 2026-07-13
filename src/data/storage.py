from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def utc_stamp(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%M%S%fZ")


def write_raw_snapshot(
    root: Path, dataset: str, frame: pd.DataFrame, *, symbol: str,
    interface: str, parameters: dict[str, Any], fetched_at: datetime,
    provider_version: str, partitions: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    if frame.empty:
        raise ValueError("empty responses cannot be stored as successful snapshots")
    directory = root / "data" / "raw" / dataset / f"symbol={symbol}"
    for key, value in (partitions or {}).items():
        directory /= f"{key}={value}"
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"fetched_at={utc_stamp(fetched_at)}"
    data_path, meta_path = directory / f"{stem}.parquet", directory / f"{stem}.json"
    temp_data, temp_meta = data_path.with_suffix(".parquet.tmp"), meta_path.with_suffix(".json.tmp")
    frame.to_parquet(temp_data, index=False)
    checksum = hashlib.sha256(temp_data.read_bytes()).hexdigest()
    metadata = {
        "dataset": dataset, "symbol": symbol, "provider": "akshare", "interface": interface,
        "parameters": parameters, "akshare_version": provider_version,
        "fetched_at": fetched_at.isoformat(), "row_count": int(len(frame)),
        "checksum": checksum, "quality_status": "success",
    }
    temp_meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temp_data, data_path)
    os.replace(temp_meta, meta_path)
    return data_path, meta_path


def read_curated(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        raise RuntimeError(
            f"cannot read curated file {path}; archive the old data/curated directory and backfill again"
        ) from exc


def upsert_curated(path: Path, incoming: pd.DataFrame, keys: list[str], diff_dir: Path | None = None) -> pd.DataFrame:
    existing = read_curated(path)
    if existing.empty:
        combined = incoming.copy()
    elif incoming.empty:
        combined = existing.copy()
    else:
        old = existing.set_index(keys)
        new = incoming.set_index(keys)
        overlap = old.index.intersection(new.index)
        if len(overlap):
            common = old.columns.intersection(new.columns).difference(["fetched_at"])
            changed = old.loc[overlap, common].astype(str).ne(new.loc[overlap, common].astype(str)).any(axis=1)
            if changed.any() and diff_dir is not None:
                diff_dir.mkdir(parents=True, exist_ok=True)
                report = pd.concat({"stored": old.loc[overlap[changed]], "upstream": new.loc[overlap[changed]]})
                report.to_csv(diff_dir / f"upstream_diff_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.csv")
        only_new = new.loc[~new.index.isin(old.index)].reset_index()
        combined = pd.concat([existing, only_new], ignore_index=True)
    if not combined.empty:
        combined = combined.drop_duplicates(keys, keep="first").sort_values(keys).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".parquet.tmp")
    combined.to_parquet(temp, index=False)
    os.replace(temp, path)
    return combined


