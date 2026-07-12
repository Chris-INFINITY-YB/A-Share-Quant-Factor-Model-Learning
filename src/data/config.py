from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AssetConfig:
    symbol: str
    exchange: str
    listing_date: str
    benchmark_symbol: str
    benchmark_name: str
    start_date: str
    timezone: str
    share_multiplier: float
    fetch: dict[str, Any]


def load_config(path: str | Path, symbol: str | None = None) -> AssetConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    target = raw["target"]
    data = raw["data"]
    configured_symbol = str(symbol or target["symbol"]).zfill(6)
    if len(configured_symbol) != 6 or not configured_symbol.isdigit():
        raise ValueError("ETF symbol must contain exactly six digits")
    exchange = str(target.get("exchange", "SSE")).upper()
    if exchange not in {"SSE", "SZSE"}:
        raise ValueError("target.exchange must be SSE or SZSE")
    return AssetConfig(
        symbol=configured_symbol,
        exchange=exchange,
        listing_date=str(target["listing_date"]),
        benchmark_symbol=str(raw["benchmark"]["symbol"]).zfill(6),
        benchmark_name=str(raw["benchmark"].get("name", "")),
        start_date=str(data["start_date"]),
        timezone=str(data.get("timezone", "Asia/Shanghai")),
        share_multiplier=float(data.get("sse_share_unit_multiplier", 10_000)),
        fetch=dict(raw.get("fetch", {})),
    )

