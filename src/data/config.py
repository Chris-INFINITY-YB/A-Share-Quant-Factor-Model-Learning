from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AssetConfig:
    # Keep the original positional fields first for compatibility with existing callers.
    symbol: str
    exchange: str
    listing_date: str
    benchmark_symbol: str
    benchmark_name: str
    start_date: str
    timezone: str
    share_multiplier: float
    fetch: dict[str, Any]
    target_name: str = ""
    market_index_symbol: str = "000300"
    market_index_name: str = "沪深300"
    frequency: str = "daily"
    decision_time: str = "16:00:00"
    rate_name: str = "shibor_overnight"
    rate_market: str = "上海银行同业拆借市场"
    rate_symbol: str = "Shibor人民币"
    rate_indicator: str = "隔夜"
    rate_publication_time: str = "12:00:00"
    enable_northbound: bool = True
    max_age_days: dict[str, int] = field(default_factory=lambda: {"nav": 7, "shares": 45, "interest_rate": 7})
    initial_capital: float = 1_000_000.0
    transaction_cost_bps: float = 0.0


def _six_digit(value: Any, label: str) -> str:
    symbol = str(value).zfill(6)
    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"{label} must contain exactly six digits")
    return symbol


def load_config(path: str | Path, symbol: str | None = None) -> AssetConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    target = raw["target"]
    data = raw["data"]
    configured_symbol = _six_digit(symbol or target["symbol"], "ETF symbol")
    target_symbol = _six_digit(target["symbol"], "target.symbol")
    if symbol is not None and configured_symbol != target_symbol:
        raise ValueError("--symbol may not override target metadata; edit config/assets.yaml")
    exchange = str(target.get("exchange", "SSE")).upper()
    if exchange not in {"SSE", "SZSE"}:
        raise ValueError("target.exchange must be SSE or SZSE")
    frequency = str(data.get("frequency", "daily")).lower()
    if frequency != "daily":
        raise ValueError("Day 1 pipeline supports daily frequency only")

    legacy_benchmark = raw.get("benchmark", {})
    underlying_symbol = target.get("underlying_index", legacy_benchmark.get("symbol"))
    if underlying_symbol is None:
        raise ValueError("target.underlying_index is required")
    market_index = raw.get("market_index", {"symbol": "000300", "name": "沪深300"})
    rate = raw.get("interest_rate", {})
    max_age = data.get("max_age_days", {})
    buy_hold = raw.get("buy_hold", {})
    optional = raw.get("optional_sources", {})
    listing_date = str(target["listing_date"])
    start_date = str(data.get("start_date", listing_date.replace("-", "")))
    if start_date < listing_date.replace("-", ""):
        raise ValueError("data.start_date cannot precede target.listing_date")

    return AssetConfig(
        symbol=configured_symbol,
        exchange=exchange,
        listing_date=listing_date,
        benchmark_symbol=_six_digit(underlying_symbol, "target.underlying_index"),
        benchmark_name=str(target.get("underlying_index_name", legacy_benchmark.get("name", ""))),
        start_date=start_date,
        timezone=str(data.get("timezone", "Asia/Shanghai")),
        share_multiplier=float(data.get("sse_share_unit_multiplier", 10_000)),
        fetch=dict(raw.get("fetch", {})),
        target_name=str(target.get("name", "")),
        market_index_symbol=_six_digit(market_index.get("symbol", "000300"), "market_index.symbol"),
        market_index_name=str(market_index.get("name", "沪深300")),
        frequency=frequency,
        decision_time=str(data.get("decision_time", "16:00:00")),
        rate_name=str(rate.get("name", "shibor_overnight")),
        rate_market=str(rate.get("market", "上海银行同业拆借市场")),
        rate_symbol=str(rate.get("symbol", "Shibor人民币")),
        rate_indicator=str(rate.get("indicator", "隔夜")),
        rate_publication_time=str(rate.get("publication_time", "12:00:00")),
        enable_northbound=bool(optional.get("northbound_flow", True)),
        max_age_days={"nav": int(max_age.get("nav", 7)), "shares": int(max_age.get("shares", 45)), "interest_rate": int(max_age.get("interest_rate", 7))},
        initial_capital=float(buy_hold.get("initial_capital", 1_000_000)),
        transaction_cost_bps=float(buy_hold.get("transaction_cost_bps", 0)),
    )
