from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from .build_dataset import build_buy_hold_benchmark, build_daily_dataset, build_exogenous_daily, buy_hold_statistics
from .config import AssetConfig
from .fetch_akshare import AkshareClient, FetchResult
from .normalize import (
    normalize_actions,
    normalize_benchmark,
    normalize_etf_daily,
    normalize_interest_rate,
    normalize_market_turnover,
    normalize_nav,
    normalize_northbound,
    normalize_shares,
)
from .storage import read_curated, upsert_curated, write_raw_snapshot
from .validate import quality_report, write_quality_report

LOGGER = logging.getLogger(__name__)


def _snapshot(
    root: Path, dataset: str, result: FetchResult, config: AssetConfig,
    fetched_at: datetime, client: AkshareClient, partitions: dict[str, str] | None = None,
    symbol: str | None = None,
) -> None:
    write_raw_snapshot(
        root, dataset, result.frame, symbol=symbol or config.symbol,
        interface=result.interface, parameters=result.parameters, fetched_at=fetched_at,
        provider_version=client.version, partitions=partitions,
    )


def _atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temp, index=False)
    os.replace(temp, path)


def _empty_shares() -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": pd.Series(dtype="string"), "statistics_date": pd.Series(dtype="datetime64[ns]"),
        "shares_outstanding": pd.Series(dtype="float64"), "unit": pd.Series(dtype="string"),
        "available_at": pd.Series(dtype="object"), "source": pd.Series(dtype="string"),
        "fetched_at": pd.Series(dtype="object"),
    })


def _cached_response(root: Path, dataset: str, symbol: str, partitions: dict[str, str]) -> pd.DataFrame | None:
    directory = root / "data" / "raw" / dataset / f"symbol={symbol}"
    for key, value in partitions.items():
        directory /= f"{key}={value}"
    candidates = sorted(directory.glob("*.parquet")) if directory.exists() else []
    return pd.read_parquet(candidates[-1]) if candidates else None


def _fetch_shares(
    config: AssetConfig, client: AkshareClient, root: Path,
    trading_dates: pd.Series, fetched_at: datetime, failures: list[dict],
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    if config.exchange == "SZSE":
        try:
            result = client.szse_shares()
            _snapshot(root, "etf_shares_all", result, config, fetched_at, client, {"statistics_date": "latest"}, "ALL_SZSE")
            pieces.append(normalize_shares(result.frame, config.symbol, fetched_at, config.timezone, 1.0))
        except Exception as exc:
            failures.append({"dataset": "etf_shares", "date": "latest", "error": str(exc)})
        return pd.concat(pieces, ignore_index=True) if pieces else _empty_shares()

    for date_value in pd.to_datetime(trading_dates).drop_duplicates().sort_values():
        date = date_value.strftime("%Y%m%d")
        partitions = {"statistics_date": date}
        try:
            cached = _cached_response(root, "etf_shares_all", "ALL_SSE", partitions)
            if cached is None:
                result = client.sse_shares(date)
                _snapshot(root, "etf_shares_all", result, config, fetched_at, client, partitions, "ALL_SSE")
                cached = result.frame
            pieces.append(normalize_shares(cached, config.symbol, fetched_at, config.timezone, config.share_multiplier))
        except Exception as exc:
            LOGGER.warning("share fetch failed date=%s error=%s", date, exc)
            failures.append({"dataset": "etf_shares", "date": date, "error": str(exc)})
    return pd.concat(pieces, ignore_index=True).drop_duplicates(["symbol", "statistics_date"]) if pieces else _empty_shares()


def _fetch_actions(
    config: AssetConfig, client: AkshareClient, root: Path, start: str, end: str,
    fetched_at: datetime, failures: list[dict],
) -> pd.DataFrame:
    dividend_frame: pd.DataFrame | None = None
    split_frames: list[pd.DataFrame] = []
    try:
        result = client.dividends(config.symbol)
        dividend_frame = result.frame
        _snapshot(root, "corporate_actions", result, config, fetched_at, client, {"type": "dividend"})
    except Exception as exc:
        failures.append({"dataset": "corporate_actions", "type": "dividend", "error": str(exc)})
    for year in range(int(start[:4]), int(end[:4]) + 1):
        try:
            result = client.splits(year)
            _snapshot(root, "corporate_actions_all", result, config, fetched_at, client, {"type": "split", "year": str(year)}, "ALL_FUNDS")
            split_frames.append(result.frame)
        except Exception as exc:
            failures.append({"dataset": "corporate_actions", "type": "split", "year": year, "error": str(exc)})
    splits = pd.concat(split_frames, ignore_index=True) if split_frames else None
    return normalize_actions(dividend_frame, splits, config.symbol, fetched_at)


def _fetch_market_turnover(
    config: AssetConfig, client: AkshareClient, root: Path, trading_dates: pd.Series,
    fetched_at: datetime, failures: list[dict],
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for date_value in pd.to_datetime(trading_dates).drop_duplicates().sort_values():
        date = date_value.strftime("%Y%m%d")
        frames: dict[str, pd.DataFrame] = {}
        for exchange, method_name in (("sse", "sse_market_summary"), ("szse", "szse_market_summary")):
            partitions = {"trade_date": date, "exchange": exchange}
            try:
                cached = _cached_response(root, "market_turnover", "ALL_A", partitions)
                if cached is None:
                    result = getattr(client, method_name)(date)
                    _snapshot(root, "market_turnover", result, config, fetched_at, client, partitions, "ALL_A")
                    cached = result.frame
                frames[exchange] = cached
            except Exception as exc:
                failures.append({"dataset": "market_turnover", "exchange": exchange, "date": date, "error": str(exc)})
        if {"sse", "szse"}.issubset(frames):
            try:
                pieces.append(normalize_market_turnover(frames["sse"], frames["szse"], date_value, fetched_at, config.timezone))
            except Exception as exc:
                failures.append({"dataset": "market_turnover", "date": date, "error": str(exc)})
    if not pieces:
        return pd.DataFrame(columns=["trade_date", "sse_amount", "szse_amount", "market_total_amount", "available_at", "source", "fetched_at"])
    return pd.concat(pieces, ignore_index=True).drop_duplicates("trade_date", keep="last").sort_values("trade_date")


def _optional_fetch(
    dataset: str, call: Callable[[], FetchResult], normalize: Callable[[pd.DataFrame], pd.DataFrame],
    snapshot: Callable[[FetchResult], None], failures: list[dict],
) -> pd.DataFrame:
    try:
        result = call()
        snapshot(result)
        return normalize(result.frame)
    except Exception as exc:
        LOGGER.warning("optional fetch failed dataset=%s error=%s", dataset, exc)
        failures.append({"dataset": dataset, "optional": True, "error": str(exc)})
        return pd.DataFrame()


def _assert_curated_target(config: AssetConfig, root: Path) -> None:
    path = root / "data" / "curated" / "etf_daily.parquet"
    existing = read_curated(path)
    if existing.empty or "symbol" not in existing:
        return
    stored_symbols = set(existing["symbol"].astype(str).str.zfill(6).dropna().unique())
    if stored_symbols != {config.symbol}:
        raise RuntimeError(
            f"curated ETF symbols {sorted(stored_symbols)} do not match configured {config.symbol}; "
            "archive the old data/curated directory before backfilling the new target"
        )

def run_pipeline(
    config: AssetConfig, start: str, end: str, root: Path,
    client: AkshareClient | None = None,
) -> dict:
    if len(start) != 8 or len(end) != 8 or not start.isdigit() or not end.isdigit() or start > end:
        raise ValueError("start/end must be valid ordered YYYYMMDD strings")
    if start < config.listing_date.replace("-", ""):
        raise ValueError("start cannot precede the configured ETF listing date")
    _assert_curated_target(config, root)
    client = client or AkshareClient(**config.fetch)
    fetched_at = datetime.now(timezone.utc)
    failures: list[dict] = []
    curated = root / "data" / "curated"
    diff_dir = root / "data" / "reports" / "diffs"

    raw_result = client.etf_daily(config.symbol, start, end, "")
    _snapshot(root, "etf_daily", raw_result, config, fetched_at, client, {"adjust": "raw"})
    raw_new = normalize_etf_daily(raw_result.frame, config.symbol, "raw", fetched_at, config.timezone)
    hfq_result = client.etf_daily(config.symbol, start, end, "hfq")
    _snapshot(root, "etf_daily", hfq_result, config, fetched_at, client, {"adjust": "hfq"})
    hfq_new = normalize_etf_daily(hfq_result.frame, config.symbol, "hfq", fetched_at, config.timezone)
    daily = upsert_curated(curated / "etf_daily.parquet", pd.concat([raw_new, hfq_new]), ["symbol", "trade_date", "adjustment"], diff_dir)

    nav_result = client.nav(config.symbol, start, end)
    _snapshot(root, "etf_nav", nav_result, config, fetched_at, client)
    nav_new = normalize_nav(nav_result.frame, config.symbol, fetched_at, config.timezone)
    nav = upsert_curated(curated / "etf_nav.parquet", nav_new, ["symbol", "nav_date"], diff_dir)

    underlying_result = client.benchmark(config.benchmark_symbol, start, end)
    _snapshot(root, "benchmark_daily", underlying_result, config, fetched_at, client, {"role": "underlying"}, config.benchmark_symbol)
    underlying_new = normalize_benchmark(underlying_result.frame, config.benchmark_symbol, fetched_at, config.timezone)
    underlying = upsert_curated(curated / "benchmark_daily.parquet", underlying_new, ["benchmark_symbol", "trade_date"], diff_dir)

    market_new = _optional_fetch(
        "market_index",
        lambda: client.benchmark(config.market_index_symbol, start, end),
        lambda frame: normalize_benchmark(frame, config.market_index_symbol, fetched_at, config.timezone),
        lambda result: _snapshot(root, "benchmark_daily", result, config, fetched_at, client, {"role": "market"}, config.market_index_symbol),
        failures,
    )
    market_index = upsert_curated(curated / "market_index_daily.parquet", market_new, ["benchmark_symbol", "trade_date"], diff_dir)

    turnover_new = _fetch_market_turnover(config, client, root, raw_new["trade_date"], fetched_at, failures)
    market_turnover = upsert_curated(curated / "market_turnover.parquet", turnover_new, ["trade_date"], diff_dir)

    northbound_new = pd.DataFrame()
    if config.enable_northbound:
        northbound_new = _optional_fetch(
            "northbound_flow", lambda: client.northbound(),
            lambda frame: normalize_northbound(frame, fetched_at, config.timezone),
            lambda result: _snapshot(root, "northbound_flow", result, config, fetched_at, client, symbol="NORTHBOUND"),
            failures,
        )
    northbound = upsert_curated(curated / "northbound_flow.parquet", northbound_new, ["trade_date"], diff_dir)

    rate_new = _optional_fetch(
        "interest_rate",
        lambda: client.interest_rate(config.rate_market, config.rate_symbol, config.rate_indicator),
        lambda frame: normalize_interest_rate(frame, config.rate_name, fetched_at, config.timezone, config.rate_publication_time),
        lambda result: _snapshot(root, "interest_rate", result, config, fetched_at, client, {"rate": config.rate_name}, config.rate_name),
        failures,
    )
    interest_rate = upsert_curated(curated / "interest_rate.parquet", rate_new, ["rate_name", "observation_date"], diff_dir)

    shares_new = _fetch_shares(config, client, root, raw_new["trade_date"], fetched_at, failures)
    shares = upsert_curated(curated / "etf_shares.parquet", shares_new, ["symbol", "statistics_date"], diff_dir)
    actions_new = _fetch_actions(config, client, root, start, end, fetched_at, failures)
    actions = upsert_curated(curated / "corporate_actions.parquet", actions_new, ["symbol", "event_type", "ex_date"], diff_dir)

    raw = daily.loc[daily["adjustment"].eq("raw")].reset_index(drop=True)
    hfq = daily.loc[daily["adjustment"].eq("hfq")].reset_index(drop=True)
    exogenous = build_exogenous_daily(
        raw["trade_date"], underlying, market_index, market_turnover, northbound, interest_rate,
        timezone=config.timezone, decision_time=config.decision_time,
        max_rate_age_days=config.max_age_days["interest_rate"],
    )
    _atomic_parquet(curated / "exogenous_daily.parquet", exogenous)
    dataset = build_daily_dataset(
        raw, hfq, nav, shares, underlying, market_index, market_turnover, northbound, interest_rate,
        timezone=config.timezone, decision_time=config.decision_time, max_age_days=config.max_age_days,
    )
    _atomic_parquet(curated / "daily_dataset.parquet", dataset)
    buy_hold = build_buy_hold_benchmark(hfq)
    _atomic_parquet(curated / "buy_hold_benchmark.parquet", buy_hold)

    report = quality_report(
        config.symbol, config.benchmark_symbol, raw, hfq, nav, underlying, shares, dataset,
        failures, fetched_at, market_index=market_index, exogenous=exogenous,
        buy_hold=buy_hold, requested_end=end,
    )
    report["target_name"] = config.target_name
    report["underlying_index_name"] = config.benchmark_name
    report["market_index"] = config.market_index_symbol
    report["frequency"] = config.frequency
    report["corporate_action_rows"] = len(actions)
    report["buy_hold"].update(buy_hold_statistics(buy_hold))
    write_quality_report(root / "data" / "reports" / "data_quality.json", report)
    failed_path = root / "data" / "reports" / "failed_requests.json"
    failed_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def next_update_start(config: AssetConfig, root: Path) -> str:
    _assert_curated_target(config, root)
    daily = read_curated(root / "data" / "curated" / "etf_daily.parquet")
    raw = daily.loc[daily["adjustment"].eq("raw")] if not daily.empty else daily
    if raw.empty:
        return config.start_date
    return (pd.Timestamp(raw["trade_date"].max()) + pd.Timedelta(days=1)).strftime("%Y%m%d")
