from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .build_dataset import build_daily_dataset
from .config import AssetConfig
from .fetch_akshare import AkshareClient, FetchResult
from .normalize import normalize_actions, normalize_benchmark, normalize_etf_daily, normalize_nav, normalize_shares
from .storage import read_curated, upsert_curated, write_raw_snapshot
from .validate import quality_report, write_quality_report

LOGGER = logging.getLogger(__name__)


def _snapshot(root: Path, dataset: str, result: FetchResult, config: AssetConfig,
              fetched_at: datetime, client: AkshareClient, partitions: dict[str, str] | None = None,
              symbol: str | None = None) -> None:
    write_raw_snapshot(
        root, dataset, result.frame, symbol=symbol or config.symbol,
        interface=result.interface, parameters=result.parameters, fetched_at=fetched_at,
        provider_version=client.version, partitions=partitions,
    )


def _empty_shares() -> pd.DataFrame:
    return pd.DataFrame({"symbol": pd.Series(dtype="string"), "statistics_date": pd.Series(dtype="datetime64[ns]"), "shares_outstanding": pd.Series(dtype="float64"), "unit": pd.Series(dtype="string"), "available_at": pd.Series(dtype="object"), "source": pd.Series(dtype="string"), "fetched_at": pd.Series(dtype="object")})


def _cached_sse_share_response(root: Path, date: str) -> pd.DataFrame | None:
    directory = root / "data" / "raw" / "etf_shares_all" / "symbol=ALL_SSE" / f"statistics_date={date}"
    candidates = sorted(directory.glob("*.parquet")) if directory.exists() else []
    return pd.read_parquet(candidates[-1]) if candidates else None


def _fetch_shares(config: AssetConfig, client: AkshareClient, root: Path,
                  trading_dates: pd.Series, fetched_at: datetime,
                  failures: list[dict]) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    if config.exchange == "SZSE":
        # The current AKShare SZSE endpoint exposes only the latest snapshot.
        try:
            result = client.szse_shares()
            _snapshot(root, "etf_shares_all", result, config, fetched_at, client, {"statistics_date": "latest"}, "ALL_SZSE")
            pieces.append(normalize_shares(result.frame, config.symbol, fetched_at, config.timezone, 1.0))
        except Exception as exc:
            failures.append({"dataset": "etf_shares", "date": "latest", "error": str(exc)})
        return pd.concat(pieces, ignore_index=True) if pieces else _empty_shares()

    for date_value in pd.to_datetime(trading_dates).drop_duplicates().sort_values():
        date = date_value.strftime("%Y%m%d")
        try:
            cached = _cached_sse_share_response(root, date)
            if cached is None:
                result = client.sse_shares(date)
                _snapshot(root, "etf_shares_all", result, config, fetched_at, client, {"statistics_date": date}, "ALL_SSE")
                cached = result.frame
            pieces.append(normalize_shares(cached, config.symbol, fetched_at, config.timezone, config.share_multiplier))
        except Exception as exc:
            LOGGER.warning("share fetch failed date=%s error=%s", date, exc)
            failures.append({"dataset": "etf_shares", "date": date, "error": str(exc)})
    return pd.concat(pieces, ignore_index=True).drop_duplicates(["symbol", "statistics_date"]) if pieces else _empty_shares()


def _fetch_actions(config: AssetConfig, client: AkshareClient, root: Path,
                   start: str, end: str, fetched_at: datetime,
                   failures: list[dict]) -> pd.DataFrame:
    dividend_frame: pd.DataFrame | None = None
    split_frames: list[pd.DataFrame] = []
    try:
        result = client.dividends(config.symbol)
        dividend_frame = result.frame
        _snapshot(root, "corporate_actions", result, config, fetched_at, client, {"type": "dividend"})
    except Exception as exc:
        # An empty event response is recorded for manual review, never as a fake success file.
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


def run_pipeline(config: AssetConfig, start: str, end: str, root: Path,
                 client: AkshareClient | None = None) -> dict:
    if len(start) != 8 or len(end) != 8 or not start.isdigit() or not end.isdigit() or start > end:
        raise ValueError("start/end must be valid ordered YYYYMMDD strings")
    client = client or AkshareClient(**config.fetch)
    fetched_at = datetime.now(timezone.utc)
    failures: list[dict] = []
    curated = root / "data" / "curated"
    diff_dir = root / "data" / "reports" / "diffs"

    raw_result = client.etf_daily(config.symbol, start, end, "")
    _snapshot(root, "etf_daily", raw_result, config, fetched_at, client, {"adjust": "raw"})
    raw_new = normalize_etf_daily(raw_result.frame, config.symbol, "raw", fetched_at)
    hfq_result = client.etf_daily(config.symbol, start, end, "hfq")
    _snapshot(root, "etf_daily", hfq_result, config, fetched_at, client, {"adjust": "hfq"})
    hfq_new = normalize_etf_daily(hfq_result.frame, config.symbol, "hfq", fetched_at)
    daily = upsert_curated(curated / "etf_daily.parquet", pd.concat([raw_new, hfq_new]), ["symbol", "trade_date", "adjustment"], diff_dir)

    nav_result = client.nav(config.symbol, start, end)
    _snapshot(root, "etf_nav", nav_result, config, fetched_at, client)
    nav_new = normalize_nav(nav_result.frame, config.symbol, fetched_at, config.timezone)
    nav = upsert_curated(curated / "etf_nav.parquet", nav_new, ["symbol", "nav_date"], diff_dir)

    benchmark_result = client.benchmark(config.benchmark_symbol, start, end)
    _snapshot(root, "benchmark_daily", benchmark_result, config, fetched_at, client, symbol=config.benchmark_symbol)
    benchmark_new = normalize_benchmark(benchmark_result.frame, config.benchmark_symbol, fetched_at)
    benchmark = upsert_curated(curated / "benchmark_daily.parquet", benchmark_new, ["benchmark_symbol", "trade_date"], diff_dir)

    shares_new = _fetch_shares(config, client, root, benchmark_new["trade_date"], fetched_at, failures)
    shares = upsert_curated(curated / "etf_shares.parquet", shares_new, ["symbol", "statistics_date"], diff_dir)
    actions_new = _fetch_actions(config, client, root, start, end, fetched_at, failures)
    actions = upsert_curated(curated / "corporate_actions.parquet", actions_new, ["symbol", "event_type", "ex_date"], diff_dir)

    raw = daily.loc[daily["adjustment"].eq("raw")].reset_index(drop=True)
    hfq = daily.loc[daily["adjustment"].eq("hfq")].reset_index(drop=True)
    dataset = build_daily_dataset(raw, hfq, nav, shares, benchmark)
    dataset["symbol"] = config.symbol
    output = curated / "daily_dataset.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".parquet.tmp")
    dataset.to_parquet(temp, index=False)
    temp.replace(output)
    report = quality_report(config.symbol, config.benchmark_symbol, raw, hfq, nav, benchmark, shares, dataset, failures, fetched_at)
    report["corporate_action_rows"] = len(actions)
    write_quality_report(root / "data" / "reports" / "data_quality.json", report)
    (root / "data" / "reports" / "failed_requests.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def next_update_start(config: AssetConfig, root: Path) -> str:
    daily = read_curated(root / "data" / "curated" / "etf_daily.parquet")
    raw = daily.loc[daily["adjustment"].eq("raw")] if not daily.empty else daily
    if raw.empty:
        return config.start_date
    return (pd.Timestamp(raw["trade_date"].max()) + pd.Timedelta(days=1)).strftime("%Y%m%d")


