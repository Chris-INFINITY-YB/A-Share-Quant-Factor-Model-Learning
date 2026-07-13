from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.build_dataset import build_daily_dataset
from src.data.config import AssetConfig
from src.data.fetch_akshare import FetchResult
from src.data.normalize import normalize_benchmark, normalize_etf_daily, normalize_nav, normalize_shares
from src.data.pipeline import next_update_start, run_pipeline
from src.data.storage import upsert_curated


NOW = datetime(2025, 4, 9, tzinfo=timezone.utc)


def _daily(close: float = 1.1) -> pd.DataFrame:
    return pd.DataFrame({"日期": ["2025-04-08"], "开盘": [1.0], "收盘": [close], "最高": [max(1.2, close)], "最低": [0.9], "成交量": [100], "成交额": [1000], "换手率": [1.0]})


def test_upsert_is_idempotent_and_keeps_stored_history(tmp_path: Path) -> None:
    path = tmp_path / "daily.parquet"
    first = normalize_etf_daily(_daily(1.1), "588170", "raw", NOW)
    changed = normalize_etf_daily(_daily(9.9), "588170", "raw", NOW)
    upsert_curated(path, first, ["symbol", "trade_date", "adjustment"], tmp_path / "diffs")
    result = upsert_curated(path, changed, ["symbol", "trade_date", "adjustment"], tmp_path / "diffs")
    assert len(result) == 1
    assert result.loc[0, "close"] == 1.1
    assert list((tmp_path / "diffs").glob("*.csv"))


def test_premium_uses_raw_close_and_share_age_is_preserved() -> None:
    raw = normalize_etf_daily(_daily(1.1), "588170", "raw", NOW)
    hfq = normalize_etf_daily(_daily(11.0), "588170", "hfq", NOW)
    nav = normalize_nav(pd.DataFrame({"净值日期": ["2025-04-07"], "单位净值": [1.0], "累计净值": [1.0], "日增长率": [0]}), "588170", NOW, "Asia/Shanghai")
    benchmark = normalize_benchmark(pd.DataFrame({"日期": ["2025-04-08"], "开盘": [1], "最高": [2], "最低": [1], "收盘": [2]}), "950125", NOW)
    shares = normalize_shares(pd.DataFrame({"基金代码": ["588170"], "统计日期": ["2025-04-07"], "基金份额": [1]}), "588170", NOW, "Asia/Shanghai", 10_000)
    result = build_daily_dataset(raw, hfq, nav, shares, benchmark)
    assert round(result.loc[0, "premium_rate_raw"], 10) == 0.1
    assert result.loc[0, "hfq_close"] == 11.0
    assert result.loc[0, "shares_observation_date"] == pd.Timestamp("2025-04-07")
    assert result.loc[0, "shares_age_days"] == 1


class FakeClient:
    version = "test"
    share_calls = 0

    def etf_daily(self, symbol, start, end, adjust):
        return FetchResult(_daily(11.0 if adjust == "hfq" else 1.1), "fund_etf_hist_em", {"symbol": symbol, "adjust": adjust})

    def nav(self, symbol, start, end):
        frame = pd.DataFrame({"净值日期": ["2025-04-08"], "单位净值": [1.0], "累计净值": [1.0], "日增长率": [0], "申购状态": ["开放"], "赎回状态": ["开放"]})
        return FetchResult(frame, "fund_etf_fund_info_em", {"fund": symbol})

    def benchmark(self, symbol, start, end):
        frame = pd.DataFrame({"日期": ["2025-04-08"], "开盘": [1], "最高": [2], "最低": [1], "收盘": [2], "成交量": [3], "成交金额": [4], "样本数量": [50], "滚动市盈率": [30]})
        return FetchResult(frame, "stock_zh_index_hist_csindex", {"symbol": symbol})

    def sse_shares(self, date):
        self.share_calls += 1
        frame = pd.DataFrame({"基金代码": ["588170"], "统计日期": ["2025-04-08"], "基金份额": [100]})
        return FetchResult(frame, "fund_etf_scale_sse", {"date": date})

    def dividends(self, symbol):
        frame = pd.DataFrame({"权益登记日": ["2025-04-08"], "除息日": ["2025-04-08"], "每份分红": ["每份派现金0.01元"], "分红发放日": ["2025-01-03"]})
        return FetchResult(frame, "fund_open_fund_info_em", {"symbol": symbol})

    def splits(self, year):
        frame = pd.DataFrame({"基金代码": ["588170"], "拆分折算日": ["2025-04-08"], "拆分类型": ["份额折算"], "拆分折算": [2.0]})
        return FetchResult(frame, "fund_cf_em", {"year": year})


def test_full_pipeline_twice_is_idempotent_and_share_cache_resumes(tmp_path: Path) -> None:
    config = AssetConfig("588170", "SSE", "2025-04-08", "950125", "上证科创板半导体材料设备主题指数", "20250408", "Asia/Shanghai", 10_000, {})
    client = FakeClient()
    report = run_pipeline(config, "20250408", "20250408", tmp_path, client)
    run_pipeline(config, "20250408", "20250408", tmp_path, client)
    assert report["status"] == "pass"
    assert (tmp_path / "data" / "curated" / "exogenous_daily.parquet").exists()
    assert (tmp_path / "data" / "curated" / "buy_hold_benchmark.parquet").exists()
    daily = pd.read_parquet(tmp_path / "data" / "curated" / "etf_daily.parquet")
    assert len(daily) == 2
    assert not daily.duplicated(["symbol", "trade_date", "adjustment"]).any()
    assert client.share_calls == 1
    assert next_update_start(config, tmp_path) == "20250409"

