from datetime import datetime, timezone

import pandas as pd

from src.data.build_dataset import build_daily_dataset
from src.data.normalize import normalize_benchmark, normalize_etf_daily, normalize_nav


def test_dataset_builds_when_all_share_requests_failed() -> None:
    now = datetime(2025, 1, 3, tzinfo=timezone.utc)
    daily_source = pd.DataFrame({"日期": ["2025-01-02"], "开盘": [1], "最高": [2], "最低": [1], "收盘": [2], "成交量": [1], "成交额": [1]})
    raw = normalize_etf_daily(daily_source, "588000", "raw", now)
    hfq = normalize_etf_daily(daily_source, "588000", "hfq", now)
    nav = normalize_nav(pd.DataFrame({"净值日期": ["2025-01-02"], "单位净值": [1], "累计净值": [1], "日增长率": [0]}), "588000", now, "Asia/Shanghai")
    benchmark = normalize_benchmark(daily_source, "000688", now)
    shares = pd.DataFrame({
        "statistics_date": pd.Series(dtype="datetime64[ns]"),
        "shares_outstanding": pd.Series(dtype="float64"),
        "available_at": pd.Series(dtype="object"),
    })
    result = build_daily_dataset(raw, hfq, nav, shares, benchmark)
    assert len(result) == 1
    assert pd.isna(result.loc[0, "shares_outstanding"])
    assert pd.isna(result.loc[0, "shares_age_days"])

