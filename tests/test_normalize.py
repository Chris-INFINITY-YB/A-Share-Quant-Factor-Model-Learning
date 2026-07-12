from datetime import datetime, timezone

import pandas as pd

from src.data.normalize import normalize_benchmark, normalize_etf_daily, normalize_nav, normalize_shares


NOW = datetime(2025, 1, 3, tzinfo=timezone.utc)


def test_daily_maps_columns_preserves_symbol_percentage_and_order() -> None:
    source = pd.DataFrame({
        "日期": ["2025-01-03", "2025-01-02", "2025-01-02"],
        "开盘": [1.1, 1.0, 1.0], "收盘": [1.2, 1.1, 1.1],
        "最高": [1.3, 1.2, 1.2], "最低": [1.0, 0.9, 0.9],
        "成交量": [30, 20, 20], "成交额": [300, 200, 200], "换手率": [1.25, 2.0, 2.0],
    })
    result = normalize_etf_daily(source, "000001", "raw", NOW)
    assert result["symbol"].tolist() == ["000001", "000001"]
    assert result["trade_date"].is_monotonic_increasing
    assert result["turnover_rate"].tolist() == [0.02, 0.0125]


def test_nav_percentage_and_conservative_availability() -> None:
    source = pd.DataFrame({"净值日期": ["2025-01-02"], "单位净值": [1.1], "累计净值": [1.2], "日增长率": [1.25], "申购状态": ["开放"], "赎回状态": ["开放"]})
    result = normalize_nav(source, "588000", NOW, "Asia/Shanghai")
    assert result.loc[0, "nav_return"] == 0.0125
    assert result.loc[0, "available_at"].date() > result.loc[0, "nav_date"].date()


def test_documented_units_are_converted() -> None:
    benchmark = pd.DataFrame({"日期": ["2025-01-02"], "开盘": [1], "最高": [2], "最低": [1], "收盘": [2], "成交量": [3], "成交金额": [4]})
    normalized = normalize_benchmark(benchmark, "000688", NOW)
    assert normalized.loc[0, "volume"] == 3_000_000
    assert normalized.loc[0, "amount"] == 400_000_000
    shares = pd.DataFrame({"基金代码": ["588000"], "统计日期": ["2025-01-02"], "基金份额": [123.4]})
    normalized_shares = normalize_shares(shares, "588000", NOW, "Asia/Shanghai", 10_000)
    assert normalized_shares.loc[0, "shares_outstanding"] == 1_234_000
    assert normalized_shares.loc[0, "unit"] == "share"

