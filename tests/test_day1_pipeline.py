from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.data.build_dataset import build_buy_hold_benchmark, build_daily_dataset, build_exogenous_daily
from src.data.config import load_config
from src.data.normalize import normalize_benchmark, normalize_etf_daily, normalize_interest_rate, normalize_nav
from src.data.pipeline import next_update_start

NOW = datetime(2025, 4, 11, tzinfo=timezone.utc)


def _daily(dates: list[str], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "日期": dates,
        "开盘": closes,
        "最高": [value + 0.1 for value in closes],
        "最低": [value - 0.1 for value in closes],
        "收盘": closes,
        "成交量": [100] * len(dates),
        "成交额": [1000] * len(dates),
        "换手率": [1.0] * len(dates),
        "涨跌幅": [0.0] * len(dates),
    })


def test_config_fixes_target_and_underlying_index() -> None:
    config = load_config(Path("config/assets.yaml"))
    assert config.symbol == "588170"
    assert config.listing_date == "2025-04-08"
    assert config.benchmark_symbol == "950125"
    assert config.frequency == "daily"


def test_same_day_nav_is_not_known_at_close() -> None:
    raw_source = _daily(["2025-04-08"], [1.1])
    raw = normalize_etf_daily(raw_source, "588170", "raw", NOW)
    hfq = normalize_etf_daily(raw_source, "588170", "hfq", NOW)
    nav = normalize_nav(
        pd.DataFrame({"净值日期": ["2025-04-08"], "单位净值": [1.0], "累计净值": [1.0], "日增长率": [0]}),
        "588170", NOW, "Asia/Shanghai",
    )
    underlying = normalize_benchmark(_daily(["2025-04-08"], [1000]), "950125", NOW)
    shares = pd.DataFrame(columns=["statistics_date", "shares_outstanding", "available_at"])
    result = build_daily_dataset(raw, hfq, nav, shares, underlying)
    assert pd.isna(result.loc[0, "nav"])
    assert pd.isna(result.loc[0, "premium_rate_raw"])


def test_interest_rate_is_joined_only_after_publication() -> None:
    dates = pd.Series(pd.to_datetime(["2025-04-08", "2025-04-09"]), name="trade_date")
    underlying = normalize_benchmark(_daily(["2025-04-08", "2025-04-09"], [1000, 1010]), "950125", NOW)
    rates = normalize_interest_rate(
        pd.DataFrame({"报告日": ["2025-04-08"], "利率": [1.75], "涨跌": [1.0]}),
        "shibor_overnight", NOW, "Asia/Shanghai", "17:00:00",
    )
    result = build_exogenous_daily(dates, underlying, interest_rate=rates)
    assert pd.isna(result.loc[0, "interest_rate"])
    assert result.loc[1, "interest_rate"] == 0.0175
    assert result.loc[1, "rate_age_days"] == 1


def test_buy_hold_starts_at_one_and_matches_hfq_returns() -> None:
    hfq = normalize_etf_daily(_daily(["2025-04-08", "2025-04-09", "2025-04-10"], [1.0, 1.02, 0.99]), "588170", "hfq", NOW)
    result = build_buy_hold_benchmark(hfq)
    assert result.loc[0, "benchmark_nav"] == 1.0
    assert result.loc[0, "benchmark_daily_return"] == 0.0
    assert round(result.loc[1, "benchmark_daily_return"], 10) == 0.02
    assert result.loc[2, "benchmark_nav"] == 0.99
    assert result["benchmark_drawdown"].min() < 0
def test_old_curated_target_must_be_archived(tmp_path: Path) -> None:
    path = tmp_path / "data" / "curated" / "etf_daily.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({
        "symbol": ["588080"], "trade_date": [pd.Timestamp("2025-04-08")], "adjustment": ["raw"]
    }).to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match="do not match configured 588170"):
        next_update_start(load_config(Path("config/assets.yaml")), tmp_path)
