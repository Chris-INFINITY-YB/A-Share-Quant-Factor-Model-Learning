from __future__ import annotations

import pandas as pd


def build_daily_dataset(
    raw_daily: pd.DataFrame, hfq_daily: pd.DataFrame, nav: pd.DataFrame,
    shares: pd.DataFrame, benchmark: pd.DataFrame,
) -> pd.DataFrame:
    base = benchmark[["benchmark_symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "constituent_count", "pe_ttm"]].rename(
        columns={c: f"benchmark_{c}" for c in ["open", "high", "low", "close", "volume", "amount"]}
    ).sort_values("trade_date")
    raw_cols = ["trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
    out = base.merge(raw_daily[raw_cols], on="trade_date", how="left")
    out = out.merge(hfq_daily[["trade_date", "open", "high", "low", "close"]].rename(columns={c: f"hfq_{c}" for c in ["open", "high", "low", "close"]}), on="trade_date", how="left")
    out = pd.merge_asof(
        out.sort_values("trade_date"),
        nav[["nav_date", "nav", "accumulated_nav", "available_at"]].sort_values("nav_date"),
        left_on="trade_date", right_on="nav_date", direction="backward",
    ).rename(columns={"nav_date": "nav_observation_date", "available_at": "nav_available_at"})
    out = pd.merge_asof(
        out.sort_values("trade_date"),
        shares[["statistics_date", "shares_outstanding", "available_at"]].sort_values("statistics_date"),
        left_on="trade_date", right_on="statistics_date", direction="backward",
    ).rename(columns={"statistics_date": "shares_observation_date", "available_at": "shares_available_at"})
    out["nav_age_days"] = (out["trade_date"] - out["nav_observation_date"]).dt.days
    out["shares_age_days"] = (out["trade_date"] - out["shares_observation_date"]).dt.days
    # Deliberately use real, unadjusted close. Never hfq_close.
    out["premium_rate_raw"] = out["close"] / out["nav"] - 1
    out["premium_available_at"] = out["nav_available_at"]
    return out.sort_values("trade_date").reset_index(drop=True)

