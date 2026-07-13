from __future__ import annotations

import math

import pandas as pd


def _decision_times(dates: pd.Series, timezone: str, decision_time: str) -> pd.Series:
    values = pd.to_datetime(dates.dt.strftime("%Y-%m-%d") + f" {decision_time}")
    return values.dt.tz_localize(timezone)


def _direct_daily_merge(
    base: pd.DataFrame, frame: pd.DataFrame | None, columns: list[str], prefix: str,
) -> pd.DataFrame:
    renamed = {column: f"{prefix}_{column}" for column in columns if column != "trade_date"}
    if frame is None or frame.empty:
        for output in renamed.values():
            base[output] = pd.NA
        return base
    selected = frame[["trade_date", *[column for column in columns if column != "trade_date" and column in frame]]]
    return base.merge(selected.rename(columns=renamed), on="trade_date", how="left", validate="one_to_one")


def _mask_unavailable(frame: pd.DataFrame, prefix: str, value_columns: list[str]) -> pd.DataFrame:
    available_column = f"{prefix}_available_at"
    if available_column not in frame:
        return frame
    unavailable = frame[available_column].notna() & frame[available_column].gt(frame["decision_time"])
    existing = [f"{prefix}_{column}" for column in value_columns if f"{prefix}_{column}" in frame]
    frame.loc[unavailable, existing] = pd.NA
    return frame


def build_exogenous_daily(
    etf_dates: pd.Series,
    underlying_index: pd.DataFrame,
    market_index: pd.DataFrame | None = None,
    market_turnover: pd.DataFrame | None = None,
    northbound: pd.DataFrame | None = None,
    interest_rate: pd.DataFrame | None = None,
    *,
    timezone: str = "Asia/Shanghai",
    decision_time: str = "16:00:00",
    max_rate_age_days: int = 7,
) -> pd.DataFrame:
    dates = pd.to_datetime(etf_dates).drop_duplicates().sort_values().reset_index(drop=True)
    out = pd.DataFrame({"trade_date": dates})
    out["decision_time"] = _decision_times(out["trade_date"], timezone, decision_time)
    index_columns = ["trade_date", "benchmark_symbol", "open", "high", "low", "close", "volume", "amount", "available_at"]
    out = _direct_daily_merge(out, underlying_index, index_columns, "underlying")
    out = _direct_daily_merge(out, market_index, index_columns, "market")
    turnover_for_merge = None if market_turnover is None else market_turnover.rename(
        columns={"market_total_amount": "total_amount"}
    )
    turnover_columns = ["trade_date", "sse_amount", "szse_amount", "total_amount", "available_at"]
    out = _direct_daily_merge(out, turnover_for_merge, turnover_columns, "market_turnover")
    northbound_for_merge = None if northbound is None else northbound.rename(columns={
        "northbound_net_buy_cny": "net_buy_cny",
        "northbound_buy_cny": "buy_cny",
        "northbound_sell_cny": "sell_cny",
    })
    northbound_columns = ["trade_date", "net_buy_cny", "buy_cny", "sell_cny", "available_at"]
    out = _direct_daily_merge(out, northbound_for_merge, northbound_columns, "northbound")
    out = _mask_unavailable(out, "underlying", ["open", "high", "low", "close", "volume", "amount"])
    out = _mask_unavailable(out, "market", ["open", "high", "low", "close", "volume", "amount"])
    out = _mask_unavailable(out, "market_turnover", ["sse_amount", "szse_amount", "total_amount"])
    out = _mask_unavailable(out, "northbound", ["net_buy_cny", "buy_cny", "sell_cny"])

    if interest_rate is None or interest_rate.empty:
        out["rate_name"] = pd.NA
        out["rate_observation_date"] = pd.NaT
        out["interest_rate"] = pd.NA
        out["rate_available_at"] = pd.NaT
    else:
        rates = interest_rate[["rate_name", "observation_date", "rate", "available_at"]].rename(
            columns={"observation_date": "rate_observation_date", "rate": "interest_rate", "available_at": "rate_available_at"}
        ).sort_values("rate_available_at")
        out = pd.merge_asof(
            out.sort_values("decision_time"), rates,
            left_on="decision_time", right_on="rate_available_at", direction="backward",
        )
    out["rate_age_days"] = (out["trade_date"] - out["rate_observation_date"]).dt.days
    stale_rate = out["rate_age_days"].gt(max_rate_age_days)
    out.loc[stale_rate, "interest_rate"] = pd.NA
    return out.sort_values("trade_date").reset_index(drop=True)


def _merge_low_frequency(
    out: pd.DataFrame, frame: pd.DataFrame, observation_column: str,
    value_columns: list[str], prefix: str, max_age_days: int,
) -> pd.DataFrame:
    observation_output = f"{prefix}_observation_date"
    available_output = f"{prefix}_available_at"
    if frame.empty:
        out[observation_output] = pd.NaT
        out[available_output] = pd.NaT
        for column in value_columns:
            out[column] = pd.NA
    else:
        right = frame[[observation_column, *value_columns, "available_at"]].rename(
            columns={observation_column: observation_output, "available_at": available_output}
        ).sort_values(available_output)
        out = pd.merge_asof(
            out.sort_values("decision_time"), right,
            left_on="decision_time", right_on=available_output, direction="backward",
        )
    age_column = f"{prefix}_age_days"
    out[age_column] = (out["trade_date"] - out[observation_output]).dt.days
    stale = out[age_column].gt(max_age_days)
    out.loc[stale, value_columns] = pd.NA
    return out


def build_daily_dataset(
    raw_daily: pd.DataFrame,
    hfq_daily: pd.DataFrame,
    nav: pd.DataFrame,
    shares: pd.DataFrame,
    benchmark: pd.DataFrame,
    market_index: pd.DataFrame | None = None,
    market_turnover: pd.DataFrame | None = None,
    northbound: pd.DataFrame | None = None,
    interest_rate: pd.DataFrame | None = None,
    *,
    timezone: str = "Asia/Shanghai",
    decision_time: str = "16:00:00",
    max_age_days: dict[str, int] | None = None,
) -> pd.DataFrame:
    ages = {"nav": 7, "shares": 45, "interest_rate": 7, **(max_age_days or {})}
    raw_columns = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "change_pct", "available_at"]
    present_raw = [column for column in raw_columns if column in raw_daily]
    out = raw_daily[present_raw].sort_values("trade_date").reset_index(drop=True)
    if "available_at" in out:
        out = out.rename(columns={"available_at": "etf_available_at"})
    out["decision_time"] = _decision_times(out["trade_date"], timezone, decision_time)
    hfq_columns = ["trade_date", "open", "high", "low", "close", "available_at"]
    present_hfq = [column for column in hfq_columns if column in hfq_daily]
    out = out.merge(
        hfq_daily[present_hfq].rename(columns={column: f"hfq_{column}" for column in present_hfq if column != "trade_date"}),
        on="trade_date", how="left", validate="one_to_one",
    )
    exogenous = build_exogenous_daily(
        out["trade_date"], benchmark, market_index, market_turnover, northbound, interest_rate,
        timezone=timezone, decision_time=decision_time, max_rate_age_days=ages["interest_rate"],
    ).drop(columns="decision_time")
    out = out.merge(exogenous, on="trade_date", how="left", validate="one_to_one")
    out = _merge_low_frequency(out, nav, "nav_date", ["nav", "accumulated_nav"], "nav", ages["nav"])
    out = _merge_low_frequency(out, shares, "statistics_date", ["shares_outstanding"], "shares", ages["shares"])
    # Premium/discount must use the real unadjusted close and only a NAV known at decision time.
    out["premium_rate_raw"] = out["close"] / out["nav"] - 1
    out["premium_available_at"] = out["nav_available_at"]
    return out.sort_values("trade_date").reset_index(drop=True)


def build_buy_hold_benchmark(hfq_daily: pd.DataFrame) -> pd.DataFrame:
    prices = hfq_daily[["trade_date", "close"]].dropna().drop_duplicates("trade_date", keep="last").sort_values("trade_date")
    if prices.empty:
        return pd.DataFrame(columns=["trade_date", "benchmark_daily_return", "benchmark_nav", "benchmark_drawdown"])
    daily_return = prices["close"].pct_change().fillna(0.0)
    nav = prices["close"] / prices["close"].iloc[0]
    drawdown = nav / nav.cummax() - 1
    return pd.DataFrame({
        "trade_date": prices["trade_date"].to_numpy(),
        "benchmark_daily_return": daily_return.to_numpy(),
        "benchmark_nav": nav.to_numpy(),
        "benchmark_drawdown": drawdown.to_numpy(),
    })


def buy_hold_statistics(benchmark: pd.DataFrame, periods_per_year: int = 252) -> dict[str, float | None]:
    if benchmark.empty:
        return {"cumulative_return": None, "annualized_return": None, "annualized_volatility": None, "max_drawdown": None}
    returns = benchmark["benchmark_daily_return"]
    years = max((len(benchmark) - 1) / periods_per_year, 1 / periods_per_year)
    terminal = float(benchmark["benchmark_nav"].iloc[-1])
    annualized = terminal ** (1 / years) - 1 if terminal > 0 else None
    return {
        "cumulative_return": terminal - 1,
        "annualized_return": annualized,
        "annualized_volatility": float(returns.std(ddof=1) * math.sqrt(periods_per_year)) if len(returns) > 1 else 0.0,
        "max_drawdown": float(benchmark["benchmark_drawdown"].min()),
    }
