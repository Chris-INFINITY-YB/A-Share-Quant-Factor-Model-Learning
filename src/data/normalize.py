from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"---": None, "--": None, "": None}), errors="coerce")


def _date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.normalize()


def _available_at(dates: pd.Series, clock: str, timezone: str, day_offset: int = 0) -> pd.Series:
    shifted = dates + pd.Timedelta(days=day_offset)
    values = pd.to_datetime(shifted.dt.strftime("%Y-%m-%d") + f" {clock}", errors="coerce")
    return values.dt.tz_localize(timezone)


def _finish(frame: pd.DataFrame, keys: list[str], date_column: str) -> pd.DataFrame:
    frame = frame.dropna(subset=[date_column]).drop_duplicates(keys, keep="last")
    return frame.sort_values(keys).reset_index(drop=True)


def normalize_etf_daily(
    raw: pd.DataFrame, symbol: str, adjustment: str, fetched_at: datetime,
    timezone: str = "Asia/Shanghai", available_time: str = "15:30:00",
) -> pd.DataFrame:
    turnover = raw["换手率"] if "换手率" in raw else pd.Series(None, index=raw.index)
    change_pct = raw["涨跌幅"] if "涨跌幅" in raw else pd.Series(None, index=raw.index)
    dates = _date(raw["日期"])
    out = pd.DataFrame({
        "symbol": str(symbol).zfill(6), "trade_date": dates,
        "open": _numeric(raw["开盘"]), "high": _numeric(raw["最高"]),
        "low": _numeric(raw["最低"]), "close": _numeric(raw["收盘"]),
        "volume": _numeric(raw["成交量"]), "amount": _numeric(raw["成交额"]),
        "turnover_rate": _numeric(turnover) / 100,
        "change_pct": _numeric(change_pct) / 100,
        "adjustment": adjustment, "available_at": _available_at(dates, available_time, timezone),
        "source": "akshare", "fetched_at": fetched_at,
    })
    return _finish(out, ["symbol", "trade_date", "adjustment"], "trade_date")


def normalize_nav(raw: pd.DataFrame, symbol: str, fetched_at: datetime, timezone: str) -> pd.DataFrame:
    dates = _date(raw["净值日期"])
    out = pd.DataFrame({
        "symbol": str(symbol).zfill(6), "nav_date": dates,
        "nav": _numeric(raw["单位净值"]), "accumulated_nav": _numeric(raw["累计净值"]),
        "nav_return": _numeric(raw["日增长率"]) / 100,
        "subscription_status": raw.get("申购状态"), "redemption_status": raw.get("赎回状态"),
        # Fund managers may publish T NAV no later than T+1; use 09:00 conservatively.
        "available_at": _available_at(dates, "09:00:00", timezone, day_offset=1),
        "source": "akshare", "fetched_at": fetched_at,
    })
    return _finish(out, ["symbol", "nav_date"], "nav_date")


def normalize_benchmark(
    raw: pd.DataFrame, symbol: str, fetched_at: datetime,
    timezone: str = "Asia/Shanghai",
) -> pd.DataFrame:
    optional = lambda name: _numeric(raw[name]) if name in raw else pd.Series(None, index=raw.index)
    dates = _date(raw["日期"])
    out = pd.DataFrame({
        "benchmark_symbol": str(symbol).zfill(6), "trade_date": dates,
        "open": _numeric(raw["开盘"]), "high": _numeric(raw["最高"]),
        "low": _numeric(raw["最低"]), "close": _numeric(raw["收盘"]),
        # CSIndex documents 万手 and 亿元; curated stores shares and CNY.
        "volume": optional("成交量") * 1_000_000,
        "amount": optional("成交金额") * 100_000_000,
        "constituent_count": optional("样本数量"), "pe_ttm": optional("滚动市盈率"),
        "available_at": _available_at(dates, "15:30:00", timezone),
        "source": "akshare", "fetched_at": fetched_at,
    })
    return _finish(out, ["benchmark_symbol", "trade_date"], "trade_date")


def normalize_market_turnover(
    sse: pd.DataFrame, szse: pd.DataFrame, trade_date: str | pd.Timestamp,
    fetched_at: datetime, timezone: str,
) -> pd.DataFrame:
    date = pd.Series([pd.Timestamp(trade_date).normalize()])
    sse_rows = sse.loc[sse["单日情况"].astype(str).str.strip().eq("成交金额"), "股票"]
    szse_rows = szse.loc[szse["证券类别"].astype(str).str.strip().eq("股票"), "成交金额"]
    if sse_rows.empty or szse_rows.empty:
        raise ValueError("market summary response has no stock turnover row")
    # SSE reports 亿元; SZSE reports CNY.
    sse_amount = float(_numeric(sse_rows).iloc[-1]) * 100_000_000
    szse_amount = float(_numeric(szse_rows).iloc[-1])
    return pd.DataFrame({
        "trade_date": date,
        "sse_amount": [sse_amount], "szse_amount": [szse_amount],
        "market_total_amount": [sse_amount + szse_amount],
        "available_at": _available_at(date, "16:00:00", timezone),
        "source": "akshare", "fetched_at": fetched_at,
    })


def normalize_northbound(raw: pd.DataFrame, fetched_at: datetime, timezone: str) -> pd.DataFrame:
    dates = _date(raw["日期"])
    optional = lambda name: _numeric(raw[name]) if name in raw else pd.Series(None, index=raw.index)
    out = pd.DataFrame({
        "trade_date": dates,
        "northbound_net_buy_cny": _numeric(raw["当日成交净买额"]) * 100_000_000,
        "northbound_buy_cny": optional("买入成交额") * 100_000_000,
        "northbound_sell_cny": optional("卖出成交额") * 100_000_000,
        "available_at": _available_at(dates, "16:00:00", timezone),
        "source": "akshare", "fetched_at": fetched_at,
    })
    return _finish(out, ["trade_date"], "trade_date")


def normalize_interest_rate(
    raw: pd.DataFrame, rate_name: str, fetched_at: datetime, timezone: str,
    publication_time: str,
) -> pd.DataFrame:
    dates = _date(raw["报告日"])
    change = raw["涨跌"] if "涨跌" in raw else pd.Series(None, index=raw.index)
    out = pd.DataFrame({
        "rate_name": rate_name, "observation_date": dates,
        "rate": _numeric(raw["利率"]) / 100,
        "change_bp": _numeric(change),
        "available_at": _available_at(dates, publication_time, timezone),
        "source": "akshare", "fetched_at": fetched_at,
    })
    return _finish(out, ["rate_name", "observation_date"], "observation_date")


def normalize_shares(raw: pd.DataFrame, symbol: str, fetched_at: datetime, timezone: str, multiplier: float) -> pd.DataFrame:
    codes = raw["基金代码"].astype(str).str.extract(r"(\d{6})", expand=False).str.zfill(6)
    selected = raw.loc[codes.eq(str(symbol).zfill(6))].copy()
    if selected.empty:
        raise ValueError(f"symbol {symbol} absent from share response")
    dates = _date(selected["统计日期"]) if "统计日期" in selected else pd.Series(pd.Timestamp(fetched_at.date()), index=selected.index)
    out = pd.DataFrame({
        "symbol": str(symbol).zfill(6), "statistics_date": dates,
        "shares_outstanding": _numeric(selected["基金份额"]) * multiplier,
        "unit": "share", "available_at": _available_at(dates, "09:00:00", timezone, day_offset=1),
        "source": "akshare", "fetched_at": fetched_at,
    })
    return _finish(out, ["symbol", "statistics_date"], "statistics_date")


def normalize_actions(dividends: pd.DataFrame | None, splits: pd.DataFrame | None, symbol: str, fetched_at: datetime) -> pd.DataFrame:
    columns = ["symbol", "event_type", "announcement_date", "record_date", "ex_date", "payment_date", "cash_per_unit", "split_ratio", "source", "fetched_at"]
    pieces: list[pd.DataFrame] = []
    if dividends is not None and not dividends.empty:
        cash = dividends["每份分红"].astype(str).str.extract(r"([0-9]+(?:\.[0-9]+)?)", expand=False)
        pieces.append(pd.DataFrame({
            "symbol": str(symbol).zfill(6), "event_type": "dividend", "announcement_date": pd.NaT,
            "record_date": _date(dividends["权益登记日"]), "ex_date": _date(dividends["除息日"]),
            "payment_date": _date(dividends["分红发放日"]), "cash_per_unit": _numeric(cash),
            "split_ratio": None, "source": "akshare", "fetched_at": fetched_at,
        }))
    if splits is not None and not splits.empty:
        codes = splits["基金代码"].astype(str).str.extract(r"(\d{6})", expand=False).str.zfill(6)
        selected = splits.loc[codes.eq(str(symbol).zfill(6))]
        if not selected.empty:
            event_type = selected["拆分类型"].astype(str).str.contains("折算").map({True: "conversion", False: "split"})
            pieces.append(pd.DataFrame({
                "symbol": str(symbol).zfill(6), "event_type": event_type,
                "announcement_date": pd.NaT, "record_date": pd.NaT, "ex_date": _date(selected["拆分折算日"]),
                "payment_date": pd.NaT, "cash_per_unit": None, "split_ratio": _numeric(selected["拆分折算"]),
                "source": "akshare", "fetched_at": fetched_at,
            }))
    if not pieces:
        return pd.DataFrame(columns=columns)
    out = pd.concat([piece.dropna(axis=1, how="all") for piece in pieces], ignore_index=True).reindex(columns=columns)
    return _finish(out, ["symbol", "event_type", "ex_date"], "ex_date")
