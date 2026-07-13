from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

LOGGER = logging.getLogger(__name__)


class EmptyResponseError(RuntimeError):
    pass


class SchemaError(RuntimeError):
    pass


@dataclass(frozen=True)
class FetchResult:
    frame: pd.DataFrame
    interface: str
    parameters: dict[str, Any]


class AkshareClient:
    """The only boundary at which the project calls AKShare."""

    def __init__(
        self,
        *,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2,
        request_interval_seconds: float = 1,
        request_jitter_seconds: float = 0.5,
        module: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if module is None:
            try:
                import akshare as module  # type: ignore[no-redef]
            except ImportError as exc:
                raise RuntimeError(
                    "AKShare is not installed; run: python -m pip install -r requirements.txt"
                ) from exc
        self.ak = module
        self.max_retries = int(max_retries)
        self.backoff = float(retry_backoff_seconds)
        self.interval = float(request_interval_seconds)
        self.jitter = float(request_jitter_seconds)
        self.sleep = sleep_fn
        self._last_request_at: float | None = None

    @property
    def version(self) -> str:
        return str(getattr(self.ak, "__version__", "unknown"))

    def _throttle(self) -> None:
        if self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            delay = max(0.0, self.interval - elapsed) + random.uniform(0, self.jitter)
            if delay:
                self.sleep(delay)

    def fetch(
        self,
        interface: str,
        parameters: dict[str, Any],
        required_columns: set[str],
    ) -> FetchResult:
        function = getattr(self.ak, interface)
        for attempt in range(1, self.max_retries + 1):
            try:
                self._throttle()
                LOGGER.info("fetch start interface=%s parameters=%s", interface, parameters)
                frame = function(**parameters)
                self._last_request_at = time.monotonic()
                if not isinstance(frame, pd.DataFrame) or frame.empty:
                    raise EmptyResponseError(f"{interface} returned no rows")
                missing = required_columns.difference(frame.columns)
                if missing:
                    raise SchemaError(f"{interface} missing columns: {sorted(missing)}")
                LOGGER.info("fetch success interface=%s rows=%d", interface, len(frame))
                return FetchResult(frame.copy(), interface, dict(parameters))
            except Exception:
                LOGGER.exception("fetch failed interface=%s attempt=%d", interface, attempt)
                if attempt == self.max_retries:
                    raise
                self.sleep(self.backoff * (2 ** (attempt - 1)) + random.uniform(0, self.jitter))
        raise AssertionError("unreachable")

    def etf_daily(self, symbol: str, start: str, end: str, adjust: str) -> FetchResult:
        return self.fetch(
            "fund_etf_hist_em",
            {"symbol": symbol, "period": "daily", "start_date": start, "end_date": end, "adjust": adjust},
            {"日期", "开盘", "收盘", "最高", "最低", "成交量", "成交额"},
        )

    def nav(self, symbol: str, start: str, end: str) -> FetchResult:
        return self.fetch(
            "fund_etf_fund_info_em",
            {"fund": symbol, "start_date": start, "end_date": end},
            {"净值日期", "单位净值", "累计净值", "日增长率"},
        )

    def benchmark(self, symbol: str, start: str, end: str) -> FetchResult:
        return self.fetch(
            "stock_zh_index_hist_csindex",
            {"symbol": symbol, "start_date": start, "end_date": end},
            {"日期", "开盘", "最高", "最低", "收盘"},
        )

    def sse_market_summary(self, date: str) -> FetchResult:
        return self.fetch("stock_sse_deal_daily", {"date": date}, {"单日情况", "股票"})

    def szse_market_summary(self, date: str) -> FetchResult:
        return self.fetch("stock_szse_summary", {"date": date}, {"证券类别", "成交金额"})

    def northbound(self) -> FetchResult:
        return self.fetch(
            "stock_hsgt_hist_em", {"symbol": "北向资金"}, {"日期", "当日成交净买额"}
        )

    def interest_rate(self, market: str, symbol: str, indicator: str) -> FetchResult:
        return self.fetch(
            "rate_interbank",
            {"market": market, "symbol": symbol, "indicator": indicator},
            {"报告日", "利率"},
        )

    def sse_shares(self, date: str) -> FetchResult:
        return self.fetch("fund_etf_scale_sse", {"date": date}, {"基金代码", "统计日期", "基金份额"})

    def szse_shares(self) -> FetchResult:
        return self.fetch("fund_etf_scale_szse", {}, {"基金代码", "基金份额"})

    def dividends(self, symbol: str) -> FetchResult:
        return self.fetch(
            "fund_open_fund_info_em",
            {"symbol": symbol, "indicator": "分红送配详情"},
            {"权益登记日", "除息日", "每份分红", "分红发放日"},
        )

    def splits(self, year: int) -> FetchResult:
        return self.fetch(
            "fund_cf_em",
            {"year": str(year), "page": -1},
            {"基金代码", "拆分折算日", "拆分类型", "拆分折算"},
        )
