from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "symbol",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "hfq_close",
}


def _require_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    for column in columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.isna().any():
            raise ValueError(f"{column} must contain finite numeric values without missing rows")
        if not np.isfinite(converted.to_numpy(dtype="float64")).all():
            raise ValueError(f"{column} must contain finite numeric values")
        frame[column] = converted


def _validate_ohlc(frame: pd.DataFrame, prefix: str, label: str) -> None:
    open_ = frame[f"{prefix}open"]
    high = frame[f"{prefix}high"]
    low = frame[f"{prefix}low"]
    close = frame[f"{prefix}close"]
    price_columns = [f"{prefix}open", f"{prefix}high", f"{prefix}low", f"{prefix}close"]
    if frame[price_columns].le(0).any().any():
        raise ValueError(f"{label} open/high/low/close must all be positive")
    invalid = high.lt(pd.concat([open_, close], axis=1).max(axis=1)) | low.gt(
        pd.concat([open_, close], axis=1).min(axis=1)
    )
    if invalid.any():
        raise ValueError(f"{label} OHLC relationship is invalid on {int(invalid.sum())} rows")


def _prepare_input(data: pd.DataFrame, expected_symbol: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty pandas DataFrame")
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(f"data is missing required columns: {missing}")
    if len(expected_symbol) != 6 or not expected_symbol.isdigit():
        raise ValueError("expected_symbol must contain exactly six digits")

    frame = data.copy(deep=True)
    parsed_dates = pd.to_datetime(frame["trade_date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("trade_date must contain parseable values without missing rows")
    if parsed_dates.duplicated().any():
        raise ValueError("trade_date must be unique; duplicate dates are not accepted")
    frame["trade_date"] = parsed_dates
    frame = frame.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    if not frame["trade_date"].is_monotonic_increasing:
        raise ValueError("trade_date must be strictly ascending")

    if frame["symbol"].isna().any():
        raise ValueError("symbol must not contain missing values")
    symbols = set(frame["symbol"].astype("string").str.zfill(6).unique())
    if symbols != {expected_symbol}:
        raise ValueError(f"symbol set {sorted(symbols)} does not match expected [{expected_symbol}]")
    frame["symbol"] = frame["symbol"].astype("string").str.zfill(6)

    numeric_columns = sorted(REQUIRED_COLUMNS.difference({"symbol", "trade_date"}))
    if "turnover_rate" in frame:
        numeric_columns.append("turnover_rate")
    _validate_numeric(frame, numeric_columns)
    _validate_ohlc(frame, "", "raw")
    _validate_ohlc(frame, "hfq_", "post-adjusted")
    if frame["volume"].lt(0).any():
        raise ValueError("volume must be nonnegative")
    if frame["amount"].lt(0).any():
        raise ValueError("amount must be nonnegative")
    if "turnover_rate" in frame and frame["turnover_rate"].lt(0).any():
        raise ValueError("turnover_rate must be nonnegative when present")
    return frame


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.where(denominator.ne(0)))


def _wilder_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Return Wilder RSI; flat post-warmup windows map to the neutral value 50."""

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = delta.clip(upper=0).abs()
    average_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    average_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    relative_strength = average_gain.div(average_loss.where(average_loss.ne(0)))
    rsi = 100 - 100 / (1 + relative_strength)
    warmed = average_gain.notna() & average_loss.notna()
    rsi = rsi.mask(warmed & average_loss.eq(0) & average_gain.gt(0), 100.0)
    rsi = rsi.mask(warmed & average_gain.eq(0) & average_loss.gt(0), 0.0)
    rsi = rsi.mask(warmed & average_gain.eq(0) & average_loss.eq(0), 50.0)
    return rsi


def _available_at(trade_date: pd.Series, timezone: str, available_hour: int) -> pd.Series:
    if isinstance(available_hour, bool) or not isinstance(available_hour, int) or not 0 <= available_hour <= 23:
        raise ValueError("available_hour must be an integer between 0 and 23")
    if trade_date.dt.tz is None:
        localized = trade_date.dt.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    else:
        localized = trade_date.dt.tz_convert(timezone)
    return localized.dt.normalize() + pd.Timedelta(hours=available_hour)


def build_price_volume_features(
    data: pd.DataFrame,
    *,
    annualization_factor: int = 252,
    available_hour: int = 16,
    timezone: str = "Asia/Shanghai",
    expected_symbol: str = "588170",
) -> pd.DataFrame:
    """Build causal price-volume features without changing the input frame.

    Returns and price indicators use post-adjusted OHLC (``hfq_*``), while
    volume, amount, and turnover features use the original business fields.
    MACD uses ``ewm(..., adjust=False)`` with span-length warmups. RSI uses
    Wilder smoothing. Bollinger standard deviation uses ``ddof=0``. ATR is a
    14-day simple rolling mean of true range. Realized volatility uses sample
    standard deviation (``ddof=1``) annualized by ``annualization_factor``.
    Turnover means are omitted when ``turnover_rate`` is not supplied.
    Every row is retained and features for day T become available at T 16:00
    in ``timezone`` by default, for use no earlier than the T+1 decision.
    """

    _require_positive_integer(annualization_factor, "annualization_factor")
    frame = _prepare_input(data, expected_symbol)
    close = frame["hfq_close"]
    high = frame["hfq_high"]
    low = frame["hfq_low"]

    output = frame[["trade_date", "symbol"]].copy()
    output["available_at"] = _available_at(frame["trade_date"], timezone, available_hour)

    for period in (1, 5, 10, 20):
        output[f"simple_return_{period}d"] = close.pct_change(periods=period, fill_method=None)
    output["log_return_1d"] = np.log(close).diff()

    ema_fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    output["macd_dif_12_26"] = ema_fast - ema_slow
    output["macd_dea_9"] = output["macd_dif_12_26"].ewm(span=9, adjust=False, min_periods=9).mean()
    output["macd_hist_12_26_9"] = output["macd_dif_12_26"] - output["macd_dea_9"]
    output["macd_hist_normalized"] = _safe_ratio(output["macd_hist_12_26_9"], close)

    output["rsi_14"] = _wilder_rsi(close, 14)

    bollinger_mid = close.rolling(20, min_periods=20).mean()
    bollinger_std = close.rolling(20, min_periods=20).std(ddof=0)
    output["bollinger_mid_20"] = bollinger_mid
    output["bollinger_upper_20_2"] = bollinger_mid + 2 * bollinger_std
    output["bollinger_lower_20_2"] = bollinger_mid - 2 * bollinger_std
    output["bollinger_bandwidth_20_2"] = _safe_ratio(
        output["bollinger_upper_20_2"] - output["bollinger_lower_20_2"], bollinger_mid
    )
    output["bollinger_position_20_2"] = _safe_ratio(
        close - output["bollinger_lower_20_2"],
        output["bollinger_upper_20_2"] - output["bollinger_lower_20_2"],
    )

    previous_close = close.shift(1)
    true_range_components = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    )
    output["true_range"] = true_range_components.max(axis=1, skipna=True)
    output["atr_14"] = output["true_range"].rolling(14, min_periods=14).mean()
    output["natr_14"] = _safe_ratio(output["atr_14"], close)

    annualization = np.sqrt(annualization_factor)
    output["realized_volatility_20d"] = (
        output["log_return_1d"].rolling(20, min_periods=20).std(ddof=1) * annualization
    )
    output["realized_volatility_60d"] = (
        output["log_return_1d"].rolling(60, min_periods=60).std(ddof=1) * annualization
    )

    volume_mean_5 = frame["volume"].rolling(5, min_periods=5).mean()
    volume_mean_20 = frame["volume"].rolling(20, min_periods=20).mean()
    output["volume_ratio_5d"] = _safe_ratio(frame["volume"], volume_mean_5)
    output["volume_ratio_20d"] = _safe_ratio(frame["volume"], volume_mean_20)
    output["amount_change_1d"] = frame["amount"].pct_change(fill_method=None)
    if "turnover_rate" in frame:
        output["turnover_mean_5d"] = frame["turnover_rate"].rolling(5, min_periods=5).mean()
        output["turnover_mean_20d"] = frame["turnover_rate"].rolling(20, min_periods=20).mean()

    volume_change_1d = frame["volume"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    output["return_volume_corr_20d"] = output["simple_return_1d"].rolling(
        20, min_periods=20
    ).corr(volume_change_1d)

    feature_columns = output.columns.difference(["trade_date", "symbol", "available_at"])
    output.loc[:, feature_columns] = output.loc[:, feature_columns].replace([np.inf, -np.inf], np.nan)
    return output
