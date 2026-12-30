# data_loader.py
import os
import time
import logging
import pandas as pd
import pytz
from datetime import datetime, timedelta
from typing import Optional
import yfinance as yf
from broker import get_trading_api

# ============================================================
# LOGGING CONFIGURATION
# ============================================================
logger = logging.getLogger(__name__)

# ============================================================
# DAILY DATA (Yahoo Finance)
# ============================================================
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)


def _cache_path(symbol: str, period: Optional[str], years: Optional[int], interval: str) -> str:
    sym = str(symbol).upper().strip()
    p = period if period else f"{years}y"
    safe = f"{sym}_{p}_{interval}".replace("/", "_").replace(" ", "")
    return os.path.join(_CACHE_DIR, f"{safe}.parquet")


def _read_cache(path: str, max_age_sec: int) -> Optional[pd.DataFrame]:
    try:
        if not os.path.exists(path):
            return None
        age = time.time() - os.path.getmtime(path)
        if age > max_age_sec:
            logger.debug(f"Cache expired (age: {age:.0f}s > {max_age_sec}s): {path}")
            return None
        df = pd.read_parquet(path)
        logger.debug(f"Cache hit: {path}")
        return df if (df is not None and not df.empty) else None
    except Exception as e:
        logger.warning(f"Cache read failed: {path} - {e}")
        return None


def _write_cache(path: str, df: pd.DataFrame) -> None:
    try:
        if df is None or df.empty:
            return
        df.to_parquet(path)
        logger.debug(f"Cache written: {path}")
    except Exception as e:
        logger.warning(f"Cache write failed: {path} - {e}")


def fetch_historical_data(
    symbol: str,
    years: Optional[int] = None,
    period: Optional[str] = None,
    interval: str = "1d",
    use_cache: bool = True,
) -> Optional[pd.DataFrame]:
    """
    Yahoo daily/intraday fetch with disk cache (parquet) and retry with exponential backoff.
    """
    symbol = str(symbol).upper().strip()

    if not period and not years:
        raise ValueError("Either 'years' or 'period' must be provided.")

    # Cache TTL
    ttl_sec = 6 * 60 * 60 if interval == "1d" else 5 * 60
    cpath = _cache_path(symbol, period, years, interval)

    # Outcome resolution needs a fresh completed-session close. Other callers
    # retain the existing cached behavior by default.
    if use_cache:
        cached = _read_cache(cpath, ttl_sec)
        if cached is not None:
            if isinstance(cached.columns, pd.MultiIndex):
                cached.columns = cached.columns.get_level_values(0)
            return cached

    # Fetch with retries/backoff
    last_err = None
    for attempt in range(5):
        try:
            period_str = period or f"{years}y"
            df = yf.download(
                symbol,
                period=period_str,
                interval=interval,
                progress=False,
                auto_adjust=True,
                threads=False,
            )

            if df is None or df.empty:
                logger.warning(f"Empty data for {symbol} (period={period_str}, interval={interval})")
                return None

            # Fix MultiIndex if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            _write_cache(cpath, df)
            logger.info(f"Fetched historical data for {symbol}: {len(df)} rows")
            return df

        except Exception as e:
            last_err = e
            sleep_s = 2 ** (attempt + 1)
            logger.warning(
                f"Historical data fetch failed for {symbol} (attempt {attempt+1}/5): {e} - retrying in {sleep_s}s"
            )
            time.sleep(sleep_s)

    logger.error(f"Historical data fetch failed for {symbol} after 5 retries: {last_err}")
    return None


def previous_completed_close(
    daily_data: pd.DataFrame,
    as_of=None,
) -> Optional[float]:
    """Return the close from the last completed New York trading session.

    Yahoo includes an in-progress row for the current session in daily data.
    Excluding today's New York date also makes cached intraday snapshots safe.
    """
    if daily_data is None or daily_data.empty or "Close" not in daily_data:
        return None

    close = daily_data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = pd.to_numeric(close, errors="coerce").dropna()
    if close.empty:
        return None

    ny_tz = pytz.timezone("America/New_York")
    if as_of is None:
        as_of_date = datetime.now(ny_tz).date()
    elif isinstance(as_of, datetime):
        if as_of.tzinfo is None:
            as_of = ny_tz.localize(as_of)
        as_of_date = as_of.astimezone(ny_tz).date()
    else:
        as_of_date = as_of

    index = pd.to_datetime(close.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(ny_tz)
    session_dates = pd.Index(index.date)
    completed = close[session_dates < as_of_date]
    if completed.empty:
        return None
    return float(completed.iloc[-1])


def fetch_previous_close(symbol: str) -> Optional[float]:
    """Fetch enough daily history to locate the prior completed close."""
    daily_data = fetch_historical_data(symbol, period="5d", interval="1d")
    return previous_completed_close(daily_data)


# ============================================================
# LATEST PRICE
# ============================================================
def fetch_latest_price(symbol: str, prefer_yfinance=False) -> Optional[float]:
    """
    Fetch the latest real-time price for a symbol.
    
    Args:
        symbol: Stock symbol
        prefer_yfinance: If True, skip Alpaca and use yfinance (better for pre-market)
    
    Returns:
        Latest price or None
    """
    sym = str(symbol).upper().strip()
    logger.debug(f"Fetching latest price for {sym} (prefer_yfinance={prefer_yfinance})")
    
    # Try Alpaca first unless explicitly preferring yfinance
    if not prefer_yfinance:
        try:
            logger.debug(f"Attempting Alpaca API for {sym}")
            api = get_trading_api()
            bar = api.get_latest_bar(sym)
            
            if bar:
                bar_time = getattr(bar, 't', None)
                if bar_time:
                    now_utc = datetime.now(pytz.UTC)
                    age_hours = (now_utc - bar_time).total_seconds() / 3600
                    
                    logger.debug(f"Alpaca bar for {sym}: timestamp={bar_time}, age={age_hours:.1f}h")
                    
                    if age_hours > 12:
                        logger.warning(f"Alpaca bar for {sym} is stale ({age_hours:.1f}h old) - falling back to yfinance")
                    else:
                        # Fresh data from Alpaca
                        price = getattr(bar, "c", None) or getattr(bar, "close", None)
                        if price is not None:
                            price = float(price)
                            logger.info(f"Alpaca price for {sym}: ${price:.2f}")
                            return price
                else:
                    # No timestamp - try anyway
                    price = getattr(bar, "c", None) or getattr(bar, "close", None)
                    if price is not None:
                        price = float(price)
                        logger.info(f"Alpaca price for {sym}: ${price:.2f} (no timestamp)")
                        return price
                
                logger.warning(f"Alpaca bar for {sym} has no valid price field")
            else:
                logger.warning(f"Alpaca returned empty bar for {sym}")
                
        except Exception as e:
            logger.error(f"Alpaca API failed for {sym}: {e}", exc_info=True)
    else:
        logger.debug(f"Skipping Alpaca (prefer_yfinance=True)")

    # Fallback to yfinance
    try:
        logger.debug(f"Attempting yfinance for {sym}")
        data = yf.download(sym, period="1d", interval="1m", progress=False, auto_adjust=True)
        
        if data is None or data.empty:
            logger.warning(f"yfinance returned empty data for {sym}")
            return None
        
        logger.debug(f"yfinance returned {len(data)} bars for {sym}")
        
        last_close = data["Close"].iloc[-1]
        if isinstance(last_close, pd.Series):
            last_close = last_close.iloc[0]
        
        price = float(last_close)
        last_time = data.index[-1]
        
        logger.info(f"yfinance price for {sym}: ${price:.2f} at {last_time}")
        return price
    
    except Exception as e:
        logger.error(f"yfinance failed for {sym}: {e}", exc_info=True)
        return None


def fetch_fresh_pyramid_price(symbol, max_age_seconds=90, now=None):
    """Return a timestamped decision reference, never a submitted order.

    Unlike fetch_latest_price, reject old or untimestamped prices. Use a recent
    Alpaca minute bar first, then an uncached Yahoo minute bar including pre/post.
    """
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None or max_age_seconds <= 0:
        raise ValueError(
            "Fresh price requires timezone-aware now and positive age limit"
        )

    def validated(price, timestamp, source):
        try:
            price = float(price)
            timestamp = pd.Timestamp(timestamp)
            if timestamp.tzinfo is None or pd.isna(timestamp):
                return None
            age = (now - timestamp).total_seconds()
            if not (0 < price < float("inf") and -5 <= age <= max_age_seconds):
                return None
            return {
                "price": price,
                "timestamp": timestamp.isoformat(),
                "age_seconds": age,
                "source": source,
            }
        except (TypeError, ValueError, OverflowError):
            return None

    try:
        bar = get_trading_api().get_latest_bar(str(symbol).upper(), feed="iex")
        reference = validated(
            getattr(bar, "c", None), getattr(bar, "t", None), "alpaca_iex_1m"
        )
        if reference is not None:
            return reference
    except Exception as exc:
        logger.warning("Fresh pyramid Alpaca price unavailable for %s: %s", symbol, exc)
    bars = fetch_intraday_price_fallback(symbol)
    if bars is not None and not bars.empty:
        return validated(bars["Close"].iloc[-1], bars.index[-1], "yfinance_1m_prepost")
    return None


def fetch_intraday_price_fallback(symbol: str) -> Optional[pd.DataFrame]:
    """Fetch uncached 1-minute Yahoo bars including pre/post-market data.

    This is a price-history fallback for momentum diagnostics only. It does
    not provide an order price and callers must validate timestamps.
    """
    sym = str(symbol).upper().strip()
    try:
        df = yf.download(
            sym,
            period="1d",
            interval="1m",
            prepost=True,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if "Close" not in df.columns:
            return None

        df = df.copy()
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        df = df[~df.index.isna()].sort_index()
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna(subset=["Close"])
        return df if not df.empty else None
    except Exception as exc:
        logger.warning(f"Yahoo intraday price fallback failed for {sym}: {exc}")
        return None


# ============================================================
# INTRADAY — Alpaca (IEX feed)
# ============================================================
def _alpaca_timeframe_from_str(interval: str) -> str:
    s = str(interval).lower().strip()
    if s in ("15m", "15min", "15mins"):
        return "15Min"
    if s in ("5m", "5min", "5mins"):
        return "5Min"
    if s in ("1m", "1min", "1mins"):
        return "1Min"
    return "15Min"


def _estimate_limit(lookback_minutes: int, timeframe: str) -> int:
    if timeframe == "15Min":
        return int((lookback_minutes / 15) + 200)
    if timeframe == "5Min":
        return int((lookback_minutes / 5) + 400)
    return int(lookback_minutes + 800)


def fetch_intraday_history_alpaca(
    symbol: str,
    lookback_minutes: int = 900,
    interval: str = "15min",
) -> Optional[pd.DataFrame]:
    """
    Fetch intraday bars from Alpaca IEX feed at the requested interval.
    Sizes requests by bars needed, with extra calendar-day cushion for
    weekends and market holidays.
    """
    try:
        import math

        timeframe = _alpaca_timeframe_from_str(interval)
        now_utc = datetime.now(pytz.UTC)
        interval_key = str(interval).lower().replace("mins", "min").replace(" ", "")

        if timeframe == "15Min" or interval_key in ("15m", "15min", "15t"):
            bars_needed = math.ceil(lookback_minutes / 15) + 10
            bars_per_trading_day = 26
        elif timeframe == "5Min" or interval_key in ("5m", "5min", "5t"):
            bars_needed = math.ceil(lookback_minutes / 5) + 20
            bars_per_trading_day = 78
        else:
            bars_needed = int(lookback_minutes) + 50
            bars_per_trading_day = 390

        trading_days_needed = max(1, math.ceil(bars_needed / bars_per_trading_day))
        buffer_days = max(7, math.ceil(trading_days_needed * 1.7) + 3)
        start_utc = now_utc - timedelta(days=buffer_days)
        limit = max(bars_needed * 2, _estimate_limit(lookback_minutes, timeframe))

        logger.debug(
            f"Fetching Alpaca intraday for {symbol}: "
            f"timeframe={timeframe}, lookback={lookback_minutes}min, "
            f"bars_needed={bars_needed}, buffer_days={buffer_days}, limit={limit}"
        )

        api = get_trading_api()

        bars = api.get_bars(
            symbol,
            timeframe=timeframe,
            start=start_utc.isoformat(),
            end=now_utc.isoformat(),
            feed="iex",
            adjustment="raw",
            limit=limit,
        )

        if not bars:
            logger.warning(f"Alpaca returned no intraday bars for {symbol}")
            return None

        df = pd.DataFrame([{
            "timestamp": b.t,
            "Open": float(b.o),
            "High": float(b.h),
            "Low": float(b.l),
            "Close": float(b.c),
            "Volume": float(b.v),
        } for b in bars])

        if df.empty:
            return None

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index().tail(bars_needed)
        df.attrs["data_source"] = "alpaca_iex"

        logger.info(f"Alpaca intraday data for {symbol}: {len(df)} bars (target {bars_needed})")
        return df

    except Exception as e:
        logger.error(f"Alpaca intraday fetch failed for {symbol}: {e}", exc_info=True)
        return None


# ============================================================
# WRAPPER
# ============================================================
def fetch_intraday_history(
    symbol: str,
    lookback_minutes: int = 900,
    interval: str = "15min",
    include_extended_hours: bool = False,
    minimum_bars: Optional[int] = None,
    prefer_yahoo: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Fetch intraday OHLCV bars and normalize providers to a requested bar count.
    Extended-hours mode uses Yahoo consistently with pre/post-market enabled;
    regular mode prefers Alpaca and falls back to regular-session Yahoo bars.
    When ``minimum_bars`` is set, an otherwise fresh but undersized Alpaca
    response also falls back to Yahoo. ``prefer_yahoo`` forces that provider
    for a retry when Alpaca bars cannot produce the requested metrics.
    """
    import math

    interval_key = str(interval).lower().replace("mins", "min").replace(" ", "")
    if interval_key in ("15m", "15min", "15t"):
        bars_needed = math.ceil(lookback_minutes / 15) + 10
    elif interval_key in ("5m", "5min", "5t"):
        bars_needed = math.ceil(lookback_minutes / 5) + 20
    else:
        bars_needed = int(lookback_minutes) + 50

    # Use Yahoo consistently for extended-session model inputs. The active
    # Alpaca feed may not return premarket/after-hours bars, and mixing it with
    # Yahoo during training would make the session coverage unpredictable.
    df = None
    if not include_extended_hours and not prefer_yahoo:
        df = fetch_intraday_history_alpaca(
            symbol,
            lookback_minutes=lookback_minutes,
            interval=interval,
        )
    if df is not None and not df.empty:
        latest_bar_time = pd.Timestamp(df.index[-1])
        if latest_bar_time.tzinfo is None:
            latest_bar_time = latest_bar_time.tz_localize("UTC")
        else:
            latest_bar_time = latest_bar_time.tz_convert("UTC")
        age_minutes = (
            pd.Timestamp.now(tz="UTC") - latest_bar_time
        ).total_seconds() / 60.0
        from config import EXTENDED_HOURS_MAX_INTRADAY_BAR_AGE_MINUTES

        enough_bars = minimum_bars is None or len(df) >= int(minimum_bars)
        if (
            -5.0 <= age_minutes
            <= float(EXTENDED_HOURS_MAX_INTRADAY_BAR_AGE_MINUTES)
            and enough_bars
        ):
            return df.tail(bars_needed)
        if not enough_bars:
            logger.warning(
                f"Alpaca intraday bars for {symbol} are fresh but insufficient "
                f"({len(df)} < {minimum_bars}); trying Yahoo history instead"
            )
        else:
            logger.warning(
                f"Alpaca intraday bars for {symbol} are stale "
                f"({age_minutes:.1f}m); trying Yahoo history instead"
            )
    elif prefer_yahoo and not include_extended_hours:
        logger.info(f"Retrying intraday history for {symbol} from Yahoo")

    try:
        yf_interval = "15m" if interval_key in ("15m", "15min", "15t") else "1m"
        if include_extended_hours and yf_interval == "15m":
            # Inference needs a few recent sessions for warm-up; retraining
            # requests a longer history explicitly through lookback_minutes.
            yf_period = "60d" if int(lookback_minutes) > 2400 else "5d"
        else:
            yf_period = "60d" if yf_interval == "15m" else "7d"

        logger.debug(
            f"Falling back to yfinance for {symbol}: "
            f"period={yf_period}, interval={yf_interval}, bars_needed={bars_needed}"
        )

        df_y = yf.download(
            symbol,
            period=yf_period,
            interval=yf_interval,
            prepost=bool(include_extended_hours),
            progress=False,
            auto_adjust=True,
        )
        if df_y is None or df_y.empty:
            logger.warning(f"yfinance intraday returned empty for {symbol}")
            return None

        df_y = df_y.copy()
        df_y.index = pd.to_datetime(df_y.index, utc=True, errors="coerce")
        df_y = df_y.loc[~df_y.index.isna()].sort_index()
        if include_extended_hours:
            ny_index = df_y.index.tz_convert("America/New_York")
            minute_of_day = ny_index.hour * 60 + ny_index.minute
            active_session = (minute_of_day >= 4 * 60) & (minute_of_day < 20 * 60)
            df_y = df_y.loc[active_session]
        df_y = df_y.sort_index().tail(bars_needed)
        hours_label = "extended_hours" if include_extended_hours else "regular_hours"
        df_y.attrs["data_source"] = f"yfinance_{yf_interval}_{hours_label}"

        logger.info(f"yfinance intraday data for {symbol}: {len(df_y)} bars (target {bars_needed})")
        return df_y

    except Exception as e:
        logger.error(f"yfinance intraday fetch failed for {symbol}: {e}", exc_info=True)
        return None
