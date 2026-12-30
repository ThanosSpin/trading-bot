"""Explicit, provider-consistent history requests for research comparisons."""

from datetime import datetime, timedelta, timezone

import pandas as pd

COMPACT_FEATURES = (
    "return_1",
    "return_5",
    "momentum_5",
    "momentum_20",
    "momentum_accel_5",
    "vol_6",
    "rsi_14",
    "relative_return_4",
    "relative_session_return",
    "volume_time_ratio",
    "vwap_distance",
    "spy_vol_regime",
)


def fetch_alpaca_research_history(symbol, days=365, feed="sip", api=None, end=None):
    """Read paginated, split/dividend-adjusted 15-minute bars, including extended sessions."""
    if not 1 <= days <= 1825:
        raise ValueError("History days must be between 1 and 1825")
    if feed not in ("sip", "iex"):
        raise ValueError("History feed must be sip or iex")
    if api is None:
        from broker import get_trading_api

        api = get_trading_api()
    from alpaca_trade_api.rest import TimeFrame, TimeFrameUnit

    end = (
        pd.Timestamp(end)
        if end is not None
        else pd.Timestamp(datetime.now(timezone.utc) - timedelta(minutes=30))
    )
    if end.tzinfo is None:
        raise ValueError("History end must be timezone aware")
    start = end - pd.Timedelta(days=days)
    rows = []
    # get_bars_iter follows response pagination. No row limit or tail truncation.
    for bar in api.get_bars_iter(
        symbol,
        TimeFrame(15, TimeFrameUnit.Minute),
        start=start.isoformat(),
        end=end.isoformat(),
        adjustment="all",
        feed=feed,
    ):
        rows.append(
            (
                bar.t,
                float(bar.o),
                float(bar.h),
                float(bar.l),
                float(bar.c),
                float(bar.v),
            )
        )
    if not rows:
        raise ValueError(f"Alpaca returned no {feed} history for {symbol}")
    frame = pd.DataFrame(
        rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    from predictive_model.time_features import intraday_session_types

    frame = frame.loc[intraday_session_types(frame.index).ne("closed").to_numpy()]
    frame.attrs.update(
        data_source=f"alpaca_{feed}_15m_extended_hours",
        requested_start=start.isoformat(),
        requested_end=end.isoformat(),
        requested_days=days,
    )
    if frame.empty:
        raise ValueError(f"No active-session bars returned for {symbol}")
    return frame


def load_research_inputs(source="yahoo", days=None, feed="sip"):
    if source not in ("yahoo", "alpaca"):
        raise ValueError("History source must be yahoo or alpaca")
    days = (365 if source == "alpaca" else 60) if days is None else days
    if source == "alpaca":
        end = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=30)
        bars = fetch_alpaca_research_history("ABBV", days, feed, end=end)
        benchmark = fetch_alpaca_research_history("SPY", days, feed, end=end)
    else:
        if days > 60 or days < 1:
            raise ValueError(
                "Yahoo 15-minute history supports at most 60 days; use --history-source alpaca"
            )
        from predictive_model.data_loader import fetch_intraday_history

        bars = fetch_intraday_history(
            "ABBV",
            lookback_minutes=days * 24 * 60,
            interval="15m",
            include_extended_hours=True,
        )
        benchmark = fetch_intraday_history(
            "SPY",
            lookback_minutes=days * 24 * 60,
            interval="15m",
            include_extended_hours=True,
        )
    if bars is None or bars.empty or benchmark is None or benchmark.empty:
        raise ValueError("Both ABBV and SPY history are required")
    return {
        "symbol": "ABBV",
        "bars": bars,
        "benchmark": benchmark,
        "history_request": {
            "source": source,
            "days": days,
            "feed": feed if source == "alpaca" else None,
        },
    }
