"""Causal raw-bar panels for the five-versus-forty pooled research benchmark."""

import numpy as np
import pandas as pd

from predictive_model.pooled_calendar import forward_returns as intraday_forward_returns
from predictive_model.pooled_calendar import intraday_session_types
from train_model.research_universe import build_features

EVALUATION_SYMBOLS = ("NVDA", "AAPL", "SPY", "ABBV", "PLTR")
BROAD_SYMBOLS = EVALUATION_SYMBOLS + (
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "AVGO",
    "AMD",
    "ORCL",
    "ADBE",
    "CRM",
    "INTC",
    "CSCO",
    "QCOM",
    "TXN",
    "MU",
    "AMAT",
    "JPM",
    "BAC",
    "GS",
    "MS",
    "V",
    "MA",
    "UNH",
    "JNJ",
    "MRK",
    "PFE",
    "LLY",
    "XOM",
    "CVX",
    "CAT",
    "DE",
    "HON",
    "COST",
    "WMT",
    "PG",
    "KO",
)
SECTORS = {
    **dict.fromkeys(
        (
            "NVDA",
            "AAPL",
            "PLTR",
            "MSFT",
            "AVGO",
            "AMD",
            "ORCL",
            "ADBE",
            "CRM",
            "INTC",
            "CSCO",
            "QCOM",
            "TXN",
            "MU",
            "AMAT",
        ),
        "XLK",
    ),
    **dict.fromkeys(("JPM", "BAC", "GS", "MS", "V", "MA"), "XLF"),
    **dict.fromkeys(("ABBV", "UNH", "JNJ", "MRK", "PFE", "LLY"), "XLV"),
    **dict.fromkeys(("GOOGL", "META"), "XLC"),
    **dict.fromkeys(("XOM", "CVX"), "XLE"),
    **dict.fromkeys(("CAT", "DE", "HON"), "XLI"),
    **dict.fromkeys(("COST", "WMT", "PG", "KO"), "XLP"),
    "AMZN": "XLY",
    "SPY": "SPY",
}
DAILY_FEATURES = (
    "return_1",
    "return_5",
    "return_20",
    "volatility_20",
    "distance_ma_5",
    "distance_ma_20",
    "distance_ma_60",
    "range_fraction",
    "open_to_close",
    "volume_ratio",
    "relative_spy_5",
    "relative_spy_20",
    "relative_sector_5",
    "relative_sector_20",
)


def clean_daily(bars):
    bars = bars.copy()
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("Daily raw bars require timezone-aware timestamps")
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Daily raw bars require sorted unique timestamps")
    bars = bars[["Open", "High", "Low", "Close", "Volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    valid = (
        np.isfinite(bars).all(axis=1)
        & bars[["Open", "High", "Low", "Close"]].gt(0).all(axis=1)
        & bars.Volume.ge(0)
        & bars.High.ge(bars[["Open", "Close", "Low"]].max(axis=1))
        & bars.Low.le(bars[["Open", "Close", "High"]].min(axis=1))
    )
    bars = bars.loc[valid]
    # Provider daily timestamps mark session opens; full OHLCV is only known at
    # the session close. 16:00 NY is conservative for early-close sessions.
    bars.index = bars.index.tz_convert("America/New_York").normalize() + pd.Timedelta(
        hours=16
    )
    if not bars.index.is_unique:
        raise ValueError("Duplicate daily session dates")
    return bars


def daily_features(bars, benchmark, sector):
    bars, benchmark, sector = map(clean_daily, (bars, benchmark, sector))
    close = bars.Close
    features = pd.DataFrame(index=bars.index)
    for horizon in (1, 5, 20):
        features[f"return_{horizon}"] = close.pct_change(horizon, fill_method=None)
    features["volatility_20"] = features.return_1.rolling(20).std()
    for window in (5, 20, 60):
        features[f"distance_ma_{window}"] = close / close.rolling(window).mean() - 1
    features["range_fraction"] = (bars.High - bars.Low) / close
    features["open_to_close"] = close / bars.Open - 1
    features["volume_ratio"] = bars.Volume / bars.Volume.shift(1).rolling(
        20
    ).mean().replace(0, np.nan)
    for name, reference in (("spy", benchmark), ("sector", sector)):
        for horizon in (5, 20):
            features[f"relative_{name}_{horizon}"] = close.pct_change(
                horizon, fill_method=None
            ) - reference.Close.pct_change(horizon, fill_method=None).reindex(
                bars.index
            )
    # Require the very next SPY session, rather than silently spanning missing
    # asset bars. Label endpoints are retained for purging across all symbols.
    next_sessions = (
        pd.Series(benchmark.index, index=benchmark.index).shift(-1).reindex(bars.index)
    )
    endpoint = pd.DatetimeIndex(next_sessions)
    future = close.reindex(endpoint).to_numpy()
    forward = pd.Series(future / close.to_numpy() - 1, index=bars.index)
    return features.loc[:, list(DAILY_FEATURES)], forward, next_sessions


def prepare_symbol(symbol, mode, bars, benchmark, sector, cost_bps=10.0):
    if mode == "daily":
        features, forward, endpoint = daily_features(bars, benchmark, sector)
        sessions = pd.Series("daily", index=features.index)
        momentum = volatility = pd.Series(0.0, index=features.index)
    elif mode == "intraday":
        features, valid = build_features(bars, benchmark, sector)
        features = features.rename(
            columns={
                "relative_xlv_60m": "relative_sector_60m",
                "relative_xlv_session": "relative_sector_session",
            }
        )
        forward = intraday_forward_returns(valid.Close, 60)
        endpoint = pd.Series(
            features.index + pd.Timedelta(minutes=60), index=features.index
        )
        sessions = intraday_session_types(features.index)
        momentum = features.momentum_60m_z.abs()
        volatility = features.volatility_60m
    else:
        raise ValueError("Raw panel mode must be daily or intraday")
    features = features.replace([np.inf, -np.inf], np.nan)
    valid = forward.notna() & endpoint.notna() & features.notna().all(axis=1)
    panel = features.loc[valid].copy()
    panel["forward_return"] = forward.loc[valid]
    panel["actual"] = panel.forward_return.gt(cost_bps / 10000).astype(int)
    panel["label_end"] = endpoint.loc[valid]
    panel["session"] = sessions.loc[valid]
    panel["regime_momentum"] = momentum.loc[valid]
    panel["regime_volatility"] = volatility.loc[valid]
    panel["symbol"] = symbol
    if mode == "intraday":
        # Intraday OHLCV bars are stamped at their start. Features and forecast
        # become available after the bar closes; shift both boundaries equally.
        panel.index = panel.index + pd.Timedelta(minutes=15)
        panel["label_end"] += pd.Timedelta(minutes=15)
    panel.index.name = "timestamp"
    return panel.reset_index(), list(features.columns)


def fetch_bars(symbol, mode, start, end, feed, api):
    from alpaca_trade_api.rest import TimeFrame, TimeFrameUnit

    timeframe = (
        TimeFrame.Day if mode == "daily" else TimeFrame(15, TimeFrameUnit.Minute)
    )
    records = [
        (bar.t, bar.o, bar.h, bar.l, bar.c, bar.v)
        for bar in api.get_bars_iter(
            symbol,
            timeframe,
            start=start.isoformat(),
            end=end.isoformat(),
            adjustment="all",
            feed=feed,
        )
    ]
    if not records:
        raise ValueError(f"No {feed} {mode} history for {symbol}")
    frame = pd.DataFrame(
        records, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
    )
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame = frame.set_index("timestamp").sort_index()
    if frame.index.duplicated().any():
        raise ValueError(f"Duplicate provider timestamps for {symbol}")
    return frame
