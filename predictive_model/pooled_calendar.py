"""Bulk NYSE session classification with identical pooled feature semantics."""

from functools import lru_cache
import numpy as np
import pandas as pd
from predictive_model.time_features import nyse


@lru_cache(maxsize=16)
def year_bounds(year):
    schedule = nyse.schedule(start_date=f"{year}-01-01", end_date=f"{year}-12-31")
    result = {}
    for date, row in schedule.iterrows():
        opening = row.market_open.tz_convert("America/New_York")
        closing = row.market_close.tz_convert("America/New_York")
        result[pd.Timestamp(date).date()] = (
            opening.hour * 60 + opening.minute,
            closing.hour * 60 + closing.minute,
        )
    return result


def intraday_session_types(index):
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Pooled calendar requires timezone-aware timestamps")
    clock = index.tz_convert("America/New_York")
    dates = clock.date
    unique, inverse = np.unique(dates, return_inverse=True)
    bounds = np.array(
        [year_bounds(date.year).get(date, (-1, -1)) for date in unique], dtype=int
    ).reshape(-1, 2)
    opening = bounds[inverse, 0] if len(index) else np.array([], dtype=int)
    closing = bounds[inverse, 1] if len(index) else np.array([], dtype=int)
    minute = clock.hour * 60 + clock.minute
    values = np.select(
        [
            (opening >= 0) & (minute >= 240) & (minute < opening),
            (opening >= 0)
            & (closing > opening)
            & (minute >= opening)
            & (minute < closing),
            (closing >= 0) & (minute >= closing) & (minute < 1200),
        ],
        ["premarket", "regular", "after_hours"],
        default="closed",
    )
    return pd.Series(values, index=index, dtype="object")


def intraday_session_keys(index):
    clock = index.tz_convert("America/New_York")
    return pd.Series(
        [
            f"{day.isoformat()}|{session}"
            for day, session in zip(clock.date, intraday_session_types(index))
        ],
        index=index,
        dtype="object",
    )


def forward_returns(close, minutes=60):
    endpoint = close.index + pd.Timedelta(minutes=minutes)
    future = close.reindex(endpoint).to_numpy()
    same = (
        intraday_session_keys(close.index).to_numpy()
        == intraday_session_keys(endpoint).to_numpy()
    )
    result = pd.Series(future / close.to_numpy() - 1, index=close.index)
    return result.where(
        same
        & intraday_session_types(close.index).ne("closed").to_numpy()
        & close.gt(0).to_numpy()
        & (future > 0)
    ).replace([np.inf, -np.inf], np.nan)
