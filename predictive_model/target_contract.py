"""Shared meaningful-up labels and exact elapsed-time intraday endpoints."""
import numpy as np
import pandas as pd


def meaningful_up(return_value, minimum_move):
    return return_value >= minimum_move


def intraday_forward_returns(close, horizon_minutes, price_history=None):
    from predictive_model.time_features import intraday_session_keys, intraday_session_types
    if not isinstance(close.index, pd.DatetimeIndex) or close.index.tz is None:
        raise ValueError("Intraday targets require timezone-aware timestamps")
    if not close.index.is_unique:
        raise ValueError("Intraday targets require unique timestamps")
    prices = close if price_history is None else price_history
    if isinstance(prices, pd.DataFrame):
        prices = prices.iloc[:, 0]
    prices = pd.to_numeric(prices, errors="coerce")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None or not prices.index.is_unique:
        raise ValueError("Target price history requires unique timezone-aware timestamps")
    end_index = close.index + pd.Timedelta(minutes=horizon_minutes)
    endpoints = pd.Series(prices.reindex(end_index).to_numpy(), index=close.index)
    same_session = (intraday_session_keys(close.index).to_numpy() ==
                    intraday_session_keys(end_index).to_numpy())
    active = intraday_session_types(close.index).ne("closed").to_numpy()
    result = endpoints / pd.to_numeric(close, errors="coerce") - 1
    return result.where(same_session & active & close.gt(0) & endpoints.gt(0)).replace(
        [np.inf, -np.inf], np.nan)
