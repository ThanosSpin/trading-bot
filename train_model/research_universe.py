"""Causal, session/sector-aware raw-bar features for offline ABBV research."""

import numpy as np
import pandas as pd

from predictive_model.target_contract import intraday_forward_returns
from predictive_model.pooled_calendar import intraday_session_types, intraday_session_keys
from predictive_model.model_evaluation import evaluation_sample_positions

UNIVERSE_FEATURES = (
    "return_15m_z",
    "momentum_60m_z",
    "volatility_60m",
    "vwap_distance_z",
    "session_return_z",
    "session_open_gap_z",
    "volume_pace",
    "relative_spy_60m",
    "relative_xlv_60m",
    "relative_xlv_session",
    "clock_sin",
    "clock_cos",
    "session_premarket",
    "session_regular",
    "session_after_hours",
)


def clean_bars(frame):
    frame = frame.copy()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Raw bars require timezone-aware timestamps")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Raw bars require sorted unique timestamps")
    if (frame.index.minute % 15 != 0).any() or (frame.index.second != 0).any():
        raise ValueError("Raw snapshots must contain 15-minute bars")
    frame = frame.loc[:, ["Open", "High", "Low", "Close", "Volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    valid = (
        np.isfinite(frame).all(axis=1)
        & frame[["Open", "High", "Low", "Close"]].gt(0).all(axis=1)
        & frame["Volume"].ge(0)
    )
    valid &= frame["High"].ge(frame[["Open", "Close", "Low"]].max(axis=1))
    valid &= frame["Low"].le(frame[["Open", "Close", "High"]].min(axis=1))
    valid &= intraday_session_types(frame.index).ne("closed")
    return frame.loc[valid]


def elapsed_return(close, minutes):
    past = close.reindex(close.index - pd.Timedelta(minutes=minutes)).to_numpy()
    return (close / past - 1).replace([np.inf, -np.inf], np.nan)


def session_return(frame):
    keys = intraday_session_keys(frame.index)
    return frame["Close"] / frame["Open"].groupby(keys).transform("first") - 1


def build_features(bars, benchmark, sector):
    """Use only completed bars at/before each provider timestamp; no backfill."""
    bars, benchmark, sector = map(clean_bars, (bars, benchmark, sector))
    if bars.empty or benchmark.empty or sector.empty:
        raise ValueError(
            "ABBV, SPY and XLV must each contain valid active-session bars"
        )
    if not bars.index.intersection(sector.index).size:
        raise ValueError("XLV has no timestamps overlapping ABBV")
    close = bars["Close"]
    ret = elapsed_return(close, 15)
    sigma = ret.rolling("180min", min_periods=4).std().replace(0, np.nan)
    mom = elapsed_return(close, 60)
    keys = intraday_session_keys(bars.index)
    types = intraday_session_types(bars.index)
    typical = (bars["High"] + bars["Low"] + close) / 3
    cumulative_volume = bars["Volume"].groupby(keys).cumsum()
    vwap = (typical * bars["Volume"]).groupby(
        keys
    ).cumsum() / cumulative_volume.replace(0, np.nan)
    own_session = session_return(bars)
    clock = bars.index.tz_convert("America/New_York")
    dates = pd.Series(clock.date, index=bars.index)
    regular_close = (
        close.loc[types.eq("regular")].groupby(dates.loc[types.eq("regular")]).last()
    )
    previous_regular = dates.map(regular_close.shift(1))
    first_open = bars["Open"].groupby(keys).transform("first")
    # Each session/clock slot occurs at most once per NY trading date. Shift
    # before rolling so expected volume uses prior dates only.
    slots = pd.Series(clock.hour * 60 + clock.minute, index=bars.index)
    expected_volume = cumulative_volume.groupby([types, slots]).transform(
        lambda values: values.shift(1).rolling(20, min_periods=3).mean()
    )
    angle = 2 * np.pi * (slots + 15) / 1440  # Close of the provider's 15-minute bar.
    features = pd.DataFrame(
        {
            "return_15m_z": ret / sigma,
            "momentum_60m_z": mom / (2 * sigma),
            "volatility_60m": ret.rolling("60min", min_periods=3).std(),
            "vwap_distance_z": (close / vwap - 1) / sigma,
            "session_return_z": own_session / sigma,
            "session_open_gap_z": (first_open / previous_regular - 1) / sigma,
            "volume_pace": cumulative_volume / expected_volume.replace(0, np.nan),
            "relative_spy_60m": mom
            - elapsed_return(benchmark["Close"], 60).reindex(bars.index),
            "relative_xlv_60m": mom
            - elapsed_return(sector["Close"], 60).reindex(bars.index),
            "relative_xlv_session": own_session
            - session_return(sector).reindex(bars.index),
            "clock_sin": np.sin(angle),
            "clock_cos": np.cos(angle),
            "session_premarket": types.eq("premarket").astype(int),
            "session_regular": types.eq("regular").astype(int),
            "session_after_hours": types.eq("after_hours").astype(int),
        },
        index=bars.index,
    ).replace([np.inf, -np.inf], np.nan)
    return features.loc[:, list(UNIVERSE_FEATURES)], bars


def fixed_calendar_folds(index, reference_folds, horizon_minutes=60, gap_bars=4):
    """Map the reference calendar windows onto the broader eligible universe."""
    folds = []
    previous_endpoint = None
    for source in reference_folds:
        start = pd.Timestamp(source["test_start_timestamp"])
        end = pd.Timestamp(source["test_end_timestamp"])
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Reference fold boundaries must be timezone aware")
        if previous_endpoint is not None:
            start = max(start, previous_endpoint)
        test_start = int(index.searchsorted(start))
        test_end = int(index.searchsorted(end, side="right"))
        train_time = pd.Timestamp(source["train_end_timestamp"])
        train_end = min(
            int(index.searchsorted(train_time, side="right")),
            test_start - gap_bars,
            int(
                index.searchsorted(
                    start - pd.Timedelta(minutes=horizon_minutes), side="left"
                )
            ),
        )
        if train_end < 80 or test_end - test_start < 15:
            raise ValueError("Reference calendar fold has insufficient rebuilt data")
        selected = evaluation_sample_positions(
            index[test_start:test_end], 4, "intraday"
        )
        previous_endpoint = index[test_start + selected[-1]] + pd.Timedelta(
            minutes=horizon_minutes
        )
        folds.append(
            {
                "fold": int(source["fold"]),
                "train_start": 0,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "gap_bars": gap_bars,
            }
        )
    return folds


def rebuild_dataset(bars, benchmark, sector, reference_inputs, reference_folds):
    cutoff = reference_inputs["X"].index.max()
    horizon = pd.Timedelta(minutes=60)
    # The original saved OOF cutoff is conservative. No later feature rows or
    # labels beyond their 60-minute endpoints enter this rebuild.
    bars = bars.loc[bars.index <= cutoff + horizon]
    benchmark = benchmark.loc[benchmark.index <= cutoff]
    sector = sector.loc[sector.index <= cutoff]
    features, valid_bars = build_features(bars, benchmark, sector)
    forward = intraday_forward_returns(valid_bars["Close"], 60)
    eligible = forward.notna() & (features.index <= cutoff)
    X = features.loc[eligible].copy()
    returns = forward.loc[X.index]
    cost = float(reference_inputs["cost_bps"])
    y = returns.gt(cost / 10000).astype(int)
    params = dict(reference_inputs["model_params"])
    params.pop("scale_pos_weight", None)
    params.update(
        n_estimators=150,
        max_depth=2,
        min_child_weight=10,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        reg_alpha=0.1,
        n_jobs=1,
        random_state=42,
    )
    folds = fixed_calendar_folds(X.index, reference_folds)
    inputs = dict(
        X=X,
        y=y,
        training_target=y.astype(float),
        movement_target=pd.Series(1, index=X.index, dtype=int),
        forward_returns=returns,
        model_params=params,
        mode="intraday",
        n_splits=len(folds),
        gap_bars=4,
        cost_bps=cost,
        max_features=len(UNIVERSE_FEATURES),
        holding_period_bars=4,
        folds_override=folds,
        separate_threshold_selection=True,
    )
    types = intraday_session_types(X.index)
    coverage = {
        "raw_rows_through_endpoint": len(bars),
        "valid_ohlcv_rows": len(valid_bars),
        "eligible_rows": len(X),
        "previous_filtered_rows": len(reference_inputs["X"]),
        "feature_cutoff": str(cutoff),
        "last_label_endpoint": str(X.index.max() + horizon),
        "session_rows": types.value_counts().to_dict(),
        "missing_feature_rows": X.isna().sum().to_dict(),
        "sector_exact_timestamp_coverage": float(X.index.isin(sector.index).mean()),
        "target": "60-minute forward return > round-trip transaction cost",
        "regime_filter_applied": False,
    }
    return inputs, coverage
