"""Exact compact pooled feature contract for regular-session CatBoost artifacts."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from predictive_model.time_features import intraday_session_types
from train_model.research_universe import build_features

CONTRACT = "pooled_compact_intraday_v1"


def feature_context(artifact, bars, benchmark, sector, now, max_age_minutes=30):
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        raise ValueError("Pooled inference requires an aware current timestamp")
    if artifact.get("feature_contract") != CONTRACT:
        raise ValueError("Unknown pooled feature contract")
    if artifact.get("allowed_sessions") != ["regular"]:
        raise ValueError("Pooled artifact must be restricted to regular hours")
    if intraday_session_types(pd.DatetimeIndex([now])).iloc[0] != "regular":
        raise ValueError("Pooled artifacts are regular-hours only")
    frames = []
    for frame in (bars, benchmark, sector):
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError("Pooled raw history requires aware timestamps")
        frames.append(frame.loc[frame.index + pd.Timedelta(minutes=15) <= now])
    bars, benchmark, sector = frames
    if bars.empty:
        raise ValueError("No completed pooled asset bar")
    bar = bars.index[-1]
    available = bar + pd.Timedelta(minutes=15)
    if (now - bar).total_seconds() / 60 > max_age_minutes:
        raise ValueError("Pooled asset bar is stale")
    if (
        not intraday_session_types(
            pd.DatetimeIndex([bar, bar + pd.Timedelta(minutes=60)])
        )
        .eq("regular")
        .all()
    ):
        raise ValueError("Pooled 60-minute forecast would leave regular hours")
    if bar not in benchmark.index or bar not in sector.index:
        raise ValueError("Missing exact pooled market/sector reference bar")
    benchmark = benchmark.loc[benchmark.index <= bar]
    sector = sector.loc[sector.index <= bar]
    features, valid_bars = build_features(bars, benchmark, sector)
    clock = valid_bars.index.tz_convert("America/New_York")
    current_clock = bar.tz_convert("America/New_York")
    prior_slot = (
        (clock.hour == current_clock.hour)
        & (clock.minute == current_clock.minute)
        & (valid_bars.index < bar)
    )
    prior_regular = intraday_session_types(valid_bars.index).eq("regular").to_numpy()
    if int(np.sum(prior_slot & prior_regular)) < 20:
        raise ValueError(
            "Pooled volume baseline requires 20 prior regular clock-slot observations"
        )
    features = features.rename(
        columns={
            "relative_xlv_60m": "relative_sector_60m",
            "relative_xlv_session": "relative_sector_session",
        }
    )
    expected = artifact["features"]
    if list(features.columns) != expected or bar not in features.index:
        raise ValueError("Pooled feature schema/latest bar mismatch")
    latest = features.loc[[bar], expected].copy()
    if not np.isfinite(latest.to_numpy()).all():
        raise ValueError("Latest pooled feature row has missing/nonfinite values")
    limits = artifact["pooled_regime_thresholds"]["regular"]
    mom = abs(float(latest.iloc[0]["momentum_60m_z"]))
    vol = float(latest.iloc[0]["volatility_60m"])
    regime = "mom" if mom >= limits["momentum"] or vol >= limits["volatility"] else "mr"
    expected_regime = "mom" if artifact["mode"] == "intraday_mom" else "mr"
    if regime != expected_regime:
        raise ValueError(
            f"Pooled frozen regime is {regime}; artifact requires {expected_regime}"
        )
    return dict(
        features=latest,
        bar_time=bar,
        available_at=available,
        regime=regime,
        bar_age_minutes=(now - bar).total_seconds() / 60,
    )


def fetch_history(symbol, now, cache_dir, api):
    """SIP/all-adjusted history, full refresh daily and incremental each 15m slot."""
    from alpaca_trade_api.rest import TimeFrame, TimeFrameUnit

    now = pd.Timestamp(now).tz_convert("UTC")
    start = now - pd.Timedelta(days=60)
    slot = now.floor("15min").isoformat()
    day = now.tz_convert("America/New_York").date().isoformat()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{symbol}_sip.joblib"
    cached = None
    if path.exists():
        try:
            cached = joblib.load(path)
            if cached.get("day") != day:
                cached = None
        except Exception:
            cached = None
    if cached and cached.get("slot") == slot:
        return cached["bars"]
    request_start = start
    if cached is not None and not cached["bars"].empty:
        request_start = max(
            start, cached["bars"].index.max() - pd.Timedelta(minutes=15)
        )
    records = [
        (bar.t, float(bar.o), float(bar.h), float(bar.l), float(bar.c), float(bar.v))
        for bar in api.get_bars_iter(
            symbol,
            TimeFrame(15, TimeFrameUnit.Minute),
            start=request_start.isoformat(),
            end=now.isoformat(),
            feed="sip",
            adjustment="all",
        )
    ]
    if records:
        new = pd.DataFrame(
            records, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
        )
        new["timestamp"] = pd.to_datetime(new.timestamp, utc=True)
        new = new.set_index("timestamp")
    else:
        new = pd.DataFrame(
            columns=["Open", "High", "Low", "Close", "Volume"],
            index=pd.DatetimeIndex([], tz="UTC"),
        )
    frame = new if cached is None else pd.concat([cached["bars"], new])
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.loc[frame.index >= start]
    if frame.empty:
        raise ValueError(f"No SIP pooled history for {symbol}")
    from uuid import uuid4

    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    joblib.dump(dict(day=day, slot=slot, bars=frame), temporary)
    temporary.replace(path)
    return frame


def predict_pooled(
    artifact, symbol, now=None, api=None, cache_dir=None, max_age_minutes=30
):
    from predictive_model.session_approval import session_inference_eligibility

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    # Enforce permissions before any API calls, including diagnostic predictions.
    if intraday_session_types(pd.DatetimeIndex([now])).iloc[0] != "regular":
        raise ValueError("Pooled artifacts are regular-hours only")
    allowed, reason = session_inference_eligibility(artifact, "regular")
    if not allowed:
        raise ValueError(reason)
    if artifact.get("symbol") != symbol or not artifact.get(
        "threshold_optimization", {}
    ).get("eligible"):
        raise ValueError("Pooled symbol/threshold is not eligible")
    if api is None:
        from broker import get_trading_api

        api = get_trading_api()
    if cache_dir is None:
        from config import DATA_DIR

        cache_dir = Path(DATA_DIR) / "pooled_live_cache"
    sector_symbol = artifact["sector_symbol"]
    histories = {
        name: fetch_history(name, now, cache_dir, api)
        for name in dict.fromkeys((symbol, "SPY", sector_symbol))
    }
    context = feature_context(
        artifact,
        histories[symbol],
        histories["SPY"],
        histories[sector_symbol],
        now,
        max_age_minutes,
    )
    probability = float(artifact["model"].predict_proba(context["features"])[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Pooled model returned invalid probability")
    from predictive_model.model_xgb import probability_to_position_size

    return dict(
        final_prob=probability,
        position_size=probability_to_position_size(
            probability, artifact["decision_threshold"]
        ),
        feature_available_at=context["available_at"].isoformat(),
        feature_close_price=float(histories[symbol].loc[context["bar_time"], "Close"]),
        decision_threshold=artifact["decision_threshold"],
        threshold_metric="cost_aware_net_return",
        model_type="binary",
        model_family=artifact.get("model_family", "catboost"),
        feature_contract=CONTRACT,
        target_horizon="60min",
        target_min_move=0.001,
        target_contract_version=3,
        top_features=[],
        pooled_context=dict(
            regime=context["regime"],
            history_rows=len(histories[symbol]),
            bar_time=context["bar_time"].isoformat(),
            available_at=context["available_at"].isoformat(),
            bar_age_minutes=context["bar_age_minutes"],
        ),
    )


def outcome_close(symbol, prediction_time, now=None, api=None, cache_dir=None):
    """The exact SIP close 60m after feature availability, with no later-bar fill."""
    prediction_time = pd.Timestamp(prediction_time)
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    endpoint = prediction_time + pd.Timedelta(minutes=60)
    if endpoint > now:
        return None
    if api is None:
        from broker import get_trading_api

        api = get_trading_api()
    if cache_dir is None:
        from config import DATA_DIR

        cache_dir = Path(DATA_DIR) / "pooled_live_cache"
    bars = fetch_history(symbol, now, cache_dir, api)
    start = endpoint - pd.Timedelta(minutes=15)
    if start not in bars.index:
        return None
    if (
        not intraday_session_types(
            pd.DatetimeIndex([prediction_time - pd.Timedelta(minutes=15), start])
        )
        .eq("regular")
        .all()
    ):
        return None
    price = float(bars.loc[start, "Close"])
    return price if np.isfinite(price) and price > 0 else None


DAILY_CONTRACT = "pooled_compact_daily_v1"


def fetch_daily_history(symbol, now, cache_dir, api):
    from alpaca_trade_api.rest import TimeFrame

    now = pd.Timestamp(now).tz_convert("UTC")
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{symbol}_daily_sip.joblib"
    slot = now.floor("15min").isoformat()
    if path.exists():
        cached = joblib.load(path)
        if cached["slot"] == slot:
            return cached["bars"]
    records = [
        (bar.t, float(bar.o), float(bar.h), float(bar.l), float(bar.c), float(bar.v))
        for bar in api.get_bars_iter(
            symbol,
            TimeFrame.Day,
            start=(now - pd.Timedelta(days=400)).isoformat(),
            end=now.isoformat(),
            feed="sip",
            adjustment="all",
        )
    ]
    if not records:
        raise ValueError("No SIP daily history")
    frame = pd.DataFrame(
        records, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
    )
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame = frame.set_index("timestamp").sort_index()
    from uuid import uuid4

    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    joblib.dump(dict(slot=slot, bars=frame), temporary)
    temporary.replace(path)
    return frame


def predict_pooled_daily(artifact, symbol, now=None, api=None, cache_dir=None):
    from predictive_model.session_approval import session_inference_eligibility
    from train_model.pooled_research_data import daily_features, clean_daily
    from predictive_model.pooled_calendar import year_bounds

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if (
        not session_inference_eligibility(artifact, "regular")[0]
        or intraday_session_types(pd.DatetimeIndex([now])).iloc[0] != "regular"
    ):
        raise ValueError("Pooled daily approval is regular-hours only")
    if (
        artifact.get("feature_contract") != DAILY_CONTRACT
        or artifact.get("symbol") != symbol
    ):
        raise ValueError("Pooled daily schema/symbol mismatch")
    if api is None:
        from broker import get_trading_api

        api = get_trading_api()
    if cache_dir is None:
        from config import DATA_DIR

        cache_dir = Path(DATA_DIR) / "pooled_live_cache"
    names = (symbol, "SPY", artifact["sector_symbol"])
    histories = {
        name: fetch_daily_history(name, now, cache_dir, api) for name in set(names)
    }
    trimmed = {}
    for name, bars in histories.items():
        available = bars.index.tz_convert(
            "America/New_York"
        ).normalize() + pd.Timedelta(hours=16)
        trimmed[name] = bars.loc[available <= now]
    features, _, _ = daily_features(*(trimmed[name] for name in names))
    if features.empty or list(features.columns) != artifact["features"]:
        raise ValueError("Pooled daily features unavailable")
    latest = features.iloc[[-1]]
    valid_days = {**year_bounds(now.year - 1), **year_bounds(now.year)}
    completed = [
        pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=16)
        for day in valid_days
        if pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=16)
        <= now
    ]
    if (
        not completed
        or latest.index[-1] != max(completed)
        or not np.isfinite(latest.to_numpy()).all()
    ):
        raise ValueError("Pooled daily latest completed session is missing/stale")
    probability = float(artifact["model"].predict_proba(latest)[0, 1])
    from predictive_model.model_xgb import probability_to_position_size

    return dict(
        final_prob=probability,
        decision_threshold=artifact["decision_threshold"],
        threshold_metric="cost_aware_net_return",
        position_size=probability_to_position_size(
            probability, artifact["decision_threshold"]
        ),
        model_type="binary",
        model_family=artifact["model_family"],
        feature_contract=DAILY_CONTRACT,
        feature_available_at=latest.index[-1].isoformat(),
        feature_close_price=float(
            clean_daily(trimmed[symbol]).loc[latest.index[-1], "Close"]
        ),
        target_contract_version=3,
        target_min_move=0.001,
        target_horizon="next_trading_session",
        top_features=[],
    )


def daily_outcome_close(symbol, prediction_time, now=None, api=None, cache_dir=None):
    from train_model.pooled_research_data import clean_daily

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if api is None:
        from broker import get_trading_api

        api = get_trading_api()
    if cache_dir is None:
        from config import DATA_DIR

        cache_dir = Path(DATA_DIR) / "pooled_live_cache"
    benchmark = clean_daily(fetch_daily_history("SPY", now, cache_dir, api))
    later = benchmark.index[benchmark.index > pd.Timestamp(prediction_time)]
    if not len(later) or later[0] > now:
        return None
    bars = clean_daily(fetch_daily_history(symbol, now, cache_dir, api))
    return float(bars.loc[later[0], "Close"]) if later[0] in bars.index else None
