"""Equivalent session gates with bulk calendar lookups for long pooled panels."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from predictive_model.model_evaluation import (
    _global_promotion_decision,
    _metrics_from_signals,
)
from predictive_model.pooled_calendar import intraday_session_types


def assess(candidate):
    mode = candidate["mode"]
    if mode == "daily":
        return _global_promotion_decision(candidate, None)
    evaluation = candidate["walk_forward_evaluation"]
    frame = pd.DataFrame(evaluation["predictions"])
    index = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True))
    types = intraday_session_types(index).to_numpy()
    scopes = {}
    for session in ("regular", "premarket", "after_hours"):
        selected = frame.loc[types == session].copy()
        times = index[types == session]
        if selected.empty:
            scopes[session] = dict(
                accepted=False,
                reasons=["no session evaluation rows"],
                samples=0,
                sessions=0,
            )
            continue
        folds = selected.fold.nunique()
        selected["fold"] = (
            selected.fold.astype(str)
            + "|"
            + pd.Series(
                times.tz_convert("America/New_York").date, index=selected.index
            ).astype(str)
        )
        metrics = _metrics_from_signals(
            selected,
            selected.probability.to_numpy() >= selected.threshold.to_numpy(),
            evaluation["cost_bps"],
            252 * 26 // evaluation["holding_period_bars"],
            evaluation["trade_accounting"],
        )
        metrics["baseline_brier_score"] = float(
            brier_score_loss(selected.actual, selected.baseline_probability)
        )
        scoped = {**evaluation, "aggregate": metrics, "n_splits": int(folds)}
        decision = _global_promotion_decision(
            {"mode": mode, "walk_forward_evaluation": scoped}, None
        )
        reasons = [] if decision["accepted"] else list(decision["reasons"])
        sessions = len(set(times.tz_convert("America/New_York").date))
        minimum = 100 if session == "regular" else 20
        if len(selected) < minimum:
            reasons.append(f"only {len(selected)} session samples; need {minimum}")
        if sessions < 8:
            reasons.append(f"only {sessions} sessions; need 8")
        scopes[session] = {
            **decision,
            "accepted": not reasons,
            "reasons": reasons,
            "samples": len(selected),
            "sessions": sessions,
        }
    accepted = any(item["accepted"] for item in scopes.values())
    return dict(
        accepted=accepted,
        kind="session_scoped",
        session_approval_version=1,
        scopes=scopes,
        reasons=[
            f"{name}: " + ("; ".join(item["reasons"]) or "passed")
            for name, item in scopes.items()
        ],
    )
