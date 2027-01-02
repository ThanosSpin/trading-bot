"""Frozen monthly pooled candidates and like-for-like future confirmation."""

from io import BytesIO
import hashlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score

from predictive_model.model_evaluation import (
    _fit_estimator,
    optimize_cost_aware_threshold,
)
from predictive_model.pooled_runtime import CONTRACT
from train_model.pooled_model_evaluation import (
    MODEL_PARAMS,
    make_windows,
    sample_symbols,
    select_regime,
    score,
)
from train_model.pooled_research_data import EVALUATION_SYMBOLS, SECTORS
from train_model.test_pooled_holdout import assess_holdout

DAILY_CONTRACT = "pooled_compact_daily_v1"
POLICY = dict(
    version=1,
    cost_bps=10.0,
    intraday_confirmation_months=1,
    daily_confirmation_months=3,
    ranking="median_fold_return_then_drawdown_adjusted_return_then_brier_skill",
    automatic_scopes=["regular"],
)


def validation_policy(mode):
    if mode not in {"future", "historical"}:
        raise ValueError("Unknown monthly validation mode")
    return {
        **POLICY,
        "validation_mode": mode,
        "evidence_type": (
            "prospective_fixed" if mode == "future" else "retrospective_rolling"
        ),
        "historical_holdout_fraction": 0.2 if mode == "historical" else None,
        "intraday_confirmation_months": 1 if mode == "future" else None,
        "daily_confirmation_months": 3 if mode == "future" else None,
    }


def _canonical_state(value):
    """Prediction state without pickle memo IDs, array padding or native handles."""
    import json
    import tempfile

    if isinstance(value, FrozenEstimator):
        # Freezing changes fitting behavior, not prediction weights. Some native
        # estimators delegate __deepcopy__ through this wrapper and copy back as
        # the underlying fitted estimator; both forms must have the same ID.
        return _canonical_state(value.estimator)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": _canonical_state(value.tolist()),
        }
    if isinstance(value, dict):
        return {
            str(key): _canonical_state(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical_state(item) for item in value]
    module = type(value).__module__
    name = type(value).__qualname__
    if module.startswith("catboost") and hasattr(value, "save_model"):
        with tempfile.TemporaryDirectory() as directory:
            path = __import__("pathlib").Path(directory) / "model.json"
            value.save_model(str(path), format="json")
            native = json.loads(path.read_text())
        native.pop("model_info", None)  # Training date/GUID are not prediction weights.
        return {"type": name, "native": _canonical_state(native)}
    if module.startswith("xgboost") and hasattr(value, "get_booster"):
        native = json.loads(value.get_booster().save_raw(raw_format="json"))
        return {
            "type": name,
            "native": _canonical_state(native),
            "classes": _canonical_state(value.classes_),
        }
    if hasattr(value, "tree_"):
        return {
            "type": name,
            "tree": _canonical_state(value.tree_.__getstate__()),
            "classes": _canonical_state(value.classes_),
        }
    if hasattr(value, "__dict__"):
        return {"type": module + "." + name, "state": _canonical_state(vars(value))}
    return {"type": module + "." + name, "value": str(value)}


def predictor_id(artifact):
    import json

    payload = {
        key: artifact.get(key)
        for key in (
            "model",
            "features",
            "feature_contract",
            "mode",
            "symbol",
            "decision_threshold",
            "pooled_regime_thresholds",
            "target_horizon",
            "target_min_move",
            "baseline_probability",
        )
    }
    encoded = json.dumps(
        _canonical_state(payload), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def development_plan(panel, end, n_splits=4):
    end = pd.Timestamp(end)
    common = None
    for symbol in EVALUATION_SYMBOLS:
        idx = pd.DatetimeIndex(
            panel.loc[panel.symbol.eq(symbol) & panel.label_end.lt(end), "timestamp"]
        ).sort_values()
        common = idx if common is None else common.intersection(idx)
    if len(common) < 240:
        raise ValueError("Monthly selection requires 240 common historical timestamps")
    route = common[max(20, int(len(common) * 0.1))]
    endpoints = np.linspace(
        int(len(common) * 0.5), len(common), n_splits + 1, dtype=int
    )
    folds = []
    for number, (start, stop) in enumerate(zip(endpoints[:-1], endpoints[1:]), 1):
        prior = common[(common >= route) & (common < common[start])]
        if len(prior) < 80:
            raise ValueError("Insufficient monthly fit/calibration calendar")
        folds.append(
            dict(
                fold=number,
                fit_start=route,
                calibration_start=prior[int(len(prior) * 0.6)],
                threshold_start=prior[int(len(prior) * 0.8)],
                test_start=common[start],
                test_end=common[stop] if stop < len(common) else end,
            )
        )
    return dict(
        routing_end=route, holdout_start=end, folds=folds, common_timestamps=len(common)
    )


def final_window(panel, plan, end):
    common = None
    for symbol in EVALUATION_SYMBOLS:
        idx = pd.DatetimeIndex(
            panel.loc[panel.symbol.eq(symbol) & panel.label_end.lt(end), "timestamp"]
        ).sort_values()
        common = idx if common is None else common.intersection(idx)
    prior = common[common >= plan["routing_end"]]
    return dict(
        fold=1,
        fit_start=plan["routing_end"],
        calibration_start=prior[int(len(prior) * 0.6)],
        threshold_start=prior[int(len(prior) * 0.8)],
        test_start=end,
        test_end=end + pd.Timedelta(nanoseconds=1),
    )


def selection_rank(item, mode):
    frame = pd.DataFrame(item["evaluation"]["predictions"])
    if mode != "daily":
        from predictive_model.pooled_calendar import intraday_session_types

        frame = frame.loc[
            intraday_session_types(
                pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True))
            )
            .eq("regular")
            .to_numpy()
        ]
    folds = [score(rows, 10.0, mode)["net_return"] for _, rows in frame.groupby("fold")]
    metrics = score(frame, 10.0, mode)
    return (
        float(np.median(folds)),
        metrics["net_return"] + 0.25 * metrics["max_drawdown"],
        metrics.get("brier_skill_score") or -1e9,
    )


def fit_group(panel, features, mode, source, plan, end):
    window = final_window(panel, plan, end)
    selected = select_regime(panel, mode, source["regime_thresholds"])
    fit, cal, threshold, _ = make_windows(selected, window, source["training_symbols"])
    cal = sample_symbols(cal, mode)
    if (
        len(fit) < 50
        or len(cal) < 20
        or fit.actual.nunique() != 2
        or cal.actual.nunique() != 2
    ):
        raise ValueError("Insufficient final monthly fit/calibration rows or classes")
    if set(source["training_symbols"]) - set(fit.symbol):
        raise ValueError("Monthly fit has missing cohort symbols")
    base = _fit_estimator(
        source["family"],
        MODEL_PARAMS,
        fit[features],
        fit.actual,
        cal[features],
        cal.actual,
    )
    model = CalibratedClassifierCV(
        FrozenEstimator(base), method="sigmoid", ensemble=False, n_jobs=1
    )
    model.fit(cal[features], cal.actual)
    return dict(
        model=model,
        base=base,
        fit=fit,
        threshold=sample_symbols(threshold, mode),
        window=window,
    )


def freeze_symbol(group, features, mode, source, symbol, end):
    rows = group["threshold"].loc[group["threshold"].symbol.eq(symbol)]
    if rows.empty:
        raise ValueError("No target-symbol threshold observations")
    choice = optimize_cost_aware_threshold(
        rows.actual.to_numpy(),
        group["model"].predict_proba(rows[features])[:, 1],
        rows.forward_return.to_numpy(),
        cost_bps=10.0,
        periods_per_year=252 if mode == "daily" else 252 * 26 // 4,
        minimum_trades=3 if mode == "daily" else 5,
        trade_accounting="held_position" if mode == "daily" else "independent_horizons",
    )
    if not choice["eligible"]:
        raise ValueError(
            "Final pre-confirmation threshold did not qualify; keep incumbent"
        )
    baseline = float(group["fit"].loc[group["fit"].symbol.eq(symbol), "actual"].mean())
    duration = 3 if mode == "daily" else 1
    artifact = dict(
        model=group["model"],
        base_model=group["base"],
        model_family=source["family"],
        symbol=symbol,
        mode=mode,
        feature_contract=DAILY_CONTRACT if mode == "daily" else CONTRACT,
        features=features,
        feature_schema={"features": features, "feature_count": len(features)},
        calibrated=True,
        num_classes=2,
        target_type="binary",
        target_contract_version=3,
        target_min_move=0.001,
        target_horizon="next_trading_session" if mode == "daily" else "60min",
        target_horizon_bars=1 if mode == "daily" else 4,
        sector_symbol=SECTORS[symbol],
        pooled_regime_thresholds=source["regime_thresholds"],
        allowed_sessions=["regular"],
        baseline_probability=baseline,
        decision_threshold=choice["best_threshold"],
        artifact_decision_threshold=choice["best_threshold"],
        threshold_selection_data_through=str(rows.label_end.max()),
        threshold_optimization=choice,
        trained_at=str(group["fit"].label_end.max()),
        training_data_through=str(group["fit"].label_end.max()),
        feature_importance={"top_features": []},
        extended_hours_trained=False,
        promotion_evaluation={
            "session_approval_version": 1,
            "accepted": False,
            "scopes": {
                name: {
                    "accepted": False,
                    "reasons": [
                        (
                            "Awaiting fresh fixed-window confirmation"
                            if name == "regular"
                            else "Explicitly disabled"
                        )
                    ],
                }
                for name in ("regular", "premarket", "after_hours")
            },
        },
        monthly_selection=dict(
            cohort=source["training_symbols"],
            cutoff=str(end),
            confirmation_start=str(end),
            confirmation_end=str(end + pd.DateOffset(months=duration)),
            policy=POLICY,
            window=group["window"],
            fit_label_end_max=str(group["fit"].label_end.max()),
            threshold_label_end_max=str(rows.label_end.max()),
        ),
    )
    artifact["monthly_model_id"] = predictor_id(artifact)
    return artifact


def compatible(challenger, champion):
    return all(
        challenger.get(key) == champion.get(key)
        for key in (
            "feature_contract",
            "target_horizon",
            "target_min_move",
            "features",
            "mode",
            "symbol",
        )
    )


def predictions(artifact, panel, start, end):
    mode = artifact["mode"]
    selected = select_regime(
        panel, mode, artifact.get("pooled_regime_thresholds") or {}
    )
    selected = selected.loc[
        selected.symbol.eq(artifact["symbol"])
        & selected.timestamp.ge(start)
        & selected.label_end.lt(end)
    ]
    selected = sample_symbols(selected, mode)
    if mode != "daily":
        selected = selected.loc[selected.session.eq("regular")]
    if selected.empty:
        return selected
    selected = selected.copy()
    selected["probability"] = artifact["model"].predict_proba(
        selected[artifact["features"]]
    )[:, 1]
    selected["calibration_probability"] = selected.probability
    selected["threshold"] = artifact["decision_threshold"]
    selected["baseline_probability"] = artifact["baseline_probability"]
    selected["trade_enabled"] = bool(artifact["threshold_optimization"]["eligible"])
    selected["fold"] = 1
    return selected


def comparison(challenger, champion, panel, start, end):
    mode = challenger["mode"]
    rows = predictions(challenger, panel, start, end)
    if rows.empty:
        return dict(
            accepted=False,
            reasons=["No fresh selected-scope confirmation observations"],
        )
    metrics = score(rows, 10.0, mode)
    scope = "daily" if mode == "daily" else "regular"
    assessment = assess_holdout(metrics, rows, mode, scope)
    result = dict(
        accepted=False,
        reasons=list(assessment["reasons"]),
        assessment=assessment,
        metrics=metrics,
        samples=len(rows),
        validation_data_through=str(rows.label_end.max()),
    )
    if not assessment["accepted"]:
        return result
    if champion is None:
        result.update(
            accepted=True, reasons=["Fresh confirmation passed; no incumbent artifact"]
        )
        return result
    if not compatible(challenger, champion):
        result["reasons"] = [
            "Incompatible incumbent feature/target contract; keep incumbent, explicit migration required"
        ]
        return result
    learning_end = champion.get("threshold_selection_data_through") or (
        champion.get("monthly_selection") or {}
    ).get("threshold_label_end_max")
    if learning_end is None or pd.Timestamp(learning_end) >= start:
        result["reasons"] = [
            "Incumbent learning/threshold cutoff is unknown or overlaps the validation period; keep incumbent"
        ]
        return result
    old = predictions(champion, panel, start, end)
    merged = rows[["timestamp", "actual", "forward_return"]].merge(
        old[["timestamp"]], on="timestamp"
    )
    minimum = 30 if mode == "daily" else 40
    if len(merged) < minimum:
        result["reasons"] = [
            f"Only {len(merged)} matched confirmation observations; need {minimum}"
        ]
        return result
    times = merged.timestamp
    new_metrics = score(rows.loc[rows.timestamp.isin(times)], 10.0, mode)
    old_metrics = score(old.loc[old.timestamp.isin(times)], 10.0, mode)
    reasons = []
    if new_metrics["net_return"] < old_metrics["net_return"] - 0.002:
        reasons.append("Challenger return trails incumbent by more than 0.20%")
    if new_metrics["brier_score"] > old_metrics["brier_score"] + 0.02:
        reasons.append("Challenger Brier is more than 0.02 worse")
    if new_metrics["max_drawdown"] < old_metrics["max_drawdown"] - 0.02:
        reasons.append("Challenger drawdown is more than 2% worse")
    if not (
        new_metrics["net_return"] > old_metrics["net_return"] + 0.001
        or new_metrics["brier_score"] < old_metrics["brier_score"] - 0.01
    ):
        reasons.append("No material return or calibration improvement")
    result.update(
        accepted=not reasons,
        reasons=reasons,
        matched_samples=len(merged),
        matched_challenger=new_metrics,
        matched_incumbent=old_metrics,
    )
    return result


def validation_scope(artifact, rows, metrics, now):
    return dict(
        accepted=True,
        samples=len(rows),
        sessions=len(
            pd.DatetimeIndex(rows.timestamp)
            .tz_convert("America/New_York")
            .normalize()
            .unique()
        ),
        brier_score=metrics["brier_score"],
        baseline_brier=metrics["baseline_brier_score"],
        roc_auc=(
            float(roc_auc_score(rows.actual, rows.probability))
            if rows.actual.nunique() == 2
            else None
        ),
        trading=metrics,
        validation_data_through=str(rows.label_end.max()),
        data_age_days=(now - rows.label_end.max()).total_seconds() / 86400,
        reasons=[],
        validation_status="passed",
        performance_suspended=False,
        validation_method="monthly_frozen_SIP_sector",
    )


def activate_confirmation(artifact, panel, result, now):
    import copy

    updated = copy.deepcopy(artifact)
    rows = predictions(
        artifact,
        panel,
        pd.Timestamp(artifact["monthly_selection"]["confirmation_start"]),
        pd.Timestamp(artifact["monthly_selection"]["confirmation_end"]),
    )
    scope = validation_scope(artifact, rows, result["metrics"], now)
    updated["champion_revalidation"] = {
        "version": 1,
        "checked_at": str(now),
        "scopes": {"regular": scope},
    }
    updated["validated_through"] = scope["validation_data_through"]
    updated["promotion_evaluation"]["accepted"] = True
    updated["promotion_evaluation"]["scopes"]["regular"] = {
        "accepted": True,
        "reasons": ["Development and fresh monthly confirmation passed"],
    }
    updated["metrics"] = result["metrics"]
    return updated, rows[artifact["features"]].iloc[[-1]]


def development_evaluation(panel, features, mode, symbols, family, plan):
    """The existing pooled fold rules, with cached session-gate classification."""
    from predictive_model.model_evaluation import EVALUATION_VERSION
    from predictive_model.pooled_assessment import assess
    from train_model.pooled_model_evaluation import regime_thresholds

    limits = regime_thresholds(panel, plan) if mode != "daily" else {}
    selected = select_regime(panel, mode, limits)
    all_rows = []
    for fold in plan["folds"]:
        fit, cal, threshold, test = make_windows(selected, fold, symbols)
        cal = sample_symbols(cal, mode)
        if (
            len(fit) < 50
            or len(cal) < 20
            or fit.actual.nunique() != 2
            or cal.actual.nunique() != 2
            or set(symbols) - set(fit.symbol)
        ):
            raise ValueError(
                "Insufficient pooled development fit/calibration/cohort coverage"
            )
        base = _fit_estimator(
            family, MODEL_PARAMS, fit[features], fit.actual, cal[features], cal.actual
        )
        model = CalibratedClassifierCV(
            FrozenEstimator(base), method="sigmoid", ensemble=False, n_jobs=1
        )
        model.fit(cal[features], cal.actual)
        threshold = sample_symbols(threshold, mode)
        test = sample_symbols(test, mode)
        threshold["probability"] = model.predict_proba(threshold[features])[:, 1]
        test["probability"] = model.predict_proba(test[features])[:, 1]
        for symbol in EVALUATION_SYMBOLS:
            selection = threshold.loc[threshold.symbol.eq(symbol)]
            rows = test.loc[test.symbol.eq(symbol)].copy()
            if selection.empty or rows.empty:
                raise ValueError("Missing fixed-five development threshold/test rows")
            choice = optimize_cost_aware_threshold(
                selection.actual.to_numpy(),
                selection.probability.to_numpy(),
                selection.forward_return.to_numpy(),
                cost_bps=10.0,
                periods_per_year=252 if mode == "daily" else 252 * 26 // 4,
                minimum_trades=3 if mode == "daily" else 5,
                trade_accounting=(
                    "held_position" if mode == "daily" else "independent_horizons"
                ),
            )
            rows["calibration_probability"] = rows.probability
            rows["threshold"] = choice["best_threshold"]
            rows["trade_enabled"] = bool(choice["eligible"])
            rows["threshold_eligible"] = bool(choice["eligible"])
            rows["baseline_probability"] = float(
                fit.loc[fit.symbol.eq(symbol), "actual"].mean()
            )
            rows["movement_probability"] = 1.0
            rows["movement_threshold"] = 0.0
            rows["fold"] = fold["fold"]
            all_rows.append(rows)
    predictions_frame = pd.concat(all_rows, ignore_index=True)
    per_symbol = {}
    for symbol, rows in predictions_frame.groupby("symbol"):
        fields = [
            "timestamp",
            "symbol",
            "actual",
            "forward_return",
            "probability",
            "calibration_probability",
            "threshold",
            "trade_enabled",
            "threshold_eligible",
            "baseline_probability",
            "movement_probability",
            "movement_threshold",
            "fold",
        ]
        evaluation = dict(
            version=EVALUATION_VERSION,
            mode=mode,
            n_splits=len(plan["folds"]),
            gap_bars=1 if mode == "daily" else 4,
            holding_period_bars=1 if mode == "daily" else 4,
            cost_bps=10.0,
            trade_accounting=(
                "held_position" if mode == "daily" else "independent_horizons"
            ),
            aggregate=score(rows, 10.0, mode),
            predictions=rows[fields].to_dict("records"),
        )
        per_symbol[symbol] = dict(
            evaluation=evaluation,
            assessment=assess({"mode": mode, "walk_forward_evaluation": evaluation}),
        )
    return dict(
        mode=mode,
        family=family,
        training_symbols=list(symbols),
        regime_thresholds=limits,
        model_params=MODEL_PARAMS,
        per_symbol=per_symbol,
    )
