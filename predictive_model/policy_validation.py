"""Chronological model-policy validation; no broker calls or artifact writes.

Every fit uses separate fit, probability-calibration and policy-tuning windows.
Label end times survive filtering, so purging and holding periods use the original
market timeline. Returns describe a fixed-horizon research policy, not the bot's
portfolio, order fills, risk limits or discretionary exits.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predictive_model.time_features import intraday_session_types


POLICY_VERSION = 7
EVENT = "forward_return_above_min_move"
FAMILIES = ("xgb", "shallow_xgb", "logistic", "constant")
RETURN_FAMILIES = ("ridge_return", "extra_trees_return")
RESEARCH_FAMILIES = (*FAMILIES, "catboost", *RETURN_FAMILIES)
RIDGE_ALPHA = 100.0
EXTRA_TREES_PARAMS = {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 20,
                      "max_features": .5, "bootstrap": False, "random_state": 42, "n_jobs": 1}
RETURN_MARGIN_BPS = (0.0, 5.0, 10.0, 20.0)
ROUTING_COLUMNS = {"ret_12", "mom_12_abs", "mom_4_abs", "vol_12", "vol_extended", "vol_regime"}


def validate_timeline(X, label_end):
    if not X.index.is_monotonic_increasing or not X.index.is_unique:
        raise ValueError("Features must have a sorted, unique chronological index")
    if not label_end.index.equals(X.index):
        raise ValueError("Label end timestamps must align exactly with features")
    if label_end.isna().any() or not (label_end.to_numpy() > X.index.to_numpy()).all():
        raise ValueError("Every label must end strictly after its feature timestamp")


def purge_before(frame, label_end, boundary):
    """Exclude outcomes that touch or cross the next window's first timestamp."""
    return frame.loc[label_end.reindex(frame.index) < boundary]


def non_overlapping_index(index, label_end):
    selected = []
    available = None
    for timestamp in index:
        if available is None or timestamp >= available:
            selected.append(timestamp)
            available = label_end.loc[timestamp]
    return pd.Index(selected)


def independent_trade_metrics(actual, probability, returns, signal, index, label_end,
                              cost_bps=10.0):
    """One fixed-horizon position at a time; charge a round trip on every entry."""
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)
    returns = np.asarray(returns, dtype=float)
    signal = np.asarray(signal, dtype=bool)
    taken = executed_entries(signal, index, label_end)
    net = returns[taken] - cost_bps / 10000.0
    equity = np.r_[1.0, np.cumprod(1.0 + net)]
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    gains, losses = net[net > 0].sum(), -net[net < 0].sum()
    return {
        "samples": len(actual), "trade_count": int(taken.sum()),
        "bars_in_market": int(taken.sum()),
        "net_return": float(equity[-1] - 1),
        "profit_factor": float(min(gains / losses, 10)) if losses else (10.0 if gains else 0.0),
        "max_drawdown": float(drawdown.min()),
        "win_rate": float((net > 0).mean()) if len(net) else 0.0,
        "average_net_trade_return": float(net.mean()) if len(net) else 0.0,
        "accuracy": float((actual == signal.astype(int)).mean()),
        "brier_score": float(brier_score_loss(actual, probability)),
        "logloss": float(log_loss(actual, probability, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(actual, probability)) if len(np.unique(actual)) == 2 else None,
        "cost_bps": float(cost_bps),
        # Irregular routed observations are not an equally spaced return series.
        "sharpe": None, "annualization": "not_estimated_for_irregular_trades",
    }


def executed_entries(signal, index, label_end):
    taken = np.zeros(len(index), dtype=bool)
    available = None
    for i, timestamp in enumerate(index):
        if signal[i] and (available is None or timestamp >= available):
            taken[i] = True
            available = label_end.loc[timestamp]
    return taken


def _regime_mask(X, config, mode):
    if not config:
        return pd.Series(True, index=X.index)
    sessions = intraday_session_types(X.index)
    extended = sessions.isin(["premarket", "after_hours"])
    mom = np.where(extended, config["extended_momentum_threshold"], config["momentum_threshold"])
    vol = np.where(extended, config["extended_volatility_threshold"], config["volatility_threshold"])
    valid = X["mom_4_abs"].notna() & X["vol_regime"].notna()
    if not config.get("extended_hours_supported", False):
        valid &= ~extended
    momentum = (X["mom_4_abs"] >= mom) | (X["vol_regime"] >= vol)
    return valid & (momentum if mode == "intraday_mom" else ~momentum)


def _fit_regime(X, mode):
    if mode not in ("intraday_mr", "intraday_mom"):
        return None
    sessions = intraday_session_types(X.index)
    regular = X.loc[sessions.eq("regular")]
    extended = X.loc[sessions.isin(["premarket", "after_hours"])]
    config = {"version": 2, "momentum_bars": 4, "volatility_bars": 12,
              "extended_volatility_bars": 4, "extended_volatility_min_periods": 2,
              "percentile": 0.70, "fit_end": str(X.index[-1]), "fit_rows": len(X),
              "rule": "session_specific_volatility; mom_when_abs_momentum_or_volatility_meets_threshold"}
    for frame, prefix in ((regular, ""), (extended, "extended_")):
        clean = frame[["mom_4_abs", "vol_regime"]].dropna()
        if len(clean) < 20:
            if prefix:
                # Persist finite schema-compatible placeholders, but explicitly
                # disable extended routing when it was not learned on fit data.
                config["extended_momentum_threshold"] = config["momentum_threshold"]
                config["extended_volatility_threshold"] = config["volatility_threshold"]
                config["extended_hours_supported"] = False
                continue
            raise ValueError(f"Insufficient fit-only {prefix or 'regular_'}regime rows")
        config[prefix + "momentum_threshold"] = float(clean.mom_4_abs.quantile(.70))
        config[prefix + "volatility_threshold"] = float(clean.vol_regime.quantile(.70))
        if prefix:
            config["extended_hours_supported"] = True
    return config


def _estimator(family, params, y):
    if family == "catboost":
        # Optional research dependency. Importing the normal trading pipeline
        # must not require CatBoost or alter its installed environment.
        from catboost import CatBoostClassifier
        negative, positive = int((y == 0).sum()), int((y == 1).sum())
        return CatBoostClassifier(iterations=200, depth=3, learning_rate=.03,
            l2_leaf_reg=10., loss_function="Logloss", has_time=True,
            boosting_type="Ordered", random_seed=42, thread_count=1,
            class_weights=[1., negative / positive] if negative and positive else None,
            nan_mode="Min", allow_writing_files=False, verbose=False)
    if family == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=42))
    options = dict(params)
    options.pop("scale_pos_weight", None)
    options.pop("early_stopping_rounds", None)
    negatives, positives = int((y == 0).sum()), int((y == 1).sum())
    if positives and negatives:
        options["scale_pos_weight"] = negatives / positives
    if family == "shallow_xgb":
        options.update(max_depth=2, n_estimators=100, learning_rate=.035,
                       min_child_weight=10, reg_lambda=10, reg_alpha=1)
    if family not in ("xgb", "shallow_xgb"):
        raise ValueError(f"Unknown classifier family: {family}")
    return XGBClassifier(**options)


def _calibrate(estimator, X_fit, y_fit, X_cal, y_cal, stage="direction"):
    if y_fit.nunique() < 2 or y_cal.nunique() < 2 or min(y_cal.value_counts()) < 5:
        raise ValueError(f"Insufficient calibration evidence ({stage}): fit classes={y_fit.value_counts().to_dict()}, "
                         f"calibration classes={y_cal.value_counts().to_dict()}; require at least five per calibration class")
    estimator.fit(X_fit, y_fit)
    # sklearn 1.6 can still invoke its default 5-fold splitter for FrozenEstimator.
    # A single prediction partition avoids that splitter; the frozen fit is a
    # no-op, so the reserved calibration window never refits the classifier.
    rows = np.arange(len(X_cal))
    calibrated = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid",
                                       cv=[(rows, rows)], n_jobs=1)
    calibrated.fit(X_cal, y_cal)
    return estimator, calibrated


class ConstantProbability:
    """A fit-window base-rate forecast that can be saved in an artifact."""
    def __init__(self, probability):
        self.probability = float(probability)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.full(len(X), self.probability)
        return np.column_stack([1 - p, p])


class CalibratedReturnForecast:
    """Keep an expected-return forecast distinct from an event probability.

    The regressor and its preprocessing see fit-window returns only. A separate
    sigmoid mapping sees only calibration-window forecasts and event labels;
    that mapping is for probability scoring, not for return-based entries.
    """
    def __init__(self, regressor, event_calibrator):
        self.regressor = regressor
        self.event_calibrator = event_calibrator

    def predict_return(self, X):
        return self.regressor.predict(X)

    def predict_proba(self, X):
        forecast = self.predict_return(X).reshape(-1, 1)
        return self.event_calibrator.predict_proba(forecast)


def return_forecast_metrics(realized, predicted, baseline):
    """Assess return forecasts against a preceding fit-window mean forecast."""
    realized, predicted, baseline = (np.asarray(values, dtype=float)
                                    for values in (realized, predicted, baseline))
    mse = float(np.mean((realized - predicted) ** 2))
    baseline_mse = float(np.mean((realized - baseline) ** 2))
    ranks = pd.Series(realized).rank().corr(pd.Series(predicted).rank())
    return {"return_rmse": float(np.sqrt(mse)),
            "return_mae": float(np.mean(np.abs(realized - predicted))),
            "baseline_return_rmse": float(np.sqrt(baseline_mse)),
            "return_mse_skill_score": 1 - mse / baseline_mse if baseline_mse else 0.,
            "return_rank_correlation": float(ranks) if pd.notna(ranks) else None}


def policy_predictions(policy, X):
    X = X.loc[:, policy["features"]]
    direction = policy["model"].predict_proba(X)[:, 1]
    move = (policy["movement_model"].predict_proba(X)[:, 1]
            if policy["movement_model"] is not None else np.ones(len(X)))
    # Direction is conditional for two-stage models. Joint probability matches EVENT.
    joint = move * direction
    score = (policy["model"].predict_return(X) if policy.get("family") in RETURN_FAMILIES
             else np.where(move >= policy["movement_threshold"], direction, 0.0))
    return direction, move, joint, score


def _market_dates(index):
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Session-based calibration requires datetime-indexed bars")
    local = index.tz_convert("America/New_York") if index.tz is not None else index
    return pd.Index(local.date)


def policy_window_boundaries(X, mode, min_calibration_sessions=None):
    """Choose windows using timestamps only, before inspecting any outcomes.

    Optional intraday expansion uses whole New York market dates before tuning,
    retaining at least five earlier fit dates. Class-count requirements remain
    enforced after purging and regime routing, never by borrowing test outcomes.
    A particular regime need not occur on every date in the reserved interval.
    """
    n = len(X)
    tuning_n, calibration_n = max(20, int(.15 * n)), max(20, int(.15 * n))
    cal_start, tune_start = n - tuning_n - calibration_n, n - tuning_n
    if cal_start < 30:
        raise ValueError("At least 70 development rows are required")
    if min_calibration_sessions is not None:
        if mode == "daily" or not isinstance(min_calibration_sessions, int) or min_calibration_sessions < 1:
            raise ValueError("Calibration-session minimum must be a positive integer for intraday models")
        dates = _market_dates(X.index)
        # A tuning date is reserved in full, even if the proportional cut is midday.
        tune_date = dates[tune_start]
        tune_start = int(np.flatnonzero(dates == tune_date)[0])
        earlier_dates = dates[:tune_start].unique()
        if len(earlier_dates) < min_calibration_sessions + 5:
            raise ValueError(f"Insufficient preceding sessions: need {min_calibration_sessions} calibration "
                             "dates and at least five fit dates before the tuning window")
        session_start = int(np.flatnonzero(dates == earlier_dates[-min_calibration_sessions])[0])
        cal_start = min(tune_start - calibration_n, session_start)
        if cal_start < 30:
            raise ValueError("Session-based calibration leaves fewer than 30 fit rows")
        cal_start = int(np.flatnonzero(dates == dates[cal_start])[0])
        if len(dates[:cal_start].unique()) < 5:
            raise ValueError("Session-based calibration leaves fewer than five fit dates")
    if cal_start < 30:
        raise ValueError("At least 70 development rows are required")
    return cal_start, tune_start


def fit_policy(X, actual, training_target, movement_target, returns, label_end, *,
               mode, model_params, max_features=None, family="xgb", cost_bps=10.0,
               min_calibration_sessions=None):
    """Fit the same policy for each walk-forward fold and final artifact."""
    validate_timeline(X, label_end)
    if family not in RESEARCH_FAMILIES:
        raise ValueError(f"Unknown policy family: {family}")
    cal_start, tune_start = policy_window_boundaries(X, mode, min_calibration_sessions)
    fit = purge_before(X.iloc[:cal_start], label_end, X.index[cal_start])
    cal = purge_before(X.iloc[cal_start:tune_start], label_end, X.index[tune_start])
    tune = X.iloc[tune_start:]
    calibration_window_sessions = (len(_market_dates(cal.index).unique())
        if mode != "daily" and isinstance(cal.index, pd.DatetimeIndex) else None)
    if min_calibration_sessions is not None and calibration_window_sessions < min_calibration_sessions:
        raise ValueError("Too few calibration dates after label purging")
    before_routing = {"fit": len(fit), "calibration": len(cal), "policy": len(tune)}
    regime = _fit_regime(fit, mode)
    fit = fit.loc[_regime_mask(fit, regime, mode)]
    cal = cal.loc[_regime_mask(cal, regime, mode)]
    tune = tune.loc[_regime_mask(tune, regime, mode)]
    diagnostics = {"before_routing": before_routing,
        "after_routing": {"fit": len(fit), "calibration": len(cal), "policy": len(tune)},
        "direction_classes": {}, "movement_classes": {}}
    for name, window in (("fit", fit), ("calibration", cal), ("policy", tune)):
        target = training_target if movement_target is not None else actual
        diagnostics["direction_classes"][name] = {
            str(k): int(v) for k, v in target.reindex(window.index).value_counts().items()}
        if movement_target is not None:
            diagnostics["movement_classes"][name] = {
                str(k): int(v) for k, v in movement_target.reindex(window.index).value_counts().items()}
    print(f"[POLICY SAMPLES] mode={mode} family={family} {diagnostics}")
    if min(len(fit), len(cal), len(tune)) < 5:
        raise ValueError("Too few rows after purging/regime routing")
    two_stage = movement_target is not None
    fit_y = training_target.reindex(fit.index) if two_stage else actual.reindex(fit.index)
    cal_y = training_target.reindex(cal.index) if two_stage else actual.reindex(cal.index)
    fit_labeled, cal_labeled = fit.loc[fit_y.notna()], cal.loc[cal_y.notna()]
    fit_y, cal_y = fit_y.dropna().astype(int), cal_y.dropna().astype(int)
    # Routing metadata is not part of build_intraday_features' inference schema.
    features = [column for column in X.columns if column not in ROUTING_COLUMNS]
    if family in RETURN_FAMILIES:
        # Predeclared settings, no random CV, no neutral-row removal and no
        # classification feature selector applied to the return objective.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        base = (make_pipeline(imputer, StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
                if family == "ridge_return" else make_pipeline(imputer, ExtraTreesRegressor(**EXTRA_TREES_PARAMS)))
        base.fit(fit[features], returns.reindex(fit.index))
        cal_actual = actual.reindex(cal.index).astype(int)
        if cal_actual.nunique() < 2 or min(cal_actual.value_counts()) < 5:
            raise ValueError(f"Insufficient return-event calibration evidence: {cal_actual.value_counts().to_dict()}")
        event_calibrator = make_pipeline(StandardScaler(), LogisticRegression(C=1., random_state=42))
        event_calibrator.fit(base.predict(cal[features]).reshape(-1, 1), cal_actual)
        model = CalibratedReturnForecast(base, event_calibrator)
        movement_model = None
        two_stage = False
    elif family == "constant":
        base = model = ConstantProbability(actual.reindex(fit.index).mean())
        movement_model = None
        two_stage = False
    else:
        estimator = _estimator(family, model_params, fit_y)
        # Selection uses only fit-window outcomes, never calibration or tuning.
        if family != "logistic" and max_features and max_features < len(features):
            estimator.fit(fit_labeled[features], fit_y)
            ranked = np.argsort(estimator.feature_importances_)[::-1][:max_features]
            features = [features[i] for i in ranked]
            estimator = _estimator(family, model_params, fit_y)
        base, model = _calibrate(estimator, fit_labeled[features], fit_y,
                                 cal_labeled[features], cal_y)
        movement_model = None
        if two_stage:
            move_y = movement_target.reindex(fit.index).astype(int)
            _, movement_model = _calibrate(_estimator(family, model_params, move_y),
                                           fit[features], move_y, cal[features],
                                           movement_target.reindex(cal.index).astype(int), stage="movement_gate")
    policy = {"base_model": base, "model": model, "movement_model": movement_model,
              "features": features, "regime_config": regime, "movement_threshold": .5 if two_stage else 0.0,
              "family": family, "score_kind": "expected_return" if family in RETURN_FAMILIES else "direction_probability"}
    # Jointly tune direction and movement gates on a third, independent window.
    direction, move, joint, entry_score = policy_predictions(policy, tune)
    grid = []
    thresholds = ([float(cost_bps + margin) / 10000. for margin in RETURN_MARGIN_BPS]
                  if family in RETURN_FAMILIES else np.round(np.arange(.35, .651, .01), 10))
    for movement_threshold in ((.35, .5, .65) if two_stage else (0.0,)):
        for threshold in thresholds:
            signal = (entry_score >= threshold if family in RETURN_FAMILIES
                      else (move >= movement_threshold) & (direction >= threshold))
            metrics = independent_trade_metrics(actual.reindex(tune.index), joint,
                                                 returns.reindex(tune.index), signal,
                                                 tune.index, label_end, cost_bps)
            eligible = metrics["trade_count"] >= 3 and metrics["net_return"] > 0 and metrics["max_drawdown"] >= -.20
            grid.append({"threshold": float(threshold), "movement_threshold": movement_threshold,
                         "eligible": eligible, "score": metrics["net_return"] + .25 * metrics["max_drawdown"],
                         "metrics": metrics})
    best = max([row for row in grid if row["eligible"]] or grid,
               key=lambda row: (row["score"], row["threshold"], row["movement_threshold"]))
    policy.update(decision_threshold=best["threshold"], movement_threshold=best["movement_threshold"],
                  baseline_probability=float(actual.reindex(fit.index).mean()),
                  baseline_return=float(returns.reindex(fit.index).mean()),
                  threshold_optimization={"best_threshold": best["threshold"], "best_score": best["score"],
                      "eligible": best["eligible"], "metric": ("cost_aware_expected_return_policy_window"
                          if family in RETURN_FAMILIES else "cost_aware_independent_policy_window"),
                      "selected_metrics": best["metrics"], "grid": grid},
                  split_metadata={"sample_diagnostics": diagnostics, "train_samples": len(fit), "calibration_samples": len(cal),
                      "policy_samples": len(tune), "windows_overlap": False,
                      "fit_end": str(fit.index[-1]), "fit_label_end": str(label_end.reindex(fit.index).max()),
                      "calibration_start": str(cal.index[0]), "calibration_end": str(cal.index[-1]),
                      "calibration_label_end": str(label_end.reindex(cal.index).max()),
                      "requested_calibration_sessions": min_calibration_sessions,
                      "calibration_window_session_count": calibration_window_sessions,
                      "calibration_session_count": (len(_market_dates(cal.index).unique())
                          if mode != "daily" and isinstance(cal.index, pd.DatetimeIndex) else None),
                      "direction_calibration_classes": {str(k): int(v) for k, v in cal_y.value_counts().items()},
                      "movement_calibration_classes": ({str(k): int(v) for k, v in
                          movement_target.reindex(cal.index).value_counts().items()} if two_stage else None),
                      "policy_start": str(tune.index[0]), "policy_end": str(tune.index[-1])})
    return policy


def threshold_entry_signals(scores, thresholds, *, threshold_eligible=None,
                            require_qualified_threshold=False):
    """Apply an opt-in research guard without changing forecasts or thresholds.

    Qualification is determined on the preceding tuning window. Missing or
    malformed eligibility refuses entries when the guard is enabled.
    """
    scores = np.asarray(scores, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    if scores.ndim != 1 or (thresholds.ndim != 0 and thresholds.shape != scores.shape):
        raise ValueError("Thresholds must be scalar or align with one-dimensional decision scores")
    signal = scores >= thresholds
    if require_qualified_threshold:
        eligible = np.asarray(threshold_eligible, dtype=object)
        if eligible.ndim == 0:
            eligible = np.full(scores.shape, eligible.item(), dtype=object)
        if eligible.shape != scores.shape:
            raise ValueError("Threshold eligibility must align with decision scores")
        valid = np.array([isinstance(v, (bool, np.bool_)) and bool(v)
                          for v in eligible.flat], dtype=bool).reshape(scores.shape)
        signal = signal & valid
    return signal


def score_policy(policy, X, actual, returns, label_end, mode, cost_bps=10.0, *,
                 require_qualified_threshold=False):
    routed = X.loc[_regime_mask(X, policy["regime_config"], mode)]
    if routed.empty:
        raise ValueError("No evaluation rows for this regime")
    # Consider an entry at every available bar; only an actual open position
    # blocks a later signal. Do not stride first and discard valid opportunities.
    index = routed.index
    scored = routed.loc[index]
    direction, movement, joint, score = policy_predictions(policy, scored)
    eligible = policy.get("threshold_optimization", {}).get("eligible")
    signal = threshold_entry_signals(score, policy["decision_threshold"],
                                    threshold_eligible=eligible,
                                    require_qualified_threshold=require_qualified_threshold)
    metrics = independent_trade_metrics(actual.reindex(index), joint, returns.reindex(index),
                                         signal, index, label_end, cost_bps)
    records = [{"timestamp": str(t), "label_end": str(label_end.loc[t]),
                "actual": int(actual.loc[t]), "probability": float(s),
                "decision_score": float(s), "score_kind": policy.get("score_kind", "direction_probability"),
                "calibration_probability": float(p), "direction_probability": float(d),
                "movement_probability": float(m), "movement_threshold": policy["movement_threshold"],
                "forward_return": float(returns.loc[t]), "threshold": policy["decision_threshold"],
                "entry_signal": bool(take), "qualification_required": require_qualified_threshold}
               for t, s, p, d, m, take in zip(index, score, joint, direction, movement, signal)]
    if policy.get("family") in RETURN_FAMILIES:
        metrics.update(return_forecast_metrics(returns.reindex(index), score,
                                               np.full(len(index), policy["baseline_return"])))
        for record, forecast in zip(records, score):
            record.update(expected_return=float(forecast), baseline_return=policy["baseline_return"])
    return metrics, records


def evaluate_policies(X, actual, returns, label_end, *, model_params, mode,
                      training_target=None, movement_target=None, max_features=None,
                      n_splits=4, gap_bars=1, holding_period_bars=1, cost_bps=10.0,
                      families=("xgb",), min_calibration_sessions=None, require_qualified_threshold=False):
    from predictive_model.model_evaluation import walk_forward_splits
    validate_timeline(X, label_end)
    if training_target is None:
        training_target = actual
    gap = max(gap_bars, holding_period_bars)
    folds = walk_forward_splits(len(X), n_splits, gap)
    evaluations = {}
    for family in families:
        summaries, records, policies = [], [], []
        for fold in folds:
            test = X.iloc[fold["test_start"]:fold["test_end"]]
            development = purge_before(X.iloc[:fold["train_end"]], label_end, test.index[0])
            print(f"[POLICY FOLD] mode={mode} family={family} fold={fold['fold']} "
                  f"development={len(development)} test={len(test)} "
                  f"test_start={test.index[0]} test_end={test.index[-1]}")
            policy = fit_policy(development, actual, training_target, movement_target,
                                returns, label_end.reindex(development.index), mode=mode,
                                model_params=model_params, max_features=max_features,
                                family=family, cost_bps=cost_bps,
                                min_calibration_sessions=min_calibration_sessions)
            # Base-rate baseline is estimated on this fold's fit window only.
            prior = policy["baseline_probability"]
            metrics, fold_records = score_policy(policy, test, actual, returns, label_end, mode, cost_bps,
                                                require_qualified_threshold=require_qualified_threshold)
            for record in fold_records:
                record.update(fold=fold["fold"], baseline_probability=prior)
            summaries.append({**fold, **policy["split_metadata"], "metrics": metrics,
                              "feature_count": len(policy["features"]), "features": policy["features"],
                              "regime_config": policy["regime_config"],
                              "test_rows_all_market_bars": len(test),
                              "test_rows_non_overlapping": len(non_overlapping_index(test.index, label_end)),
                              "threshold_eligible": policy["threshold_optimization"]["eligible"],
                              "decision_threshold": policy["decision_threshold"],
                              "movement_threshold": policy["movement_threshold"]})
            records.extend(fold_records)
            policies.append(policy)
        frame = pd.DataFrame(records)
        timestamps = {str(timestamp): timestamp for timestamp in X.index}
        index = pd.Index([timestamps[t] for t in frame.timestamp])
        aggregate = independent_trade_metrics(frame.actual, frame.calibration_probability,
                                              frame.forward_return, frame.entry_signal,
                                              index, label_end, cost_bps)
        baseline_brier = float(brier_score_loss(frame.actual, frame.baseline_probability))
        aggregate.update(baseline_brier_score=baseline_brier,
                         half_probability_brier_score=.25,
                         brier_skill_score=1 - aggregate["brier_score"] / baseline_brier if baseline_brier else 0.0)
        if family in RETURN_FAMILIES:
            aggregate.update(return_forecast_metrics(frame.forward_return, frame.expected_return, frame.baseline_return))
        for record, taken in zip(records, executed_entries(frame.entry_signal.to_numpy(dtype=bool), index, label_end)):
            record["entry_executed"] = bool(taken)
        evaluations[family] = {"version": POLICY_VERSION, "mode": mode, "method": "purged_fit_calibrate_tune_walk_forward",
            "target_event": EVENT, "family": family, "score_kind": policies[-1]["score_kind"],
            "execution_scope": "fixed_horizon_close_to_close_research",
            "portfolio_replay_required": True, "n_splits": len(folds), "gap_bars": gap,
            "cost_bps": cost_bps, "holding_period_bars": holding_period_bars,
            "require_qualified_threshold": require_qualified_threshold,
            "min_calibration_sessions": min_calibration_sessions,
            "fold_local_feature_selection": True, "fold_local_regime_fit": True,
            "aggregate": aggregate, "folds": summaries, "predictions": records,
            "decision_threshold": policies[-1]["decision_threshold"],
            "threshold_optimization": policies[-1]["threshold_optimization"]}
    return evaluations


def prepare_binary_problem(df, symbol, mode, use_two_stage, benchmark_df=None):
    """Build features and labels once for identical research candidate inputs."""
    from predictive_model.features import _clean_columns, build_daily_features, build_intraday_features
    from predictive_model.model_xgb import (_add_intraday_regime_cols,
        _build_thresholded_binary_target, _clean_feature_dataframe, INTRADAY_TARGET_OVERRIDES)
    if mode not in ("daily", "intraday", "intraday_mr", "intraday_mom"):
        raise ValueError(f"Unsupported model mode: {mode}")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("Input bars must have a sorted, unique chronological index")
    if len(df) < 150:
        raise ValueError("At least 150 input bars are required")
    if symbol.upper() == "SPY" and mode == "intraday_mr":
        use_two_stage = True
    horizon = 1 if mode == "daily" or not use_two_stage else 4
    min_move = INTRADAY_TARGET_OVERRIDES.get((symbol.upper(), mode), {}).get(
        "min_move", .002 if mode == "daily" or use_two_stage else .0008)
    # Targets/endpoints come from unfiltered bars, not feature or regime rows.
    targets = _build_thresholded_binary_target(_clean_columns(df), mode, use_two_stage, min_move)
    if mode == "daily":
        features = build_daily_features(df, benchmark_df=benchmark_df)
    else:
        features = build_intraday_features(df, benchmark_df=benchmark_df,
                                            diagnostic_label=f"{symbol}/{mode}")
        if mode in ("intraday_mr", "intraday_mom"):
            features = _add_intraday_regime_cols(features)
    excluded = {"Close", "Open", "High", "Low", "Volume", "target", "forward_return",
                "evaluation_target", "movement_target", "label_end"}
    X = _clean_feature_dataframe(features.drop(columns=list(excluded), errors="ignore"), drop_all_nan=False)
    X = X.replace([np.inf, -np.inf], np.nan)
    valid = targets.reindex(X.index).forward_return.notna()
    X = X.loc[valid]
    labels = targets.reindex(X.index)
    actual = labels.evaluation_target.astype(int)
    movement = labels.movement_target.astype(int) if use_two_stage else None
    direction = labels.target if use_two_stage else actual
    ends, returns = labels.label_end, labels.forward_return
    validate_timeline(X, ends)
    return {"X": X, "actual": actual, "direction": direction, "movement": movement,
            "label_end": ends, "returns": returns, "horizon_bars": horizon,
            "min_move": min_move, "use_two_stage": use_two_stage}


def production_model_params(mode):
    from config import MODEL_TRAIN_N_JOBS
    return {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
            "subsample": .8, "colsample_bytree": .8, "max_depth": 6,
            "min_child_weight": 3, "gamma": .1, "reg_alpha": .05, "reg_lambda": 1.,
            "random_state": 42, "n_jobs": MODEL_TRAIN_N_JOBS,
            "n_estimators": 400 if mode == "daily" else 500,
            "learning_rate": .04 if mode == "daily" else .035}


def train_binary_artifact(df, symbol, mode, use_two_stage, benchmark_df=None,
                          families=FAMILIES, min_calibration_sessions=None):
    """Build a reviewable challenger in memory; never save/promote it here."""
    from config import (MODEL_EVAL_TRANSACTION_COST_BPS, MODEL_EVAL_WALK_FORWARD_FOLDS,
                        MODEL_EVAL_GAP_BARS)
    problem = prepare_binary_problem(df, symbol, mode, use_two_stage, benchmark_df)
    X, actual = problem["X"], problem["actual"]
    direction, movement = problem["direction"], problem["movement"]
    ends, returns = problem["label_end"], problem["returns"]
    horizon, min_move = problem["horizon_bars"], problem["min_move"]
    use_two_stage = problem["use_two_stage"]
    holdout_start = int(.80 * len(X))
    test = X.iloc[holdout_start:]
    development = purge_before(X.iloc[:holdout_start], ends, test.index[0])
    # Schema comes from the feature builder, not availability in later folds.
    # XGBoost and the fold-fitted logistic imputer both support missing columns.
    columns = list(development.columns)
    X, development, test = X[columns], development[columns], test[columns]
    params = production_model_params(mode)
    cost = MODEL_EVAL_TRANSACTION_COST_BPS
    evaluations = evaluate_policies(development, actual, returns, ends.reindex(development.index),
        model_params=params, mode=mode, training_target=direction, movement_target=movement,
        max_features=min(30, len(columns)), n_splits=MODEL_EVAL_WALK_FORWARD_FOLDS,
        gap_bars=MODEL_EVAL_GAP_BARS, holding_period_bars=horizon, cost_bps=cost, families=families,
        min_calibration_sessions=min_calibration_sessions)
    # Evaluate all declared candidates on the untouched outer holdout. Its
    # outcomes never choose the family, features, calibration or thresholds.
    holdout_comparisons = {}
    final_policies = {}
    holdout_records = {}
    for family in families:
        fitted = fit_policy(development, actual, direction, movement, returns,
                            ends.reindex(development.index), mode=mode, model_params=params,
                            max_features=min(30, len(columns)), cost_bps=cost, family=family,
                            min_calibration_sessions=min_calibration_sessions)
        final_policies[family] = fitted
        scored_metrics, scored_records = score_policy(fitted, test, actual, returns, ends, mode, cost)
        truth = np.array([r["actual"] for r in scored_records])
        base_brier = float(brier_score_loss(truth, np.full(len(truth), fitted["baseline_probability"])))
        scored_metrics.update(baseline_brier_score=base_brier,
                             brier_skill_score=1 - scored_metrics["brier_score"] / base_brier if base_brier else 0.)
        holdout_comparisons[family] = scored_metrics
        holdout_records[family] = scored_records
    # Comparisons never silently select/promote a winner.
    policy = final_policies["xgb"]
    metrics, records = holdout_comparisons["xgb"], holdout_records["xgb"]
    probability = np.array([r["calibration_probability"] for r in records])
    outcomes = np.array([r["actual"] for r in records])
    baseline_brier = float(brier_score_loss(outcomes, np.full(len(outcomes), policy["baseline_probability"])))
    metrics.update(calibration_error=float(abs(probability.mean() - outcomes.mean())),
                   baseline_brier_score=baseline_brier,
                   brier_skill_score=1 - metrics["brier_score"] / baseline_brier if baseline_brier else 0.,
                   decision_threshold=policy["decision_threshold"],
                   threshold_metric=policy["threshold_optimization"]["metric"],
                   num_features=len(policy["features"]), num_classes=2)
    extended = {}
    if mode != "daily":
        wf_records = evaluations["xgb"]["predictions"]
        sessions = intraday_session_types(pd.DatetimeIndex(pd.to_datetime([r["timestamp"] for r in wf_records])))
        for session in ("premarket", "after_hours"):
            selected = [r for r, keep in zip(wf_records, sessions.eq(session)) if keep]
            extended[session] = {"samples": len(selected), "brier_score": float(brier_score_loss(
                [r["actual"] for r in selected], [r["calibration_probability"] for r in selected])) if selected else None}
    metrics["extended_hours_oof"] = extended
    schema = {"features": policy["features"], "feature_count": len(policy["features"])}
    threshold = policy["decision_threshold"]
    importance = getattr(policy["base_model"], "feature_importances_", np.zeros(len(policy["features"])))
    top = sorted(zip(policy["features"], importance), key=lambda pair: pair[1], reverse=True)
    split = {**policy["split_metadata"], "test_samples": len(records),
             "test_start": str(test.index[0]), "development_label_end": str(ends.reindex(development.index).max()),
             "label_end_purged": True}
    metrics.update({k: split[k] for k in ("train_samples", "calibration_samples", "test_samples")})
    training_sessions = (intraday_session_types(development.loc[:pd.Timestamp(split["fit_end"])].index)
                         if mode != "daily" else pd.Series(dtype=str))
    extended_training = {s: int(training_sessions.eq(s).sum()) for s in ("premarket", "after_hours")}
    extended_ready = (all(extended_training[s] >= 40 and extended.get(s, {}).get("samples", 0) >= 20
                          for s in extended_training)
                      and (policy["regime_config"] is None or policy["regime_config"].get("extended_hours_supported", False)))
    return {**policy, "symbol": symbol.upper(), "mode": mode, "num_classes": 2,
            "target_type": "two_stage" if use_two_stage else "binary", "target_event": EVENT,
            "min_move": min_move, "policy_version": POLICY_VERSION,
            "target_horizon_bars": horizon,
            "target_horizon": "next_trading_session" if mode == "daily" else f"{15 * horizon}min",
            "trained_at": datetime.now(timezone.utc).isoformat(), "calibrated": True,
            "feature_schema": schema, "full_feature_schema": {
                "features": [c for c in columns if c not in ROUTING_COLUMNS],
                "feature_count": len([c for c in columns if c not in ROUTING_COLUMNS])},
            "selected_feature_metadata": {"method": "fit_only_gain", "max_features": 30},
            "feature_importance": {"top_features": [name for name, _ in top]},
            "metrics": metrics, "split_metadata": split,
            "artifact_decision_threshold": threshold,
            "walk_forward_decision_threshold": evaluations["xgb"]["decision_threshold"],
            "walk_forward_evaluation": evaluations["xgb"],
            "model_comparisons": {name: evaluation for name, evaluation in evaluations.items() if name != "xgb"},
            "holdout_comparisons": holdout_comparisons,
            "holdout_evaluation": {"target_event": EVENT, "execution_scope": "fixed_horizon_close_to_close_research",
                                   "metrics": metrics, "predictions": records},
            "extended_hours_trained": extended_ready,
            "extended_hours_training_rows": extended_training,
            "class_weighted": True}
