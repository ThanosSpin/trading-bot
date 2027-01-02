"""Calendar-purged pooled fits, calibrated and evaluated on the fixed five symbols."""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss

from predictive_model.model_evaluation import (
    EVALUATION_VERSION,
    _fit_estimator,
    _metrics_from_signals,
    evaluation_sample_positions,
    optimize_cost_aware_threshold,
    promotion_decision,
)
from train_model.pooled_research_data import EVALUATION_SYMBOLS

MODEL_PARAMS = dict(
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
    eval_metric="logloss",
)


def validate_panel(panel, features, training_symbols):
    required = set(features) | {
        "timestamp",
        "symbol",
        "actual",
        "forward_return",
        "label_end",
        "session",
        "regime_momentum",
        "regime_volatility",
    }
    if not required.issubset(panel.columns):
        raise ValueError(
            f"Missing panel columns: {sorted(required-set(panel.columns))}"
        )
    for column in ("timestamp", "label_end"):
        if not isinstance(panel[column].dtype, pd.DatetimeTZDtype):
            raise ValueError("Panel boundaries must be timezone aware")
    if panel.duplicated(["timestamp", "symbol"]).any():
        raise ValueError("Duplicate symbol/timestamp panel keys")
    if not panel.label_end.gt(panel.timestamp).all():
        raise ValueError("Labels must end strictly after feature availability")
    if set(training_symbols) - set(panel.symbol):
        raise ValueError("Requested training symbols are missing from the panel")
    if not set(EVALUATION_SYMBOLS).issubset(training_symbols):
        raise ValueError(
            "Training cohort must contain the fixed five evaluation symbols"
        )
    if (
        not np.isfinite(
            panel[
                features
                + ["actual", "forward_return", "regime_momentum", "regime_volatility"]
            ]
        )
        .all()
        .all()
    ):
        raise ValueError("Prepared panel contains nonfinite features or targets")
    if not panel.actual.isin([0, 1]).all():
        raise ValueError("Only binary targets are supported")


def calendar_plan(panel, n_splits=4, holdout_fraction=0.2):
    if not 0.1 <= holdout_fraction < 0.4 or n_splits < 3:
        raise ValueError("Use at least three folds and a 10%-40% final holdout")
    common = None
    for symbol in EVALUATION_SYMBOLS:
        index = pd.DatetimeIndex(
            panel.loc[panel.symbol.eq(symbol), "timestamp"]
        ).sort_values()
        common = index if common is None else common.intersection(index)
    if common is None or len(common) < 240:
        raise ValueError("Need at least 240 common five-symbol timestamps")
    holdout_start = common[int(len(common) * (1 - holdout_fraction))]
    dev = common[common < holdout_start]
    # A threshold-only routing prefix is never used to fit model/calibration.
    route_end = dev[max(20, int(len(dev) * 0.1))]
    initial = int(len(dev) * 0.5)
    endpoints = np.linspace(initial, len(dev), n_splits + 1, dtype=int)
    folds = []
    for i, (start, end) in enumerate(zip(endpoints[:-1], endpoints[1:]), 1):
        prior = dev[(dev >= route_end) & (dev < dev[start])]
        if len(prior) < 80:
            raise ValueError("Insufficient training calendar after routing prefix")
        cal_start = prior[int(len(prior) * 0.6)]
        threshold_start = prior[int(len(prior) * 0.8)]
        folds.append(
            dict(
                fold=i,
                fit_start=route_end,
                calibration_start=cal_start,
                threshold_start=threshold_start,
                test_start=dev[start],
                test_end=dev[end] if end < len(dev) else holdout_start,
            )
        )
    return dict(
        routing_end=route_end,
        holdout_start=holdout_start,
        folds=folds,
        common_timestamps=len(common),
        development_timestamps=len(dev),
    )


def regime_thresholds(panel, plan):
    prefix = panel.loc[
        panel.symbol.isin(EVALUATION_SYMBOLS)
        & panel.timestamp.lt(plan["routing_end"])
        & panel.label_end.lt(plan["routing_end"])
    ]
    thresholds = {}
    for session, rows in prefix.groupby("session"):
        if len(rows) < 20:
            continue
        thresholds[session] = dict(
            momentum=float(rows.regime_momentum.quantile(0.6)),
            volatility=float(rows.regime_volatility.quantile(0.6)),
        )
    return thresholds


def select_regime(panel, mode, thresholds):
    if mode == "daily":
        return panel.copy()
    if mode not in ("intraday_mr", "intraday_mom"):
        raise ValueError("Unknown pooled mode")
    selected = pd.Series(False, index=panel.index)
    for session, limits in thresholds.items():
        active = panel.session.eq(session)
        mom = panel.regime_momentum.ge(limits["momentum"]) | panel.regime_volatility.ge(
            limits["volatility"]
        )
        selected |= active & (mom if mode == "intraday_mom" else ~mom)
    return panel.loc[selected].copy()


def sample_symbols(frame, mode):
    parts = []
    for _, rows in frame.groupby("symbol", sort=True):
        rows = rows.sort_values("timestamp")
        positions = evaluation_sample_positions(
            pd.DatetimeIndex(rows.timestamp), 1 if mode == "daily" else 4, mode
        )
        parts.append(rows.iloc[positions])
    if not parts:
        return frame.iloc[0:0].copy()
    return pd.concat(parts).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def make_windows(panel, fold, training_symbols, evaluation_symbols=EVALUATION_SYMBOLS):
    """Purge by label endpoint, across every symbol, at every boundary."""
    train = panel.symbol.isin(training_symbols)
    target = panel.symbol.isin(evaluation_symbols)
    fit = panel.loc[
        train
        & panel.timestamp.ge(fold["fit_start"])
        & panel.timestamp.lt(fold["calibration_start"])
        & panel.label_end.lt(fold["calibration_start"])
    ]
    cal = panel.loc[
        target
        & panel.timestamp.ge(fold["calibration_start"])
        & panel.timestamp.lt(fold["threshold_start"])
        & panel.label_end.lt(fold["threshold_start"])
    ]
    threshold = panel.loc[
        target
        & panel.timestamp.ge(fold["threshold_start"])
        & panel.timestamp.lt(fold["test_start"])
        & panel.label_end.lt(fold["test_start"])
    ]
    test = panel.loc[
        target
        & panel.timestamp.ge(fold["test_start"])
        & panel.timestamp.lt(fold["test_end"])
        & panel.label_end.lt(fold["test_end"])
    ]
    return [
        rows.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        for rows in (fit, cal, threshold, test)
    ]


def score(frame, cost_bps, mode):
    frame = frame.sort_values(["fold", "timestamp"]).copy()
    accounting = "held_position" if mode == "daily" else "independent_horizons"
    metrics = _metrics_from_signals(
        frame,
        frame.probability.to_numpy() >= frame.threshold.to_numpy(),
        cost_bps,
        252 if mode == "daily" else 252 * 26 // 4,
        accounting,
    )
    baseline = float(brier_score_loss(frame.actual, frame.baseline_probability))
    metrics["baseline_brier_score"] = baseline
    metrics["brier_skill_score"] = (
        1 - metrics["brier_score"] / baseline
        if baseline > 0 and metrics["brier_score"] is not None
        else None
    )
    return metrics


def evaluate_pooled(
    panel, features, mode, training_symbols, family, plan, cost_bps=10.0, params=None
):
    validate_panel(panel, features, training_symbols)
    thresholds = regime_thresholds(panel, plan) if mode != "daily" else {}
    selected = select_regime(panel, mode, thresholds)
    predictions, summaries = [], []
    for fold in plan["folds"]:
        fit, cal, threshold, test = make_windows(selected, fold, training_symbols)
        cal = sample_symbols(cal, mode)
        if (
            fit.actual.nunique() != 2
            or cal.actual.nunique() != 2
            or len(fit) < 50
            or len(cal) < 20
        ):
            raise ValueError(
                f"Fold {fold['fold']} lacks sufficient fit/calibration rows or classes"
            )
        missing_fit = set(training_symbols) - set(fit.symbol)
        if missing_fit:
            raise ValueError(
                f"Fold {fold['fold']} has no fit rows for {sorted(missing_fit)}"
            )
        classifier = _fit_estimator(
            family,
            params or MODEL_PARAMS,
            fit[features],
            fit.actual,
            cal[features],
            cal.actual,
        )
        calibrated = CalibratedClassifierCV(
            FrozenEstimator(classifier), method="sigmoid", ensemble=False, n_jobs=1
        )
        calibrated.fit(cal[features], cal.actual)
        threshold = sample_symbols(threshold, mode)
        test = sample_symbols(test, mode)
        if test.empty or threshold.empty:
            raise ValueError(
                f"Fold {fold['fold']} has empty threshold/evaluation windows"
            )
        threshold["probability"] = calibrated.predict_proba(threshold[features])[:, 1]
        test["probability"] = calibrated.predict_proba(test[features])[:, 1]
        test["calibration_probability"] = test.probability
        fold_symbols = {}
        for symbol in EVALUATION_SYMBOLS:
            calibration = threshold.loc[threshold.symbol.eq(symbol)]
            scored = test.loc[test.symbol.eq(symbol)].copy()
            baseline = fit.loc[fit.symbol.eq(symbol), "actual"]
            if calibration.empty or scored.empty or baseline.empty:
                raise ValueError(
                    f"Fold {fold['fold']} has no {symbol} threshold/test/baseline rows"
                )
            choice = optimize_cost_aware_threshold(
                calibration.actual.to_numpy(),
                calibration.probability.to_numpy(),
                calibration.forward_return.to_numpy(),
                cost_bps=cost_bps,
                periods_per_year=252 if mode == "daily" else 252 * 26 // 4,
                minimum_trades=3 if mode == "daily" else 5,
                trade_accounting=(
                    "held_position" if mode == "daily" else "independent_horizons"
                ),
            )
            scored["threshold"] = choice["best_threshold"]
            scored["threshold_eligible"] = bool(choice["eligible"])
            scored["trade_enabled"] = bool(choice["eligible"])
            scored["baseline_probability"] = float(baseline.mean())
            scored["fold"] = fold["fold"]
            scored["movement_probability"] = 1.0
            scored["movement_threshold"] = 0.0
            predictions.append(scored)
            fold_symbols[symbol] = dict(
                threshold=choice["best_threshold"],
                eligible=choice["eligible"],
                samples=len(scored),
            )
        summaries.append(
            {
                **fold,
                "fit_rows": len(fit),
                "fitted_estimator_settings": classifier.get_params(),
                "calibration_rows": len(cal),
                "fit_symbols": fit.groupby("symbol").size().to_dict(),
                "fit_label_end_max": str(fit.label_end.max()),
                "cal_label_end_max": str(cal.label_end.max()),
                "threshold_label_end_max": str(threshold.label_end.max()),
                "symbols": fold_symbols,
            }
        )
    all_rows = pd.concat(predictions, ignore_index=True)
    output = {}
    for symbol, rows in all_rows.groupby("symbol"):
        keep = [
            "timestamp",
            "symbol",
            "actual",
            "probability",
            "calibration_probability",
            "baseline_probability",
            "movement_probability",
            "movement_threshold",
            "forward_return",
            "threshold",
            "threshold_eligible",
            "trade_enabled",
            "fold",
        ]
        evaluation = dict(
            version=EVALUATION_VERSION,
            mode=mode,
            n_splits=len(summaries),
            gap_bars=1 if mode == "daily" else 4,
            cost_bps=cost_bps,
            holding_period_bars=1 if mode == "daily" else 4,
            trade_accounting=(
                "held_position" if mode == "daily" else "independent_horizons"
            ),
            aggregate=score(rows, cost_bps, mode),
            predictions=rows[keep].to_dict("records"),
        )
        assessment = promotion_decision(
            {"mode": mode, "walk_forward_evaluation": evaluation}, None
        )
        output[symbol] = dict(evaluation=evaluation, assessment=assessment)
    # Never compound simultaneous symbols as if they were sequential trades.
    # This is an equal-symbol descriptive average, not portfolio return or PnL.
    macro = {
        name: float(
            np.mean(
                [
                    item["evaluation"]["aggregate"][name]
                    for item in output.values()
                    if item["evaluation"]["aggregate"].get(name) is not None
                ]
            )
        )
        for name in ("net_return", "brier_score", "baseline_brier_score")
        if any(
            item["evaluation"]["aggregate"].get(name) is not None
            for item in output.values()
        )
    }
    return dict(
        family=family,
        mode=mode,
        training_symbols=list(training_symbols),
        evaluation_symbols=list(EVALUATION_SYMBOLS),
        regime_thresholds=thresholds,
        model_params=params or MODEL_PARAMS,
        folds=summaries,
        per_symbol=output,
        macro_equal_symbol=macro,
        portfolio_simulation=False,
    )
