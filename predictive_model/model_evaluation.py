"""Leakage-aware model evaluation and champion/challenger promotion gates."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss
from xgboost import XGBClassifier


EVALUATION_VERSION = 11
ABSTAIN_THRESHOLD = 1.01
DEFAULT_COST_BPS = 10.0
SUPPORTED_ESTIMATORS = ("xgboost", "logistic", "catboost", "ridge", "random_forest")


def _finite(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def walk_forward_splits(
    n_samples: int,
    n_splits: int = 4,
    gap_bars: int = 1,
    min_train_fraction: float = 0.50,
) -> List[Dict[str, int]]:
    """Create expanding-window folds with an embargo before every test window."""
    if n_samples < 120:
        raise ValueError(f"walk-forward evaluation requires at least 120 rows; got {n_samples}")
    if n_splits < 2:
        raise ValueError("walk-forward evaluation requires at least two folds")
    if gap_bars < 1:
        raise ValueError("gap_bars must be at least one")

    initial_train = max(80, int(n_samples * min_train_fraction))
    available = n_samples - initial_train - gap_bars
    test_size = available // n_splits
    if test_size < 15:
        raise ValueError(
            f"walk-forward test windows are too small: {test_size} rows per fold"
        )

    folds = []
    for fold_number in range(n_splits):
        train_end = initial_train + fold_number * test_size
        test_start = train_end + gap_bars
        test_end = n_samples if fold_number == n_splits - 1 else test_start + test_size
        if test_end - test_start < 15:
            continue
        folds.append(
            {
                "fold": fold_number + 1,
                "train_start": 0,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "gap_bars": gap_bars,
            }
        )
    if len(folds) < 2:
        raise ValueError("fewer than two usable walk-forward folds")
    return folds


def cost_aware_metrics(
    actual: np.ndarray,
    probability: np.ndarray,
    forward_returns: np.ndarray,
    threshold: float,
    cost_bps: float = DEFAULT_COST_BPS,
    periods_per_year: int = 252,
    group_ids: Optional[np.ndarray] = None,
    trade_accounting: str = "held_position",
) -> dict:
    """Score explicit round-trip costs under the declared simulation contract."""
    actual = np.asarray(actual, dtype=int)
    probability = np.asarray(probability, dtype=float)
    forward_returns = np.asarray(forward_returns, dtype=float)
    if not (len(actual) == len(probability) == len(forward_returns)):
        raise ValueError("evaluation arrays must have identical lengths")
    if len(actual) == 0:
        raise ValueError("cannot evaluate an empty prediction set")

    if group_ids is None:
        group_ids = np.zeros(len(actual), dtype=int)
    else:
        group_ids = np.asarray(group_ids)
        if len(group_ids) != len(actual):
            raise ValueError("group_ids must match the evaluation arrays")

    signal = probability >= float(threshold)
    per_trade_cost = float(cost_bps) / 10000.0
    previous_signal = np.r_[False, signal[:-1]]
    group_changed = np.r_[True, group_ids[1:] != group_ids[:-1]]
    if trade_accounting not in {"held_position", "independent_horizons"}:
        raise ValueError(f"Unknown trade accounting: {trade_accounting}")
    entries = (
        signal.copy()
        if trade_accounting == "independent_horizons"
        else signal & (~previous_signal | group_changed)
    )

    # Independent non-overlapping targets each open/close their own trade.
    # Preserve the older held-position contract for explicit legacy callers.
    strategy_returns = np.where(signal, forward_returns, 0.0)
    strategy_returns[entries] -= per_trade_cost

    trade_returns = []
    for start in np.flatnonzero(entries):
        end = start + 1
        while (
            trade_accounting == "held_position"
            and end < len(signal)
            and signal[end]
            and group_ids[end] == group_ids[start]
        ):
            end += 1
        trade_returns.append(float(np.prod(1.0 + strategy_returns[start:end]) - 1.0))
    trade_returns = np.asarray(trade_returns, dtype=float)
    equity = np.cumprod(1.0 + strategy_returns)
    running_max = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / running_max - 1.0
    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns <= 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else (10.0 if gross_profit > 0 else 0.0)
    )
    std = float(np.std(strategy_returns, ddof=1)) if len(strategy_returns) > 1 else 0.0
    sharpe = (
        float(np.mean(strategy_returns) / std * np.sqrt(periods_per_year))
        if std > 0
        else 0.0
    )

    return {
        "trade_accounting": trade_accounting,
        "samples": int(len(actual)),
        "accuracy": float(accuracy_score(actual, signal.astype(int))),
        "brier_score": (
            float(brier_score_loss(actual, probability))
            if len(np.unique(actual)) >= 2
            else None
        ),
        "logloss": (
            float(log_loss(actual, probability, labels=[0, 1]))
            if len(np.unique(actual)) >= 2
            else None
        ),
        "threshold": float(threshold),
        "cost_bps": float(cost_bps),
        "trade_count": int(entries.sum()),
        "bars_in_market": int(signal.sum()),
        "win_rate": float(np.mean(trade_returns > 0)) if len(trade_returns) else 0.0,
        "average_net_trade_return": float(np.mean(trade_returns)) if len(trade_returns) else 0.0,
        "net_return": float(equity[-1] - 1.0),
        "profit_factor": float(min(profit_factor, 10.0)),
        "sharpe": sharpe,
        "max_drawdown": float(np.min(drawdown)) if len(drawdown) else 0.0,
    }


def _best_threshold(actual: pd.Series, probability: np.ndarray) -> float:
    best_threshold = 0.50
    best_score = -1.0
    for threshold in np.arange(0.35, 0.651, 0.01):
        score = f1_score(actual, probability >= threshold, zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def optimize_cost_aware_threshold(
    actual: np.ndarray,
    probability: np.ndarray,
    forward_returns: np.ndarray,
    *,
    cost_bps: float = DEFAULT_COST_BPS,
    periods_per_year: int = 252,
    group_ids: Optional[np.ndarray] = None,
    minimum_trades: int = 8,
    min_threshold: float = 0.35,
    max_threshold: float = 0.65,
    step: float = 0.01,
    trade_accounting: str = "held_position",
) -> dict:
    """Select an economically useful threshold from out-of-fold returns."""
    grid = []
    for raw_threshold in np.arange(
        min_threshold, max_threshold + 1e-9, step
    ):
        threshold = float(round(raw_threshold, 10))
        metrics = cost_aware_metrics(
            actual,
            probability,
            forward_returns,
            threshold=threshold,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
            group_ids=group_ids,
            trade_accounting=trade_accounting,
        )
        eligible = (
            metrics["trade_count"] >= int(minimum_trades)
            and metrics["net_return"] > 0.0
            and metrics["profit_factor"] >= 1.0
            and metrics["max_drawdown"] >= -0.20
        )
        # Net return is primary; this penalty rejects small gains bought with
        # materially larger drawdowns.
        score = float(metrics["net_return"] + 0.25 * metrics["max_drawdown"])
        grid.append(
            {
                "threshold": threshold,
                "score": score,
                "eligible": bool(eligible),
                **metrics,
            }
        )

    eligible_rows = [row for row in grid if row["eligible"]]
    # Unsupported attempts are retained for diagnosis, never enabled for trade.
    attempted = max(grid, key=lambda row: (row["score"], row["threshold"]))
    best = (
        max(eligible_rows, key=lambda row: (row["score"], row["threshold"]))
        if eligible_rows
        else None
    )
    threshold = float(best["threshold"]) if best else ABSTAIN_THRESHOLD
    selected_metrics = (
        {key: value for key, value in best.items() if key not in {"eligible", "score"}}
        if best
        else cost_aware_metrics(
            actual,
            probability,
            forward_returns,
            threshold,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
            group_ids=group_ids,
            trade_accounting=trade_accounting,
        )
    )
    return {
        "best_threshold": threshold,
        "best_score": float(best["score"]) if best else 0.0,
        "metric": "cost_aware_net_return_with_drawdown_penalty",
        "eligible": bool(best),
        "abstained": best is None,
        "minimum_trades": int(minimum_trades),
        "cost_bps": float(cost_bps),
        "trade_accounting": trade_accounting,
        "grid": grid,
        "selected_metrics": selected_metrics,
        "best_attempted_threshold": float(attempted["threshold"]),
        "best_attempted_metrics": {
            key: value
            for key, value in attempted.items()
            if key not in {"eligible", "score"}
        },
    }


def nonoverlapping_positions(index, horizon_minutes):
    """Keep the earliest forecast whose start is at/after the previous endpoint."""
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Timestamp sampling requires timezone-aware timestamps")
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Timestamp sampling requires sorted unique timestamps")
    if horizon_minutes <= 0:
        raise ValueError("Sampling horizon must be positive")
    positions = []
    next_start = None
    for position, timestamp in enumerate(index):
        if next_start is None or timestamp >= next_start:
            positions.append(position)
            next_start = timestamp + pd.Timedelta(minutes=horizon_minutes)
    return np.asarray(positions, dtype=int)


def evaluation_sample_positions(index, holding_period_bars, mode):
    if str(mode).startswith("intraday"):
        return nonoverlapping_positions(index, 15 * holding_period_bars)
    return np.arange(0, len(index), holding_period_bars)


def evaluate_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    forward_returns: pd.Series,
    model_params: dict,
    mode: str,
    n_splits: int = 4,
    gap_bars: int = 1,
    cost_bps: float = DEFAULT_COST_BPS,
    max_features: Optional[int] = None,
    training_target: Optional[pd.Series] = None,
    movement_target: Optional[pd.Series] = None,
    holding_period_bars: int = 1,
    estimator_family: str = "xgboost",
    calibration_fraction: float = 0.15,
    calibration_min_rows: int = 20,
    folds_override: Optional[List[dict]] = None,
    separate_threshold_selection: bool = False,
) -> dict:
    """Fit expanding folds and test every eligible out-of-fold market bar."""
    if not 0 < calibration_fraction < 1:
        raise ValueError("Calibration fraction must be between zero and one")
    if calibration_min_rows < 20:
        raise ValueError("Calibration requires at least 20 source rows")
    if estimator_family not in SUPPORTED_ESTIMATORS:
        raise ValueError(f"Unsupported estimator family: {estimator_family}")
    if training_target is None:
        training_target = y.copy()
    if movement_target is None:
        movement_target = pd.Series(1, index=X.index, dtype=int)
    if not (
        len(X) == len(y) == len(forward_returns) == len(training_target)
        == len(movement_target)
    ):
        raise ValueError("walk-forward inputs must have identical lengths")

    if holding_period_bars < 1:
        raise ValueError("holding_period_bars must be at least one")
    # Forward labels can overlap an evaluation window when the embargo is
    # shorter than the target holding horizon.
    effective_gap_bars = max(int(gap_bars), int(holding_period_bars))
    folds = walk_forward_splits(len(X), n_splits=n_splits, gap_bars=effective_gap_bars)
    if folds_override is not None:
        folds = [dict(fold) for fold in folds_override]
        if len(folds) < 2:
            raise ValueError("At least two fixed research folds are required")
        previous_test_end, previous_train_end = 0, 0
        seen_fold_ids = set()
        for fold in folds:
            if not all(
                isinstance(fold.get(key), (int, np.integer))
                for key in ("fold", "train_end", "test_start", "test_end")
            ):
                raise ValueError("Fixed folds require integer boundaries")
            if (
                not 0
                < fold["train_end"]
                < fold["test_start"]
                < fold["test_end"]
                <= len(X)
                or fold["test_start"] - fold["train_end"] < effective_gap_bars
                or fold["test_start"] < previous_test_end
                or fold["train_end"] <= previous_train_end
                or fold["test_end"] - fold["test_start"] < 15
                or fold["fold"] in seen_fold_ids
            ):
                raise ValueError(
                    "Invalid, overlapping or unembargoed fixed research folds"
                )
            fold.update(train_start=0, gap_bars=effective_gap_bars)
            seen_fold_ids.add(fold["fold"])
            previous_test_end, previous_train_end = fold["test_end"], fold["train_end"]
    records = []
    fold_summaries = []
    fold_threshold_optimizations = []
    trade_accounting = (
        "independent_horizons" if mode.startswith("intraday") else "held_position"
    )
    periods_per_year = (
        252 if mode == "daily" else max(1, (252 * 26) // holding_period_bars)
    )

    for fold in folds:
        train_end = fold["train_end"]
        calibration_rows = max(
            calibration_min_rows, int(train_end * calibration_fraction)
        )
        fit_end = train_end - calibration_rows - effective_gap_bars
        if fit_end < 50:
            raise ValueError(f"fold {fold['fold']} has insufficient fit rows")

        calibration_start = fit_end + effective_gap_bars
        calibration_end = train_end
        threshold_start = calibration_start
        if separate_threshold_selection:
            threshold_start = calibration_start + calibration_rows // 2
            calibration_end = threshold_start - effective_gap_bars
            if (
                calibration_end - calibration_start < 20
                or train_end - threshold_start < 20
            ):
                raise ValueError(
                    f"fold {fold['fold']} cannot support separate calibration/threshold windows"
                )
        X_fit = X.iloc[:fit_end]
        y_fit = training_target.iloc[:fit_end]
        X_cal = X.iloc[calibration_start:calibration_end]
        y_cal = training_target.iloc[calibration_start:calibration_end]
        X_test = X.iloc[fold["test_start"] : fold["test_end"]]
        y_test = y.iloc[fold["test_start"] : fold["test_end"]]
        returns_test = forward_returns.iloc[fold["test_start"] : fold["test_end"]]
        move_fit = movement_target.iloc[:fit_end].astype(int)
        move_cal = movement_target.iloc[calibration_start:calibration_end].astype(int)

        fit_mask = y_fit.notna()
        calibration_mask = y_cal.notna()
        X_fit = X_fit.loc[fit_mask]
        y_fit = y_fit.loc[fit_mask].astype(int)
        X_cal = X_cal.loc[calibration_mask]
        y_cal = y_cal.loc[calibration_mask].astype(int)

        if y_fit.nunique() < 2 or y_cal.nunique() < 2:
            raise ValueError(f"fold {fold['fold']} lacks two classes in fit/calibration")
        # Compare on the all-bars evaluation target used by the model's Brier
        # score. The regime-filtered training target has a different class
        # prevalence and is not a fair baseline for this population. Estimate
        # prevalence from past evaluation labels only.
        baseline_cutoff = max(0, fit_end - effective_gap_bars)
        baseline_rows = y.iloc[:baseline_cutoff].dropna().astype(int)
        if baseline_rows.empty or baseline_rows.nunique() < 2:
            raise ValueError(f"fold {fold['fold']} lacks two baseline classes")
        baseline_probability = float(baseline_rows.mean())

        estimator = _fit_estimator(estimator_family, model_params, X_fit, y_fit, X_cal, y_cal)

        fold_features = list(X.columns)
        if max_features and 0 < max_features < len(fold_features):
            fitted = (
                estimator.named_steps["classifier"]
                if hasattr(estimator, "named_steps") else estimator
            )
            if hasattr(fitted, "coef_"):
                importance = np.abs(np.asarray(fitted.coef_)).reshape(
                    -1, len(fold_features)
                ).mean(axis=0)
            else:
                importance = np.asarray(fitted.feature_importances_, dtype=float)
            if len(importance) != len(fold_features):
                raise ValueError(
                    f"fold {fold['fold']} feature importance/schema mismatch"
                )
            ranked = np.argsort(importance)[::-1][: int(max_features)]
            fold_features = [fold_features[index] for index in ranked]
            X_fit = X_fit.loc[:, fold_features]
            X_cal = X_cal.loc[:, fold_features]
            X_test = X_test.loc[:, fold_features]
            estimator = _fit_estimator(estimator_family, model_params, X_fit, y_fit, X_cal, y_cal)
        calibrated = CalibratedClassifierCV(
            FrozenEstimator(estimator),
            method="sigmoid",
            ensemble=False,
            # The estimator already carries the configured worker limit.
            # Keeping calibration single-process avoids duplicating a fitted
            # XGBoost model in memory on small VMs.
            n_jobs=1,
        )
        calibrated.fit(X_cal, y_cal)
        sample_positions = evaluation_sample_positions(X_test.index, holding_period_bars, mode)
        X_scored = X_test.iloc[sample_positions]
        y_scored = y_test.iloc[sample_positions]
        returns_scored = returns_test.iloc[sample_positions]
        probability = calibrated.predict_proba(X_scored)[:, 1]

        movement_threshold = 0.0
        movement_probability = np.ones(len(X_scored), dtype=float)
        calibration_X_all = X.iloc[threshold_start : train_end].loc[
            :, fold_features
        ]
        calibration_probability = calibrated.predict_proba(calibration_X_all)[:, 1]
        calibration_movement_probability = np.ones(
            len(calibration_X_all), dtype=float
        )
        if movement_target.nunique() >= 2:
            if move_fit.nunique() < 2 or move_cal.nunique() < 2:
                raise ValueError(
                    f"fold {fold['fold']} lacks two movement classes in fit/calibration"
                )
            movement_params = dict(model_params)
            movement_params.pop("scale_pos_weight", None)
            move_negative = int((move_fit == 0).sum())
            move_positive = int((move_fit == 1).sum())
            if move_negative and move_positive:
                move_weight = move_negative / move_positive
                if not 0.83 <= move_weight <= 1.2:
                    movement_params["scale_pos_weight"] = move_weight
            movement_estimator = _fit_estimator(
                estimator_family, movement_params,
                X.iloc[:fit_end].loc[:, fold_features], move_fit,
                X.iloc[calibration_start : calibration_end].loc[:, fold_features],
                move_cal,
            )
            movement_calibrated = CalibratedClassifierCV(
                FrozenEstimator(movement_estimator),
                method="sigmoid", ensemble=False, n_jobs=1
            )
            movement_calibrated.fit(
                X.iloc[
                    calibration_start : calibration_end
                ].loc[:, fold_features],
                move_cal,
            )
            movement_cal_probability = movement_calibrated.predict_proba(
                X.iloc[
                    calibration_start : calibration_end
                ].loc[:, fold_features]
            )[:, 1]
            movement_threshold = _best_threshold(move_cal, movement_cal_probability)
            movement_probability = movement_calibrated.predict_proba(X_scored)[:, 1]
            calibration_movement_probability = movement_calibrated.predict_proba(calibration_X_all)[:, 1]

        calibration_movement_gate = (
            calibration_movement_probability >= movement_threshold
        )
        calibration_combined_probability = np.where(
            calibration_movement_gate, calibration_probability, 0.0
        )
        cal_positions = evaluation_sample_positions(calibration_X_all.index, holding_period_bars, mode)
        threshold_optimization = optimize_cost_aware_threshold(
            y.iloc[threshold_start : train_end].iloc[cal_positions].to_numpy(),
            calibration_combined_probability[cal_positions],
            forward_returns.iloc[threshold_start : train_end].iloc[cal_positions].to_numpy(),
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
            minimum_trades=(3 if mode == "daily" else 5),
            trade_accounting=trade_accounting,
        )
        threshold = float(threshold_optimization["best_threshold"])
        fold_threshold_optimizations.append(
            {
                "fold": int(fold["fold"]),
                **threshold_optimization,
            }
        )

        movement_gate = movement_probability >= movement_threshold
        # Keep the decision score separate from the probability used to
        # measure calibration.  The hard movement gate correctly suppresses
        # trades, but replacing a probability with zero makes Brier/log-loss
        # describe the gate rather than the two-stage model.  The joint
        # probability is P(meaningful move) * P(up | meaningful move).
        joint_probability = movement_probability * probability
        # Match live execution: a failed meaningful-move gate suppresses the
        # entry at every possible direction threshold.
        combined_probability = np.where(movement_gate, probability, 0.0)
        fold_metrics = cost_aware_metrics(
            y_scored.to_numpy(),
            combined_probability,
            returns_scored.to_numpy(),
            threshold=threshold,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
            trade_accounting=trade_accounting,
        )
        fold_summaries.append(
            {
                **fold,
                "fit_rows": int(len(X_fit)),
                "calibration_rows": int(len(X_cal)),
                "calibration_rows_all": int(len(calibration_X_all)),
                "probability_calibration_rows_all": calibration_end-calibration_start,
                "probability_calibration_start_timestamp": str(X.index[calibration_start]),
                "probability_calibration_end_timestamp": str(X.index[calibration_end-1]),
                "threshold_selection_start_timestamp": str(X.index[threshold_start]),
                "threshold_selection_end_timestamp": str(X.index[train_end-1]),
                "threshold_calibration_samples": int(len(cal_positions)),
                "baseline_probability": baseline_probability,
                "fit_end": int(fit_end),
                "test_rows_all_market_bars": int(len(X_test)),
                "test_rows_non_overlapping": int(len(X_scored)),
                "feature_count": int(len(fold_features)),
                "train_end_timestamp": str(X.index[train_end - 1]),
                "test_start_timestamp": str(X_test.index[0]),
                "test_end_timestamp": str(X_test.index[-1]),
                "metrics": fold_metrics,
                "movement_threshold": float(movement_threshold),
                "decision_threshold": threshold,
                "threshold_eligible": bool(threshold_optimization["eligible"]),
                "abstained": not threshold_optimization["eligible"],
            }
        )
        for (
            timestamp,
            target,
            predicted,
            calibrated_probability,
            realized,
            move_probability,
        ) in zip(
            X_scored.index,
            y_scored.to_numpy(),
            combined_probability,
            joint_probability,
            returns_scored.to_numpy(),
            movement_probability,
        ):
            records.append(
                {
                    "timestamp": str(timestamp),
                    "actual": int(target),
                    "probability": float(predicted),
                    "calibration_probability": float(calibrated_probability),
                    "baseline_probability": baseline_probability,
                    "movement_probability": float(move_probability),
                    "movement_threshold": float(movement_threshold),
                    "forward_return": float(realized),
                    "threshold": float(threshold),
                    "threshold_eligible": bool(threshold_optimization["eligible"]),
                    "trade_enabled": bool(threshold_optimization["eligible"]),
                    "fold": int(fold["fold"]),
                }
            )

    frame = pd.DataFrame(records)
    # Each fold's threshold was selected only from its preceding calibration
    # window. This preserves a clean out-of-fold performance estimate. The
    # median fold threshold becomes the stable live artifact boundary.
    supported_folds = [
        item for item in fold_threshold_optimizations if item["eligible"]
    ]
    selected_threshold = (
        float(np.median([item["best_threshold"] for item in supported_folds]))
        if supported_folds
        else ABSTAIN_THRESHOLD
    )
    threshold_optimization = {
        "best_threshold": selected_threshold,
        "best_score": (
            float(np.median([item["best_score"] for item in supported_folds]))
            if supported_folds
            else 0.0
        ),
        "abstained": not supported_folds,
        "supported_fold_count": len(supported_folds),
        "metric": "cost_aware_fold_calibration_median",
        "eligible": bool(
            any(item["eligible"] for item in fold_threshold_optimizations)
        ),
        "cost_bps": float(cost_bps),
        "grid": [],
        "folds": fold_threshold_optimizations,
    }
    signals = frame["probability"].to_numpy() >= frame["threshold"].to_numpy()
    aggregate = _metrics_from_signals(
        frame,
        signals,
        cost_bps=cost_bps,
        periods_per_year=periods_per_year,
        trade_accounting=trade_accounting,
    )
    if len(frame) and frame["actual"].nunique() >= 2:
        baseline_brier = float(
            brier_score_loss(
                frame["actual"].to_numpy(dtype=int),
                frame["baseline_probability"].to_numpy(dtype=float),
            )
        )
        model_brier = aggregate.get("brier_score")
        aggregate["baseline_brier_score"] = baseline_brier
        aggregate["brier_skill_score"] = (
            float((baseline_brier - model_brier) / baseline_brier)
            if model_brier is not None and baseline_brier > 0
            else None
        )
    else:
        aggregate["baseline_brier_score"] = None
        aggregate["brier_skill_score"] = None
    return {
        "version": EVALUATION_VERSION,
        "method": "expanding_walk_forward_with_embargo",
        "estimator_family": estimator_family,
        "evaluation_universe": "all_eligible_bars_including_neutral_moves",
        "mode": mode,
        "n_splits": len(fold_summaries),
        "gap_bars": int(effective_gap_bars),
        "cost_bps": float(cost_bps),
        "trade_accounting": trade_accounting,
        "unsupported_threshold_policy": "abstain",
        "calibration_fraction": float(calibration_fraction),
        "calibration_min_rows": int(calibration_min_rows),
        "separate_threshold_selection": bool(separate_threshold_selection),
        "fixed_calendar_folds": folds_override is not None,
        "holding_period_bars": int(holding_period_bars),
        "sampling_method": "timestamp_nonoverlap" if mode.startswith("intraday") else "row_stride",
        "fold_local_feature_selection": bool(
            max_features and 0 < max_features < X.shape[1]
        ),
        "max_features": int(max_features) if max_features else None,
        "folds": fold_summaries,
        "aggregate": aggregate,
        "decision_threshold": selected_threshold,
        "threshold_optimization": threshold_optimization,
        "predictions": records,
    }


def _metrics_from_signals(
    frame: pd.DataFrame,
    signals: np.ndarray,
    cost_bps: float,
    periods_per_year: int,
    trade_accounting: str = "held_position",
) -> dict:
    calibration_column = (
        "calibration_probability"
        if "calibration_probability" in frame.columns
        else "probability"
    )
    probabilities = frame[calibration_column].to_numpy(dtype=float)
    actual = frame["actual"].to_numpy(dtype=int)
    returns = frame["forward_return"].to_numpy(dtype=float)
    # Use a synthetic probability vector that exactly reproduces per-fold signals
    # for trading metrics, then restore probability-based calibration metrics.
    synthetic = np.where(signals, 1.0, 0.0)
    metrics = cost_aware_metrics(
        actual,
        synthetic,
        returns,
        threshold=0.5,
        cost_bps=cost_bps,
        periods_per_year=periods_per_year,
        group_ids=(
            frame["fold"].to_numpy()
            if "fold" in frame.columns
            else None
        ),
        trade_accounting=trade_accounting,
    )
    metrics["accuracy"] = float(accuracy_score(actual, signals.astype(int)))
    metrics["brier_score"] = (
        float(brier_score_loss(actual, probabilities))
        if len(np.unique(actual)) >= 2
        else None
    )
    metrics["logloss"] = (
        float(log_loss(actual, probabilities, labels=[0, 1]))
        if len(np.unique(actual)) >= 2
        else None
    )
    metrics["threshold"] = "per_fold"
    return metrics


def economic_promotion_reasons(aggregate: dict, mode: str) -> list:
    """Shared, unchanged numerical gates for development and holdout reports."""
    minimum_trades_by_mode = {
        "daily": 20,
        "intraday": 15,
        "intraday_mr": 10,
        "intraday_mom": 10,
    }
    minimum_trades = minimum_trades_by_mode.get(mode, 15)
    reasons = []
    if int(aggregate.get("trade_count", 0)) < minimum_trades:
        reasons.append(f"candidate has fewer than {minimum_trades} evaluated trades")
    if _finite(aggregate.get("net_return"), -1.0) <= 0:
        reasons.append("candidate cost-aware net return is not positive")
    if _finite(aggregate.get("profit_factor")) < 1.0:
        reasons.append("candidate cost-aware profit factor is below 1.0")
    brier = aggregate.get("brier_score")
    if brier is None or _finite(brier, 1.0) > 0.27:
        reasons.append("candidate Brier score exceeds 0.27")
    baseline_brier = aggregate.get("baseline_brier_score")
    if baseline_brier is None:
        reasons.append("candidate has no fold-local prevalence Brier baseline")
    elif brier is None or _finite(brier, 1.0) >= _finite(baseline_brier, -1.0):
        reasons.append("candidate Brier score does not beat fold-local prevalence baseline")
    if _finite(aggregate.get("max_drawdown"), -1.0) < -0.20:
        reasons.append("candidate walk-forward drawdown exceeds 20%")

    return reasons


def _global_promotion_decision(candidate: dict, champion: Optional[dict]) -> dict:
    """Decide whether a challenger has enough evidence to replace the champion."""
    evaluation = candidate.get("walk_forward_evaluation") or {}
    aggregate = evaluation.get("aggregate") or {}
    mode = str(candidate.get("mode", ""))
    reasons = []

    if evaluation.get("version") != EVALUATION_VERSION:
        reasons.append("candidate has no supported walk-forward evaluation")
    if int(evaluation.get("n_splits", 0)) < 3:
        reasons.append("candidate has fewer than three walk-forward folds")
    if int(evaluation.get("gap_bars", 0)) < 1:
        reasons.append("candidate evaluation has no embargo gap")
    reasons.extend(economic_promotion_reasons(aggregate, mode))

    if candidate.get("extended_hours_trained"):
        extended_oof = (candidate.get("metrics") or {}).get(
            "extended_hours_oof", {}
        )
        for session_name in ("premarket", "after_hours"):
            session_metrics = extended_oof.get(session_name) or {}
            samples = int(session_metrics.get("samples", 0))
            session_brier = session_metrics.get("brier_score")
            if samples < 20:
                reasons.append(
                    f"extended-hours {session_name} OOF evaluation has fewer than 20 samples"
                )
            if session_brier is None or _finite(session_brier, 1.0) > 0.27:
                reasons.append(
                    f"extended-hours {session_name} OOF Brier score exceeds 0.27"
                )
            session_baseline_brier = session_metrics.get("baseline_brier_score")
            if session_baseline_brier is None:
                reasons.append(
                    f"extended-hours {session_name} has no fold-local prevalence Brier baseline"
                )
            elif session_brier is None or _finite(
                session_brier, 1.0
            ) >= _finite(session_baseline_brier, -1.0):
                reasons.append(
                    f"extended-hours {session_name} Brier score does not beat fold-local prevalence baseline"
                )

    result = {
        "accepted": False,
        "kind": "absolute_gate",
        "reasons": reasons,
        "candidate": aggregate,
        "champion": None,
        "overlap_samples": 0,
    }
    if reasons:
        return result

    champion_eval = (champion or {}).get("walk_forward_evaluation") or {}
    champion_records = (champion_eval.get("predictions") or []
                        if champion_eval.get("version") == EVALUATION_VERSION else [])
    candidate_records = evaluation.get("predictions") or []
    if not champion_records:
        result["accepted"] = True
        result["reasons"] = ["champion has no compatible evaluation contract; absolute gates passed"]
        return result

    candidate_frame = pd.DataFrame(candidate_records).drop_duplicates("timestamp", keep="last")
    champion_frame = pd.DataFrame(champion_records).drop_duplicates("timestamp", keep="last")
    overlap = candidate_frame.merge(
        champion_frame,
        on="timestamp",
        suffixes=("_candidate", "_champion"),
    )
    minimum_overlap_by_mode = {
        "daily": 30,
        "intraday": 80,
        "intraday_mr": 40,
        "intraday_mom": 40,
    }
    minimum_overlap = minimum_overlap_by_mode.get(mode, 50)
    if len(overlap) < minimum_overlap:
        result["reasons"] = [
            f"only {len(overlap)} overlapping observations; need {minimum_overlap}"
        ]
        return result

    comparison_frame = pd.DataFrame(
        {
            "actual": overlap["actual_candidate"],
            "forward_return": overlap["forward_return_candidate"],
            "fold": overlap["fold_candidate"],
        }
    )
    candidate_comparison = comparison_frame.assign(
        probability=overlap["probability_candidate"],
        calibration_probability=overlap.get(
            "calibration_probability_candidate",
            overlap["probability_candidate"],
        ),
        threshold=overlap["threshold_candidate"],
    )
    champion_comparison = comparison_frame.assign(
        probability=overlap["probability_champion"],
        calibration_probability=overlap.get(
            "calibration_probability_champion",
            overlap["probability_champion"],
        ),
        threshold=overlap["threshold_champion"],
    )
    periods_per_year = 252 if mode == "daily" else 252 * 26
    cost_bps = _finite(evaluation.get("cost_bps"), DEFAULT_COST_BPS)
    candidate_metrics = _metrics_from_signals(
        candidate_comparison,
        candidate_comparison["probability"].to_numpy()
        >= candidate_comparison["threshold"].to_numpy(),
        cost_bps,
        periods_per_year,
        trade_accounting=evaluation.get("trade_accounting", "held_position"),
    )
    champion_metrics = _metrics_from_signals(
        champion_comparison,
        champion_comparison["probability"].to_numpy()
        >= champion_comparison["threshold"].to_numpy(),
        cost_bps,
        periods_per_year,
        trade_accounting=champion_eval.get("trade_accounting", "held_position"),
    )

    comparison_reasons = []
    if candidate_metrics["net_return"] < champion_metrics["net_return"] - 0.002:
        comparison_reasons.append("challenger net return trails champion by more than 0.20%")
    if candidate_metrics["brier_score"] > champion_metrics["brier_score"] + 0.02:
        comparison_reasons.append("challenger Brier score is more than 0.02 worse")
    if candidate_metrics["max_drawdown"] < champion_metrics["max_drawdown"] - 0.02:
        comparison_reasons.append("challenger drawdown is more than 2% worse")
    material_improvement = (
        candidate_metrics["net_return"] > champion_metrics["net_return"] + 0.001
        or candidate_metrics["brier_score"] < champion_metrics["brier_score"] - 0.01
    )
    if not material_improvement:
        comparison_reasons.append("challenger has no material return or calibration improvement")

    result.update(
        {
            "accepted": not comparison_reasons,
            "kind": "champion_challenger",
            "reasons": comparison_reasons or ["challenger passed direct comparison"],
            "candidate": candidate_metrics,
            "champion": champion_metrics,
            "overlap_samples": int(len(overlap)),
        }
    )
    return result


def _fit_estimator(family, params, X_fit, y_fit, X_cal, y_cal):
    if family in {"logistic", "ridge", "random_forest"}:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        if family == "random_forest":
            from sklearn.ensemble import RandomForestClassifier

            classifier = RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 200)),
                max_depth=5,
                min_samples_leaf=10,
                max_features=0.8,
                random_state=42,
                n_jobs=1,
            )
        elif family == "ridge":
            from sklearn.linear_model import RidgeClassifier

            classifier = RidgeClassifier(alpha=1.0, solver="lsqr")
        else:
            from sklearn.linear_model import LogisticRegression

            classifier = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
        steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=False, keep_empty_features=True
                ),
            )
        ]
        if family != "random_forest":
            steps.append(("scaler", StandardScaler()))
        steps.append(("classifier", classifier))
        estimator = Pipeline(steps)
        estimator.fit(X_fit, y_fit)
    elif family == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError(
                "CatBoost research dependency is missing; install requirements-research.txt"
            ) from exc
        estimator = CatBoostClassifier(
            iterations=int(params.get("n_estimators", 150)),
            depth=3,
            learning_rate=0.03,
            l2_leaf_reg=10.0,
            loss_function="Logloss",
            random_seed=42,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
            use_best_model=False,
        )
        estimator.fit(X_fit, y_fit)
    elif family == "xgboost":
        estimator = XGBClassifier(**params)
        estimator.fit(X_fit, y_fit, eval_set=[(X_cal, y_cal)], verbose=False)
    else:
        raise ValueError(f"Unsupported estimator family: {family}")
    return estimator


def _session_candidate(artifact, session):
    from predictive_model.time_features import intraday_session_types

    evaluation = dict(artifact.get("walk_forward_evaluation") or {})
    frame = pd.DataFrame(evaluation.get("predictions") or [])
    if frame.empty:
        return None, 0, 0
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
    mask = intraday_session_types(timestamps).eq(session).to_numpy()
    frame = frame.loc[mask].copy()
    if frame.empty:
        return None, 0, 0
    timestamps = timestamps[mask]
    session_fold_count = int(frame["fold"].nunique())
    # Reset positions at both fold and session boundaries.
    frame["fold"] = (frame["fold"].astype(str) + "|" +
                     pd.Series(timestamps.tz_convert("America/New_York").date,
                               index=frame.index).astype(str))
    holding = max(1, int(evaluation.get("holding_period_bars", 1)))
    aggregate = _metrics_from_signals(
        frame, frame["probability"].to_numpy() >= frame["threshold"].to_numpy(),
        _finite(evaluation.get("cost_bps"), DEFAULT_COST_BPS), 252 * 26 // holding,
        trade_accounting=evaluation.get("trade_accounting", "held_position"),
    )
    aggregate["baseline_brier_score"] = (
        float(brier_score_loss(frame["actual"], frame["baseline_probability"]))
        if "baseline_probability" in frame else None
    )
    evaluation.update(aggregate=aggregate, predictions=frame.to_dict("records"),
                      n_splits=session_fold_count)
    scoped = dict(artifact, walk_forward_evaluation=evaluation, extended_hours_trained=False)
    return scoped, len(frame), len(set(timestamps.tz_convert("America/New_York").date))


def promotion_decision(candidate: dict, champion: Optional[dict]) -> dict:
    """Approve intraday session scopes independently using the same fitted model."""
    if candidate.get("mode") not in {"intraday", "intraday_mr", "intraday_mom"}:
        return _global_promotion_decision(candidate, champion)
    scopes = {}
    for session in ("regular", "premarket", "after_hours"):
        scoped, samples, sessions = _session_candidate(candidate, session)
        previous, _, _ = _session_candidate(champion or {}, session)
        if scoped is None:
            decision = {"accepted": False, "reasons": ["no session evaluation rows"]}
        else:
            decision = _global_promotion_decision(scoped, previous)
        reasons = [] if decision["accepted"] else list(decision["reasons"])
        minimum_samples = 100 if session == "regular" else 20
        if samples < minimum_samples:
            reasons.append(f"only {samples} session samples; need {minimum_samples}")
        if sessions < 8:
            reasons.append(f"only {sessions} sessions; need 8")
        scopes[session] = {**decision, "accepted": not reasons,
                           "reasons": reasons, "samples": samples, "sessions": sessions}
    accepted = any(scope["accepted"] for scope in scopes.values())
    return {
        "accepted": accepted, "kind": "session_scoped",
        "session_approval_version": 1, "scopes": scopes,
        "candidate": (candidate.get("walk_forward_evaluation") or {}).get("aggregate", {}),
        "champion": None, "overlap_samples": 0,
        "reasons": (["passed session scopes: " + ", ".join(
            name for name, result in scopes.items() if result["accepted"])] if accepted else
            [name + ": " + "; ".join(result["reasons"]) for name, result in scopes.items()]),
    }
