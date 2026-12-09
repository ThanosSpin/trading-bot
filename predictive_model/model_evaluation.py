"""Leakage-aware model evaluation and champion/challenger promotion gates."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss


EVALUATION_VERSION = 7
DEFAULT_COST_BPS = 10.0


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
) -> dict:
    """Evaluate a held long position after an explicit round-trip cost assumption."""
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
    entries = signal & (~previous_signal | group_changed)

    # Consecutive positive bars represent one continuously held position.
    # Charge the configured round-trip allowance once when that position opens.
    strategy_returns = np.where(signal, forward_returns, 0.0)
    strategy_returns[entries] -= per_trade_cost

    trade_returns = []
    for start in np.flatnonzero(entries):
        end = start + 1
        while (
            end < len(signal)
            and signal[end]
            and group_ids[end] == group_ids[start]
        ):
            end += 1
        trade_returns.append(float(np.prod(1.0 + strategy_returns[start:end]) - 1.0))
    trade_returns = np.asarray(trade_returns, dtype=float)
    equity = np.cumprod(1.0 + strategy_returns)
    running_max = np.maximum.accumulate(equity)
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
    pool = eligible_rows or grid
    # Prefer the more conservative threshold when scores tie.
    best = max(pool, key=lambda row: (row["score"], row["threshold"]))
    return {
        "best_threshold": float(best["threshold"]),
        "best_score": float(best["score"]),
        "metric": "cost_aware_net_return_with_drawdown_penalty",
        "eligible": bool(best["eligible"]),
        "minimum_trades": int(minimum_trades),
        "cost_bps": float(cost_bps),
        "grid": grid,
        "selected_metrics": {
            key: value
            for key, value in best.items()
            if key not in {"eligible", "score"}
        },
    }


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
    label_end: Optional[pd.Series] = None,
) -> dict:
    """Evaluate one binary model policy with fit/calibration/tuning separation.

    Callers must supply the original label endpoints after filtering rows.
    Legacy one-bar callers can infer endpoints from their unfiltered index.
    """
    from predictive_model.policy_validation import evaluate_policies
    if label_end is None:
        if holding_period_bars != 1:
            raise ValueError("Multi-bar evaluation requires original label_end timestamps")
        if len(X) < 2:
            raise ValueError("Evaluation requires at least two rows")
        label_end = pd.Series(X.index, index=X.index).shift(-1)
        label_end.iloc[-1] = X.index[-1] + (X.index[-1] - X.index[-2])
    return evaluate_policies(
        X, y, forward_returns, label_end, model_params=model_params, mode=mode,
        training_target=training_target, movement_target=movement_target,
        max_features=max_features, n_splits=n_splits, gap_bars=gap_bars,
        holding_period_bars=holding_period_bars, cost_bps=cost_bps,
    )["xgb"]


def _metrics_from_signals(
    frame: pd.DataFrame,
    signals: np.ndarray,
    cost_bps: float,
    periods_per_year: int,
) -> dict:
    if "label_end" in frame.columns:
        from predictive_model.policy_validation import independent_trade_metrics
        index = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
        ends = pd.Series(pd.to_datetime(frame["label_end"], utc=True).to_numpy(), index=index)
        return independent_trade_metrics(
            frame["actual"], frame.get("calibration_probability", frame["probability"]),
            frame["forward_return"], signals, index, ends, cost_bps,
        )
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


def promotion_decision(candidate: dict, champion: Optional[dict]) -> dict:
    """Decide whether a challenger has enough evidence to replace the champion."""
    evaluation = candidate.get("walk_forward_evaluation") or {}
    aggregate = evaluation.get("aggregate") or {}
    mode = str(candidate.get("mode", ""))
    minimum_trades_by_mode = {
        "daily": 20,
        "intraday": 15,
        "intraday_mr": 10,
        "intraday_mom": 10,
    }
    minimum_trades = minimum_trades_by_mode.get(mode, 15)
    reasons = []

    if evaluation.get("version") != EVALUATION_VERSION:
        reasons.append("candidate has no supported walk-forward evaluation")
    if int(evaluation.get("n_splits", 0)) < 3:
        reasons.append("candidate has fewer than three walk-forward folds")
    if int(evaluation.get("gap_bars", 0)) < 1:
        reasons.append("candidate evaluation has no embargo gap")
    if int(aggregate.get("trade_count", 0)) < minimum_trades:
        reasons.append(f"candidate has fewer than {minimum_trades} evaluated trades")
    if _finite(aggregate.get("net_return"), -1.0) <= 0:
        reasons.append("candidate cost-aware net return is not positive")
    if _finite(aggregate.get("profit_factor")) < 1.0:
        reasons.append("candidate cost-aware profit factor is below 1.0")
    brier = aggregate.get("brier_score")
    if brier is None or _finite(brier, 1.0) > 0.27:
        reasons.append("candidate Brier score exceeds 0.27")
    if _finite(aggregate.get("max_drawdown"), -1.0) < -0.20:
        reasons.append("candidate walk-forward drawdown exceeds 20%")

    # Version 7 defines a different event and execution model. Require its
    # independent holdout; never compare it with archived version-6 outcomes.
    if evaluation.get("target_event") != "forward_return_above_min_move":
        reasons.append("candidate has no explicit meaningful-up target event")
    if not evaluation.get("fold_local_feature_selection") or not evaluation.get("fold_local_regime_fit"):
        reasons.append("candidate preprocessing was not fitted within each fold")
    horizon = int(candidate.get("target_horizon_bars", 1))
    if int(evaluation.get("gap_bars", 0)) < horizon:
        reasons.append("candidate gap is shorter than its label horizon")
    if _finite(aggregate.get("brier_skill_score"), -1.0) <= 0:
        reasons.append("candidate probabilities do not beat the fit-only base-rate forecast")
    holdout = candidate.get("holdout_evaluation") or {}
    holdout_metrics = holdout.get("metrics") or {}
    if holdout.get("target_event") != evaluation.get("target_event") or not holdout.get("predictions"):
        reasons.append("candidate has no independent holdout for the same target event")
    if _finite(holdout_metrics.get("net_return"), -1.0) <= 0:
        reasons.append("candidate independent holdout net return is not positive")
    if _finite(holdout_metrics.get("brier_skill_score"), -1.0) <= 0:
        reasons.append("candidate holdout probabilities do not beat the fit-only base rate")
    if not (candidate.get("split_metadata") or {}).get("label_end_purged"):
        reasons.append("candidate does not confirm label-end purging")
    if not (candidate.get("threshold_optimization") or {}).get("eligible"):
        reasons.append("candidate policy-tuning window had no eligible threshold")
    if evaluation.get("portfolio_replay_required"):
        execution = candidate.get("execution_validation") or {}
        if not (
            execution.get("passed") is True
            and execution.get("policy_version") == EVALUATION_VERSION
            and execution.get("target_event") == evaluation.get("target_event")
            and execution.get("artifact_trained_at") == candidate.get("trained_at")
            and execution.get("report_path")
        ):
            reasons.append("candidate requires execution replay or paper validation tied to this artifact")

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
    comparable = (
        champion_eval.get("version") == EVALUATION_VERSION
        and champion_eval.get("target_event") == evaluation.get("target_event")
        and champion_eval.get("execution_scope") == evaluation.get("execution_scope")
        and int((champion or {}).get("target_horizon_bars", 1)) == horizon
        and (champion or {}).get("min_move") == candidate.get("min_move")
    )
    champion_records = (champion_eval.get("predictions") or []) if comparable else []
    candidate_records = evaluation.get("predictions") or []
    if not champion_records:
        result["accepted"] = True
        result["reasons"] = ["champion has no comparable evaluation contract; absolute and holdout gates passed"]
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
    if "label_end_candidate" in overlap:
        comparison_frame["timestamp"] = overlap["timestamp"]
        comparison_frame["label_end"] = overlap["label_end_candidate"]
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
    )
    champion_metrics = _metrics_from_signals(
        champion_comparison,
        champion_comparison["probability"].to_numpy()
        >= champion_comparison["threshold"].to_numpy(),
        cost_bps,
        periods_per_year,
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
