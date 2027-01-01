#!/usr/bin/env python3
"""Revalidate frozen intraday champions on recent, post-training observations.

This procedure never fits or promotes model weights.  A passing symbol/mode/
session scope only records the latest date supported by independent evidence.
The default is report-only. Pass ``--apply`` to save passing scope metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from config import (
    INTRADAY_METRICS_FALLBACK_MAX_BRIER,
    INTRADAY_METRICS_FALLBACK_MIN_BRIER_IMPROVEMENT,
    INTRADAY_METRICS_FALLBACK_MIN_ROC_AUC,
    INTRADAY_METRICS_FALLBACK_MIN_TEST_SAMPLES,
    INTRADAY_METRICS_FALLBACK_MIN_TEST_SESSIONS,
    MODEL_DIR,
    MODEL_EVAL_TRANSACTION_COST_BPS,
    TRAIN_SYMBOLS,
)
from predictive_model.data_loader import fetch_intraday_history
from predictive_model.features import build_intraday_features
from predictive_model.model_evaluation import cost_aware_metrics
from predictive_model.model_xgb import (
    INTRADAY_TARGET_OVERRIDES,
    _add_intraday_regime_cols,
    _build_thresholded_binary_target,
    _clean_feature_dataframe,
    _validate_exact_feature_schema,
)
from predictive_model.time_features import intraday_session_types


MODEL_ROOT = Path(MODEL_DIR)
REPORT_ROOT = MODEL_ROOT.parent / "logs" / "champion_revalidation"
MODES = ("intraday_mr", "intraday_mom")
SESSION_NAMES = ("regular", "premarket", "after_hours")
LOOKBACK_MINUTES = 60 * 24 * 60
MIN_TRADES = 10
MAX_DRAWDOWN = -0.20
MAX_VALIDATION_DATA_AGE_DAYS = 7


def _parse_utc(value) -> Optional[pd.Timestamp]:
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(parsed) else pd.Timestamp(parsed)


def _saved_regime_thresholds(config: dict, extended: bool) -> tuple[float, float]:
    regular_momentum = float(config["momentum_threshold"])
    regular_volatility = float(config["volatility_threshold"])
    if extended and "extended_volatility_threshold" in config:
        return (
            float(config.get("extended_momentum_threshold", regular_momentum)),
            float(config["extended_volatility_threshold"]),
        )
    return regular_momentum, regular_volatility


def _apply_saved_regime(frame: pd.DataFrame, mode: str, config: dict) -> pd.Series:
    """Recreate the saved MR/MOM row selection without fitting new thresholds."""
    if not config:
        raise ValueError("artifact has no saved regime thresholds")
    # Match inference routing for legacy artifacts. Runtime switches to
    # extended thresholds only when the extended volatility threshold exists.
    regular_momentum, regular_volatility = _saved_regime_thresholds(
        config, extended=False
    )
    extended_momentum, extended_volatility = _saved_regime_thresholds(
        config, extended=True
    )
    regime = _add_intraday_regime_cols(frame)
    index = regime.index
    session = intraday_session_types(index)
    extended = session.isin(["premarket", "after_hours"])
    momentum_threshold = pd.Series(
        np.where(
            extended,
            extended_momentum,
            regular_momentum,
        ),
        index=index,
    )
    volatility_threshold = pd.Series(
        np.where(
            extended,
            extended_volatility,
            regular_volatility,
        ),
        index=index,
    )
    valid = (
        regime["mom_4_abs"].notna()
        & regime["vol_regime"].notna()
        & momentum_threshold.notna()
        & volatility_threshold.notna()
    )
    momentum = (regime["mom_4_abs"] >= momentum_threshold) | (
        regime["vol_regime"] >= volatility_threshold
    )
    if config.get("extended_thresholds_fitted") is False:
        valid = valid & ~extended
    return valid & (momentum if mode == "intraday_mom" else ~momentum)


def evaluate_scope(
    labels,
    probabilities,
    forward_returns,
    session_dates,
    threshold: float,
    cost_bps: float,
    calibration_probabilities=None,
) -> dict:
    """Apply fixed, non-tuned gates to one untouched session scope."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    calibrated_p = p if calibration_probabilities is None else np.asarray(calibration_probabilities, dtype=float)
    returns = np.asarray(forward_returns, dtype=float)
    dates = np.asarray(session_dates)
    reasons = []
    n = len(y)
    sessions = len(pd.unique(dates))
    brier = float(brier_score_loss(y, calibrated_p)) if n and len(np.unique(y)) == 2 else None
    baseline_brier = (
        float(brier_score_loss(y, np.full(n, 0.5)))
        if n and len(np.unique(y)) == 2
        else None
    )
    auc = float(roc_auc_score(y, calibrated_p)) if n and len(np.unique(y)) == 2 else None
    trading = None
    if n:
        trading = cost_aware_metrics(
            y,
            p,
            returns,
            threshold=threshold,
            cost_bps=cost_bps,
            periods_per_year=252 * 26,
            group_ids=dates,
        )
        trading["brier_score"] = brier
        trading["logloss"] = float(log_loss(y, calibrated_p, labels=[0, 1]))

    if n < int(INTRADAY_METRICS_FALLBACK_MIN_TEST_SAMPLES):
        reasons.append(
            f"only {n} post-training samples; need "
            f"{int(INTRADAY_METRICS_FALLBACK_MIN_TEST_SAMPLES)}"
        )
    if sessions < int(INTRADAY_METRICS_FALLBACK_MIN_TEST_SESSIONS):
        reasons.append(
            f"only {sessions} post-training sessions; need "
            f"{int(INTRADAY_METRICS_FALLBACK_MIN_TEST_SESSIONS)}"
        )
    if brier is None or brier > float(INTRADAY_METRICS_FALLBACK_MAX_BRIER):
        reasons.append("Brier score is missing or exceeds the configured maximum")
    if (
        brier is None
        or baseline_brier is None
        or brier
        > baseline_brier
        - float(INTRADAY_METRICS_FALLBACK_MIN_BRIER_IMPROVEMENT)
    ):
        reasons.append("Brier score does not beat the 0.50-probability baseline")
    if auc is None or auc < float(INTRADAY_METRICS_FALLBACK_MIN_ROC_AUC):
        reasons.append("ROC AUC is missing or below the configured minimum")
    if trading is None or int(trading["trade_count"]) < MIN_TRADES:
        reasons.append(f"fewer than {MIN_TRADES} cost-aware trades")
    if trading is None or float(trading["net_return"]) <= 0:
        reasons.append("cost-aware net return is not positive")
    if trading is None or float(trading["profit_factor"]) < 1.0:
        reasons.append("cost-aware profit factor is below 1.0")
    if trading is None or float(trading["max_drawdown"]) < MAX_DRAWDOWN:
        reasons.append("cost-aware drawdown exceeds 20%")

    return {
        "accepted": not reasons,
        "samples": n,
        "sessions": sessions,
        "brier_score": brier,
        "baseline_brier": baseline_brier,
        "roc_auc": auc,
        "trading": trading,
        "reasons": reasons,
    }


def apply_data_freshness_gate(result: dict, data_through, now=None) -> dict:
    latest = _parse_utc(data_through)
    current = pd.Timestamp.now(tz="UTC") if now is None else _parse_utc(now)
    if latest is None or current is None:
        result["accepted"] = False
        result["reasons"].append("latest validation observation has no valid timestamp")
        result["data_age_days"] = None
        return result
    age_days = (current - latest).total_seconds() / 86400.0
    result["data_age_days"] = age_days
    if age_days < -0.01:
        result["accepted"] = False
        result["reasons"].append("latest validation observation is in the future")
    elif age_days > MAX_VALIDATION_DATA_AGE_DAYS:
        result["accepted"] = False
        result["reasons"].append(
            f"latest validation data is older than {MAX_VALIDATION_DATA_AGE_DAYS} days"
        )
    return result


def _predict_frozen_artifact(artifact: dict, frame: pd.DataFrame, calibration=False) -> np.ndarray:
    if artifact.get("target_type", "binary") == "multiclass":
        raise ValueError("multiclass intraday artifact is not supported by this check")
    features = (artifact.get("feature_schema") or {}).get("features") or artifact.get(
        "features", []
    )
    if not features:
        raise ValueError("artifact is missing its feature schema")
    clean = _clean_feature_dataframe(frame)
    clean = _validate_exact_feature_schema(clean, features, allow_extra=True)
    X = clean.loc[:, features]
    model = artifact.get("model")
    if model is None:
        raise ValueError("artifact has no fitted direction model")
    direction = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if artifact.get("target_type") != "two_stage":
        return direction
    movement_model = artifact.get("movement_model")
    if movement_model is None:
        raise ValueError("two-stage artifact has no movement model")
    movement = np.asarray(movement_model.predict_proba(X)[:, 1], dtype=float)
    movement_threshold = float(artifact.get("movement_threshold", 0.5))
    if calibration:
        return movement * direction
    return np.where(movement >= movement_threshold, direction, 0.0)


def revalidate_artifact(
    symbol: str,
    mode: str,
    artifact: dict,
    symbol_bars: pd.DataFrame,
    benchmark_bars: pd.DataFrame,
) -> dict:
    if artifact.get("feature_contract") == "pooled_compact_intraday_v1":
        raise ValueError("Pooled compact artifacts require matching SIP/sector revalidation; existing approval left unchanged")
    trained_at = _parse_utc(artifact.get("trained_at"))
    if trained_at is None:
        raise ValueError("artifact trained_at is missing or invalid")
    if artifact.get("target_type", "binary") == "multiclass":
        raise ValueError("multiclass intraday artifact is not supported by this check")

    features = build_intraday_features(
        symbol_bars,
        benchmark_df=benchmark_bars,
        diagnostic_label=f"{symbol}/{mode}/champion_revalidation",
    )
    features = _add_intraday_regime_cols(features)
    regime_mask = _apply_saved_regime(features, mode, artifact.get("regime_config") or {})
    use_two_stage = artifact.get("target_type") == "two_stage"
    horizon_bars = 4 if use_two_stage else 1
    target_override = INTRADAY_TARGET_OVERRIDES.get((symbol.upper(), mode)) or {}
    labeled = _build_thresholded_binary_target(
        features,
        mode=mode,
        use_two_stage=use_two_stage,
        min_move_override=target_override.get("min_move"),
        price_history=symbol_bars["Close"],
    )
    if "evaluation_target" not in labeled or "forward_return" not in labeled:
        raise ValueError("generated evaluation labels are missing")

    session_types = intraday_session_types(labeled.index)
    label_known_at = pd.Series(labeled.index + pd.Timedelta(minutes=15*horizon_bars), index=labeled.index)
    training_mask = np.asarray(labeled.index > trained_at)
    valid_mask = (
        training_mask
        & regime_mask.reindex(labeled.index, fill_value=False).to_numpy(dtype=bool)
        & labeled["evaluation_target"].notna().to_numpy()
        & labeled["forward_return"].notna().to_numpy()
    )
    scored = labeled.loc[valid_mask].copy()
    if scored.empty:
        raise ValueError("no labeled post-training observations in the saved regime")
    probabilities = _predict_frozen_artifact(artifact, scored)
    calibrated_probabilities = _predict_frozen_artifact(artifact, scored, calibration=True)
    if not np.isfinite(probabilities).all():
        raise ValueError("frozen model produced non-finite probabilities")

    scored_session_types = session_types.loc[scored.index]
    ny_dates = scored.index.tz_convert("America/New_York").date
    session_keys = {
        "regular": "regular",
        "premarket": "premarket",
        "after_hours": "after_hours",
    }
    threshold = float(
        artifact.get("walk_forward_decision_threshold")
        if artifact.get("walk_forward_decision_threshold") is not None
        else artifact.get("decision_threshold", 0.5)
    )
    scopes = {}
    for scope_name, session_name in session_keys.items():
        full_session_mask = session_types.eq(session_name).to_numpy()
        source_rows = int((training_mask & full_session_mask).sum())
        regime_rows = int(
            (
                training_mask
                & regime_mask.reindex(labeled.index, fill_value=False).to_numpy(dtype=bool)
                & full_session_mask
            ).sum()
        )
        labeled_rows = int((valid_mask & full_session_mask).sum())
        mask = scored_session_types.eq(session_name).to_numpy()
        rows = scored.iloc[np.flatnonzero(mask)]
        if rows.empty:
            scopes[scope_name] = evaluate_scope(
                [], [], [], [], threshold, MODEL_EVAL_TRANSACTION_COST_BPS
            )
            scopes[scope_name]["validation_data_through"] = None
            scopes[scope_name]["row_diagnostics"] = {
                "post_training_source_rows": source_rows,
                "post_training_regime_rows": regime_rows,
                "post_training_labeled_rows": labeled_rows,
            }
            continue
        positions = np.flatnonzero(mask)
        scope_dates = np.asarray(ny_dates)[positions]
        result = evaluate_scope(
            rows["evaluation_target"].astype(int).to_numpy(),
            probabilities[positions],
            rows["forward_return"].astype(float).to_numpy(),
            scope_dates,
            threshold,
            float(MODEL_EVAL_TRANSACTION_COST_BPS),
            calibration_probabilities=calibrated_probabilities[positions],
        )
        latest_row_time = rows.index.max()
        data_through = label_known_at.loc[latest_row_time]
        result = apply_data_freshness_gate(result, data_through)
        result["validation_data_through"] = (
            data_through.isoformat() if pd.notna(data_through) else None
        )
        result["row_diagnostics"] = {
            "post_training_source_rows": source_rows,
            "post_training_regime_rows": regime_rows,
            "post_training_labeled_rows": labeled_rows,
        }
        scopes[scope_name] = result
    return {
        "symbol": symbol.upper(),
        "mode": mode,
        "trained_at": artifact.get("trained_at"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "scopes": scopes,
    }


def _save_artifact_atomically(path: Path, artifact: dict) -> None:
    backup_root = MODEL_ROOT / "revalidation_backups"
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = backup_root / f"{path.stem}_{stamp}.pkl"
    shutil.copy2(path, backup_path)
    temporary_path = path.with_suffix(path.suffix + ".revalidation.tmp")
    joblib.dump(artifact, temporary_path)
    os.replace(temporary_path, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symbol",
        action="append",
        dest="symbols",
        help="symbol to check (repeatable, defaults to configured training symbols)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="save passing scope metadata to active artifacts after evaluation",
    )
    args = parser.parse_args(argv)
    symbols = list(dict.fromkeys(str(s).upper() for s in (args.symbols or TRAIN_SYMBOLS)))
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "report_only": not bool(args.apply),
        "symbols": {},
    }

    benchmark = fetch_intraday_history(
        "SPY",
        lookback_minutes=LOOKBACK_MINUTES,
        interval="15m",
        include_extended_hours=True,
    )
    if benchmark is None or benchmark.empty:
        raise SystemExit("No SPY 15-minute extended-hours benchmark data. No artifacts changed.")

    for symbol in symbols:
        bars = benchmark if symbol == "SPY" else fetch_intraday_history(
            symbol,
            lookback_minutes=LOOKBACK_MINUTES,
            interval="15m",
            include_extended_hours=True,
        )
        if bars is None or bars.empty:
            print(f"[REVALIDATION SKIP] {symbol}: no recent 15-minute Yahoo bars")
            continue
        report["symbols"][symbol] = {}
        provider_info = {
            "symbol_source": bars.attrs.get("data_source", "unknown"),
            "benchmark_source": benchmark.attrs.get("data_source", "unknown"),
        }
        for mode in MODES:
            path = MODEL_ROOT / f"{symbol}_{mode}_xgb.pkl"
            if not path.exists():
                print(f"[REVALIDATION SKIP] {symbol}/{mode}: active artifact missing")
                continue
            try:
                artifact = joblib.load(path)
                result = revalidate_artifact(symbol, mode, artifact, bars, benchmark)
                result["data_sources"] = provider_info
                report["symbols"][symbol][mode] = result
                for scope_name, scope in result["scopes"].items():
                    print(
                        f"[CHAMPION REVALIDATION] {symbol}/{mode}/{scope_name}: "
                        f"n={scope['samples']} sessions={scope['sessions']} "
                        f"brier={scope['brier_score']} baseline={scope['baseline_brier']} "
                        f"auc={scope['roc_auc']} "
                        f"net={((scope.get('trading') or {}).get('net_return'))} "
                        f"pf={((scope.get('trading') or {}).get('profit_factor'))} "
                        f"rows={scope.get('row_diagnostics')} "
                        f"accepted={scope['accepted']}"
                    )
                    if scope["reasons"]:
                        print("  reasons=" + "; ".join(scope["reasons"]))
                if args.apply:
                    existing = artifact.get("champion_revalidation") or {}
                    merged_scopes = dict(existing.get("scopes") or {})
                    from predictive_model.session_approval import merge_validation_scope
                    for scope_name, current_scope in result["scopes"].items():
                        merged_scopes[scope_name] = merge_validation_scope(
                            merged_scopes.get(scope_name), current_scope,
                            minimum_samples=int(INTRADAY_METRICS_FALLBACK_MIN_TEST_SAMPLES),
                            minimum_sessions=int(INTRADAY_METRICS_FALLBACK_MIN_TEST_SESSIONS),
                        )
                    artifact["champion_revalidation"] = {
                        "version": 1,
                        "checked_at": result["checked_at"],
                        "scopes": merged_scopes,
                    }
                    _save_artifact_atomically(path, artifact)
                    print(f"[CHAMPION REVALIDATION] Metadata saved to {path}")
            except Exception as exc:
                report["symbols"].setdefault(symbol, {})[mode] = {"error": str(exc)}
                print(f"[CHAMPION REVALIDATION ERROR] {symbol}/{mode}: {exc}")

    report_path = REPORT_ROOT / f"revalidation_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[CHAMPION REVALIDATION] Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
