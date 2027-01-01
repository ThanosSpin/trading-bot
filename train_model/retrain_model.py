#!/usr/bin/env python3
# retrain_model.py
"""
Legacy compatibility wrapper for retraining models while using the patched
train_model() pipeline.

Patched behavior:
- Uses train_model(...) as the source of truth.
- Saves the full returned artifact unchanged.
- Does not apply duplicate legacy regime filtering outside train_model().
- Keeps monthly backups.
"""

import os
import glob
import shutil
import argparse
from datetime import datetime
import sys
import smtplib
from email.message import EmailMessage

import joblib

from predictive_model.data_loader import fetch_historical_data, fetch_intraday_history
from predictive_model.model_xgb import train_model, MODEL_DIR
from predictive_model.session_approval import compatible_promotion_decision as promotion_decision
from config import (
    TRAIN_SYMBOLS,
    USE_MULTICLASS_MODELS,
    USE_TWO_STAGE_TARGETS,
    EMAIL_SENDER,
    EMAIL_PASSWORD,
    EMAIL_RECEIVER,
)

MAX_BACKUPS = 6
USE_MULTICLASS = USE_MULTICLASS_MODELS
USE_TWO_STAGE = USE_TWO_STAGE_TARGETS

DAILY_PERIOD = "3y"
DAILY_INTERVAL = "1d"

# Request the full 60-day 15-minute history available from Yahoo. The previous
# 14,400-minute request retained only about ten calendar days of bars.
INTRADAY_LOOKBACK = 60 * 24 * 60
INTRADAY_INTERVAL = "15m"


def save_model_with_backup(artifact, symbol: str, mode: str = "daily"):
    os.makedirs(MODEL_DIR, exist_ok=True)

    active_path = os.path.join(MODEL_DIR, f"{symbol}_{mode}_xgb.pkl")
    challenger_path = os.path.join(MODEL_DIR, f"{symbol}_{mode}_xgb_rejected.pkl")

    champion = joblib.load(active_path) if os.path.exists(active_path) else None
    decision = promotion_decision(artifact, champion)
    artifact["promotion_evaluation"] = decision

    if not decision["accepted"]:
        challenger_path = os.path.join(
            MODEL_DIR,
            f"{symbol}_{mode}_xgb_rejected.pkl",
        )

        joblib.dump(artifact, challenger_path)

        print(
            f"[PROMOTION REJECTED] {symbol}/{mode}: "
            + "; ".join(decision["reasons"])
        )
        print(f"Rejected challenger saved to: {challenger_path}")
        return False

    month_tag = datetime.now().strftime("%Y-%m")
    backup_path = os.path.join(MODEL_DIR, f"{symbol}_{mode}_xgb_{month_tag}.pkl")

    if os.path.exists(active_path) and not os.path.exists(backup_path):
        shutil.copy2(active_path, backup_path)
        print(f"📦 Monthly backup created: {backup_path}")
    else:
        print(f"ℹ️ Monthly backup for {symbol} ({mode}) in {month_tag} already exists — skipping.")

    temporary_path = f"{active_path}.challenger"
    joblib.dump(artifact, temporary_path)
    os.replace(temporary_path, active_path)
    print(
        f"✅ Active {mode} model promoted: {active_path} "
        f"({decision['kind']}, overlap={decision['overlap_samples']})"
    )
    cleanup_old_backups(symbol, mode)
    return True


def cleanup_old_backups(symbol: str, mode: str):
    """Remove old backups, keeping only MAX_BACKUPS most recent."""
    pattern = os.path.join(MODEL_DIR, f"{symbol}_{mode}_xgb_*.pkl")
    backups = sorted(glob.glob(pattern))

    if len(backups) > MAX_BACKUPS:
        to_delete = backups[:-MAX_BACKUPS]
        for old in to_delete:
            try:
                os.remove(old)
                print(f"🗑️ Removed old backup: {os.path.basename(old)}")
            except Exception as e:
                print(f"[WARN] Could not remove backup {old}: {e}")


def print_model_summary(artifact: dict, symbol: str, mode: str):
    """Print concise summary from patched artifact."""
    metrics = artifact.get("metrics", {}) or {}
    split_metadata = artifact.get("split_metadata", {}) or {}
    threshold_info = artifact.get("threshold_optimization", {}) or {}

    print(f"\n{'─' * 60}")
    print(f"📊 {symbol} - {mode.upper()}")
    print(f"{'─' * 60}")
    print(f" Target type: {artifact.get('target_type', 'binary')}")
    print(f" Classes: {artifact.get('num_classes', 2)}")
    print(f" Calibrated: {artifact.get('calibrated', False)}")
    print(f" Selected features: {len(artifact.get('features', []))}")
    print(f" Full feature schema: {len(artifact.get('full_feature_schema', []))}")

    if split_metadata:
        print(
            f" Split sizes: "
            f"train={split_metadata.get('train_samples', metrics.get('train_samples', 'N/A'))} "
            f"cal={split_metadata.get('calibration_samples', metrics.get('calibration_samples', 'N/A'))} "
            f"test={split_metadata.get('test_samples', metrics.get('test_samples', 'N/A'))}"
        )

    best_threshold = artifact.get("decision_threshold")
    if best_threshold is None:
        best_threshold = threshold_info.get("best_threshold")
    if best_threshold is not None:
        print(f" Decision threshold: {best_threshold:.3f}")

    for key in [
        "accuracy",
        "logloss",
        "roc_auc",
        "f1",
        "precision",
        "recall",
        "brier_score",
    ]:
        val = metrics.get(key)
        if val is not None:
            print(f" {key}: {val:.3f}")

    print(f"{'─' * 60}")


def train_daily_model(sym: str):
    """Train daily model using patched train_model()."""
    print(f"\n{'=' * 60}")
    print(f"🔄 Training {sym} - DAILY MODEL")
    print(f"{'=' * 60}")

    df_daily = fetch_historical_data(sym, period=DAILY_PERIOD, interval=DAILY_INTERVAL)

    if df_daily is None or df_daily.empty:
        print(f"[ERROR] No daily data for {sym}. Skipping.")
        return

    try:
        artifact = train_model(
            df_daily,
            symbol=sym,
            mode="daily",
            use_multiclass=USE_MULTICLASS,
            use_two_stage=USE_TWO_STAGE,
        )

        if save_model_with_backup(artifact, symbol=sym, mode="daily"):
            print_model_summary(artifact, sym, "daily")

    except Exception as e:
        print(f"[ERROR] Failed to train daily model for {sym}: {e}")
        import traceback

        traceback.print_exc()


def train_intraday_models(sym: str, modes=None):
    """Train selected intraday modes (MR/MOM by default) using train_model()."""
    print(f"\n{'=' * 60}")
    print(f"🔄 Training {sym} - INTRADAY MODELS")
    print(f"{'=' * 60}")

    df_intra = fetch_intraday_history(
        sym,
        lookback_minutes=INTRADAY_LOOKBACK,
        interval=INTRADAY_INTERVAL,
        include_extended_hours=True,
    )

    if df_intra is None or df_intra.empty:
        print(f"[ERROR] No intraday data for {sym}. Skipping.")
        return

    benchmark_intra = (
        df_intra
        if sym.upper() == "SPY"
        else fetch_intraday_history(
            "SPY",
            lookback_minutes=INTRADAY_LOOKBACK,
            interval=INTRADAY_INTERVAL,
            include_extended_hours=True,
        )
    )
    if benchmark_intra is None or benchmark_intra.empty:
        print(
            f"[ERROR] No extended-hours SPY benchmark data for {sym}. "
            "Skipping intraday training to avoid mismatched benchmark features."
        )
        return
    print(
        f"[DATA] {sym} extended-session source="
        f"{df_intra.attrs.get('data_source', 'unknown')} rows={len(df_intra)}; "
        f"SPY rows={len(benchmark_intra)}"
    )

    modes_to_train = list(modes or ("intraday_mr", "intraday_mom"))
    invalid_modes = set(modes_to_train) - {"intraday_mr", "intraday_mom"}
    if invalid_modes:
        raise ValueError(f"Unsupported intraday training modes: {sorted(invalid_modes)}")

    for mode in modes_to_train:
        try:
            print(f"\n🔧 Training {sym} {mode.upper()}...")
            artifact = train_model(
                df_intra,
                symbol=sym,
                mode=mode,
                use_multiclass=USE_MULTICLASS,
                use_two_stage=USE_TWO_STAGE,
                benchmark_df=benchmark_intra,
            )

            if save_model_with_backup(artifact, symbol=sym, mode=mode):
                print_model_summary(artifact, sym, mode)

        except ValueError as e:
            msg = str(e)

            expected_skip_reasons = (
                "Insufficient class diversity",
                "not enough filtered data",
                "Not enough rows for robust train/cal/test split",
                "At least 100 chronological rows are required",
                "Invalid chronological split boundaries",
                "Train set has fewer than 2 classes",
                "Calibration set has fewer than 2 classes",
                "Two-stage movement model requires two train/calibration classes",
                "No valid regime rows",
                "Insufficient pre-split rows to fit regime thresholds",
                "Regime thresholds are not finite",
                "lacks two classes in fit/calibration",
            )

            if (
                any(reason in msg for reason in expected_skip_reasons)
                or "walk-forward" in msg.lower()
                or "fold" in msg.lower()
            ):
                print(f"⚠️ Skipped {sym}/{mode}: {msg}")
                continue

            print(f"[ERROR] Failed to train {mode} for {sym}: {e}")
            import traceback
            traceback.print_exc()


# ---------------- email helper (mirroring balance_monitor) ----------------


def send_status_email(success: bool, details: str) -> None:
    """
    Send a short status email after retrain.
    Reuses EMAIL_SENDER / EMAIL_PASSWORD / EMAIL_RECEIVER from config.
    """
    status_symbol = "✅" if success else "❌"
    status_word = "Success" if success else "FAILED"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    subject = f"Model Retrain {status_symbol} {status_word} - {now_str}"
    body = f"Model retrain status: {status_word}\nTime: {now_str}\n\n{details}\n"

    msg = EmailMessage()
    msg.set_content(body)
    msg["Subject"] = subject
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER

    try:
        print(f"[DEBUG] Preparing retrain email: subject={subject}")
        print(f"[DEBUG] Email sender={EMAIL_SENDER}")
        print(f"[DEBUG] Email receiver={EMAIL_RECEIVER}")
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        print("[INFO] Retrain status email sent successfully.")
    except Exception as e:
        print(f"[Email Error] Failed to send retrain status email: {e}")


# ---------------- main with success/failure email ----------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Retrain model challengers.")
    parser.add_argument(
        "--daily-only",
        action="store_true",
        help="Train daily challengers only; skip intraday MR/MOM models.",
    )
    args = parser.parse_args(argv)
    symbols = TRAIN_SYMBOLS if isinstance(TRAIN_SYMBOLS, list) else [TRAIN_SYMBOLS]

    print("\n" + "=" * 80)
    print("MODEL RETRAINING (Patched artifact-compatible mode)")
    print("=" * 80)
    print(f"📌 Symbols: {symbols}")
    print(f"🧭 Scope: {'daily only' if args.daily_only else 'daily + intraday'}")
    print(f"📂 MODEL_DIR: {os.path.abspath(MODEL_DIR)}")
    print(
        f"🎯 Target: {'Multi-class (5 classes)' if USE_MULTICLASS else 'Binary (2 classes)'}"
    )
    print(f"🕒 {datetime.now().isoformat()}\n")

    try:
        for sym in symbols:
            train_daily_model(sym)
            if not args.daily_only:
                train_intraday_models(sym)

        print("\n" + "=" * 80)
        print("🎉 All retraining tasks complete.")
        print(f"📂 Models saved to: {os.path.abspath(MODEL_DIR)}")
        print("=" * 80)

        details = "All models retrained successfully."
        send_status_email(success=True, details=details)
        return 0

    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        print(f"[ERROR] Fatal error in retrain_model.main(): {e}")
        print(tb)
        details = f"Fatal error in retrain_model.main():\n{e}\n\n{tb}"
        send_status_email(success=False, details=details)
        return 1


if __name__ == "__main__":
    sys.exit(main())
