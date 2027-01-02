#!/usr/bin/env python3
"""Periodically retrain intraday challengers as active artifacts age."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib

from config import (
    INTRADAY_MODEL_RETRAIN_AGE_DAYS,
    INTRADAY_MODEL_RETRAIN_RETRY_DAYS,
    INTRADAY_MODEL_REVALIDATE_AGE_DAYS,
    INTRADAY_MODEL_REVALIDATE_RETRY_DAYS,
    MODEL_DIR,
    TRAIN_SYMBOLS,
)
from train_model.retrain_model import train_intraday_models


INTRADAY_MODES = ("intraday_mr", "intraday_mom")
MODEL_ROOT = Path(MODEL_DIR)
ATTEMPT_STATE_PATH = MODEL_ROOT / "intraday_retrain_attempts.json"


def _parse_timestamp(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _artifact_age_days(symbol: str, mode: str, now: datetime):
    path = MODEL_ROOT / f"{symbol}_{mode}_xgb.pkl"
    if not path.exists():
        return None, "artifact_missing"
    try:
        artifact = joblib.load(path)
    except Exception as exc:
        return None, f"artifact_unreadable:{exc}"

    if (artifact or {}).get("feature_contract") in {"pooled_compact_intraday_v1", "pooled_compact_daily_v1"}:
        return None, "pooled_monthly_managed"
    trained_at = _parse_timestamp((artifact or {}).get("trained_at"))
    if trained_at is None:
        return None, "trained_at_missing_or_invalid"
    return (now - trained_at).total_seconds() / 86400.0, None


def _load_attempt_state():
    try:
        with ATTEMPT_STATE_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        print(f"[WARN] Could not read retrain attempt state: {exc}")
        return {}


def _save_attempt_state(state):
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    temporary_path = ATTEMPT_STATE_PATH.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_path, ATTEMPT_STATE_PATH)


def _retry_due(last_attempt, now: datetime) -> bool:
    attempted_at = _parse_timestamp(last_attempt)
    if attempted_at is None:
        return True
    retry_after = timedelta(days=int(INTRADAY_MODEL_RETRAIN_RETRY_DAYS))
    return now - attempted_at >= retry_after


def champion_revalidation_due(artifact: dict, now: datetime) -> tuple[bool, str]:
    """Return whether an old frozen champion is due for independent checking."""
    trained_at = _parse_timestamp((artifact or {}).get("trained_at"))
    if trained_at is None:
        return False, "trained_at_missing_or_invalid"
    age_days = (now - trained_at).total_seconds() / 86400.0
    if age_days < float(INTRADAY_MODEL_REVALIDATE_AGE_DAYS):
        return False, f"age={age_days:.1f}d below trigger"
    checked_at = _parse_timestamp(
        ((artifact or {}).get("champion_revalidation") or {}).get("checked_at")
    )
    if checked_at is not None:
        checked_days = (now - checked_at).total_seconds() / 86400.0
        if checked_days < float(INTRADAY_MODEL_REVALIDATE_RETRY_DAYS):
            return False, f"last check {checked_days:.1f}d ago"
    return True, f"age={age_days:.1f}d"


def main() -> int:
    now = datetime.now(timezone.utc)
    attempts = _load_attempt_state()
    due_by_symbol = {}
    pooled_present = False

    print(
        f"[STALE INTRADAY RETRAIN] checked_at={now.isoformat()} "
        f"trigger_age_days={INTRADAY_MODEL_RETRAIN_AGE_DAYS} "
        f"retry_days={INTRADAY_MODEL_RETRAIN_RETRY_DAYS}"
    )

    for symbol in TRAIN_SYMBOLS:
        due_modes = []
        for mode in INTRADAY_MODES:
            key = f"{symbol.upper()}/{mode}"
            age_days, issue = _artifact_age_days(symbol.upper(), mode, now)
            if issue == "pooled_monthly_managed":
                pooled_present = True
                print(f"[STALE INTRADAY RETRAIN] {key}: managed by monthly pooled selection")
                continue
            if issue:
                print(f"[STALE INTRADAY RETRAIN] {key}: due ({issue})")
                due = True
            else:
                due = age_days >= float(INTRADAY_MODEL_RETRAIN_AGE_DAYS)
                print(
                    f"[STALE INTRADAY RETRAIN] {key}: age={age_days:.1f}d "
                    f"due={due}"
                )

            if not due:
                continue
            if not _retry_due(attempts.get(key), now):
                print(
                    f"[STALE INTRADAY RETRAIN] {key}: retry cooldown active; "
                    f"last_attempt={attempts.get(key)}"
                )
                continue
            due_modes.append(mode)
            attempts[key] = now.isoformat()

        if due_modes:
            due_by_symbol[symbol.upper()] = due_modes

    failures = []
    if due_by_symbol:
        _save_attempt_state(attempts)
        for symbol, modes in due_by_symbol.items():
            print(
                f"[STALE INTRADAY RETRAIN] Training {symbol}: "
                f"modes={','.join(modes)}"
            )
            try:
                train_intraday_models(symbol, modes=modes)
            except Exception as exc:
                failures.append(f"{symbol}: {exc}")
                print(f"[ERROR] Stale intraday retrain failed for {symbol}: {exc}")

    # A rejected challenger leaves its champion in place. Before that champion
    # reaches the hard inference expiry, independently test its frozen weights
    # on post-training observations. Only passing session scopes are renewed.
    revalidation_symbols = []
    for symbol in TRAIN_SYMBOLS:
        symbol = str(symbol).upper()
        due_modes = []
        for mode in INTRADAY_MODES:
            path = MODEL_ROOT / f"{symbol}_{mode}_xgb.pkl"
            if not path.exists():
                continue
            try:
                artifact = joblib.load(path)
            except Exception as exc:
                print(
                    f"[WARN] Cannot inspect {symbol}/{mode} for champion "
                    f"revalidation: {exc}"
                )
                continue
            if artifact.get("feature_contract") == "pooled_compact_intraday_v1":
                continue  # Matching SIP/sector revalidation is handled below.
            due, reason = champion_revalidation_due(artifact, now)
            print(
                f"[CHAMPION REVALIDATION SCHEDULE] {symbol}/{mode}: "
                f"due={due} ({reason})"
            )
            if due:
                due_modes.append(mode)
        if due_modes:
            revalidation_symbols.append(symbol)

    if revalidation_symbols:
        try:
            from train_model.revalidate_intraday_champions import (
                main as revalidate_main,
            )

            args = ["--apply"]
            for symbol in revalidation_symbols:
                args.extend(["--symbol", symbol])
            print(
                "[CHAMPION REVALIDATION SCHEDULE] Running independent checks for "
                + ",".join(revalidation_symbols)
            )
            result = revalidate_main(args)
            if result:
                failures.append(f"champion revalidation exited with status {result}")
        except Exception as exc:
            failures.append(f"champion revalidation: {exc}")
            print(f"[ERROR] Champion revalidation failed: {exc}")

    if pooled_present:
        cache_manifest = MODEL_ROOT.parent / "data_cache/pooled_monthly/cache.json"
        if cache_manifest.exists():
            try:
                from train_model.monthly_pooled import main as pooled_main
                status = pooled_main(["--revalidate-only", "--apply"])
                if status:
                    failures.append(f"pooled revalidation exited with status {status}")
            except BlockingIOError:
                print("[POOLED REVALIDATION] Another pooled maintenance run is active; skipping duplicate")
            except Exception as exc:
                failures.append(f"pooled revalidation: {exc}")
        else:
            print("[POOLED REVALIDATION] Initialize monthly pooled cache before scheduled checks")

    # The metrics fallback has its own validation and promotion state. Refresh
    # it on every scheduled weekly run, including weeks with no stale XGBoost
    # artifacts, so its validation artifact does not expire between runs.
    try:
        from predictive_model.metrics_fallback import train_metrics_fallback

        train_metrics_fallback()
    except Exception as exc:
        failures.append(f"metrics fallback: {exc}")
        print(f"[ERROR] Metrics fallback training failed: {exc}")

    if not due_by_symbol:
        print("[STALE INTRADAY RETRAIN] No primary models were due.")

    if failures:
        print("[STALE INTRADAY RETRAIN] Failures: " + "; ".join(failures))
        return 1

    print(
        "[STALE INTRADAY RETRAIN] Attempts complete. Promotion gates remain "
        "authoritative; rejected challengers do not replace active models."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
