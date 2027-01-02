"""Verify/reconstruct the two passing frozen CatBoost models; --apply installs them."""

import argparse
import fcntl
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile

import joblib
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
    make_windows,
    sample_symbols,
    select_regime,
)
from train_model.pooled_research_data import SECTORS
from train_model.test_pooled_holdout import (
    COST_BPS,
    assess_holdout,
    digest,
    holdout_window,
    preflight,
    write_json,
)

TARGETS = (
    ("intraday_mom__broader__catboost", "ABBV", "regular"),
    ("intraday_mr__five__catboost", "SPY", "regular"),
)


def verify_inputs(panel_path, benchmark_path, now):
    benchmark_path = Path(benchmark_path).resolve()
    root = benchmark_path.parent / "reserved_holdout"
    state = json.loads((root / "run.json").read_text())
    frozen = state["frozen"]
    if (
        digest(panel_path) != frozen["panel_sha256"]
        or digest(benchmark_path) != frozen["benchmark_sha256"]
    ):
        raise ValueError("Frozen holdout panel/reference changed")
    code_root = Path(__file__).resolve().parents[1]
    for name, value in frozen["code_sha256"].items():
        if digest(code_root / name) != value:
            raise ValueError(f"Original holdout evaluation code changed: {name}")
    from importlib.metadata import version

    for name, value in frozen["packages"].items():
        if version(name) != value:
            raise ValueError(f"Holdout package version changed: {name}")
    bundle = joblib.load(panel_path)
    benchmark = json.loads(benchmark_path.read_text())
    items = preflight(bundle, benchmark, benchmark_path)
    prepared = []
    for key, symbol, scope in TARGETS:
        item = next(
            x
            for x in items
            if (x["key"], x["symbol"], x["scope"]) == (key, symbol, scope)
        )
        frozen_source = next(
            x
            for x in frozen["shortlist"]
            if (x["key"], x["symbol"], x["scope"]) == (key, symbol, scope)
        )
        if item["source_sha256"] != frozen_source["source_sha256"]:
            raise ValueError("Selected development source changed")
        report_key = f"{key}__{symbol}__{scope}"
        path = root / f"{report_key}.json"
        if state["completed"].get(report_key) != digest(path):
            raise ValueError("Holdout result is incomplete or changed")
        report = json.loads(path.read_text())
        rows = pd.DataFrame(report["predictions"])
        rows["timestamp"] = pd.to_datetime(rows.timestamp, utc=True)
        rows["label_end"] = pd.to_datetime(rows.label_end, utc=True)
        if (
            report["cost_bps"] != COST_BPS
            or report["symbol"] != symbol
            or report["scope"] != "regular"
        ):
            raise ValueError("Holdout identity/cost/scope mismatch")
        reassessment = assess_holdout(
            report["metrics"], rows, report["candidate"].split("__")[0], "regular"
        )
        if not report["assessment"]["accepted"] or not reassessment["accepted"]:
            raise ValueError(f"Holdout did not pass: {report_key}")
        age = (now - rows.label_end.max()).total_seconds() / 86400
        if age < -15 / 1440 or age > 7:
            raise ValueError(
                "Promotion requires holdout validation data no older than seven days"
            )
        item.update(holdout=report, holdout_path=path, holdout_sha256=digest(path))
        prepared.append(item)
    return prepared


def reconstruct(item, now):
    source = item["source"]
    mode, symbol = source["mode"], item["symbol"]
    panel, features = item["panel"], item["features"]
    report = item["holdout"]
    window = holdout_window(panel, item["plan"])
    if json.loads(json.dumps(window, default=str)) != report["window"]:
        raise ValueError("Frozen holdout fit window changed")
    selected = select_regime(panel, mode, source["regime_thresholds"])
    fit, cal, threshold, test = make_windows(
        selected, window, source["training_symbols"]
    )
    cal = sample_symbols(cal, mode)
    classifier = _fit_estimator(
        "catboost",
        source["model_params"],
        fit[features],
        fit.actual,
        cal[features],
        cal.actual,
    )
    model = CalibratedClassifierCV(
        FrozenEstimator(classifier), method="sigmoid", ensemble=False, n_jobs=1
    )
    model.fit(cal[features], cal.actual)
    threshold = sample_symbols(threshold, mode)
    threshold = threshold.loc[threshold.symbol.eq(symbol)]
    choice = optimize_cost_aware_threshold(
        threshold.actual.to_numpy(),
        model.predict_proba(threshold[features])[:, 1],
        threshold.forward_return.to_numpy(),
        cost_bps=COST_BPS,
        periods_per_year=252 * 26 // 4,
        minimum_trades=5,
        trade_accounting="independent_horizons",
    )
    if (
        not choice["eligible"]
        or not report["threshold_selection"]["eligible"]
        or abs(
            choice["best_threshold"] - report["threshold_selection"]["best_threshold"]
        )
        > 1e-12
    ):
        raise ValueError("Reconstructed pre-holdout threshold differs")
    test = sample_symbols(test, mode)
    test = test.loc[test.symbol.eq(symbol) & test.session.eq("regular")]
    expected = pd.DataFrame(report["predictions"])
    expected["timestamp"] = pd.to_datetime(expected.timestamp, utc=True)
    if list(pd.to_datetime(test.timestamp, utc=True)) != list(expected.timestamp):
        raise ValueError("Frozen holdout replay rows differ")
    probabilities = model.predict_proba(test[features])[:, 1]
    if not np.allclose(
        probabilities, expected.probability.to_numpy(), rtol=0, atol=1e-10
    ):
        raise ValueError("Reconstructed model differs from the tested frozen model")
    metrics = report["metrics"]
    validation_end = pd.to_datetime(expected.label_end, utc=True).max()
    regular = dict(
        accepted=True,
        samples=len(expected),
        sessions=report["assessment"]["sessions"],
        brier_score=metrics["brier_score"],
        baseline_brier=metrics["baseline_brier_score"],
        roc_auc=float(roc_auc_score(expected.actual, expected.probability)),
        trading=metrics,
        validation_data_through=validation_end.isoformat(),
        data_age_days=(now - validation_end).total_seconds() / 86400,
        reasons=[],
        validation_status="passed",
        performance_suspended=False,
        validation_method="frozen_reserved_holdout_confirmation",
    )
    scopes = {
        "regular": dict(
            accepted=True, reasons=["Passed development and reserved holdout"]
        ),
        "premarket": dict(accepted=False, reasons=["Explicitly disabled"]),
        "after_hours": dict(accepted=False, reasons=["Explicitly disabled"]),
    }
    artifact = dict(
        model=model,
        base_model=classifier,
        model_family="catboost",
        symbol=symbol,
        mode=mode,
        feature_contract=CONTRACT,
        features=features,
        feature_schema={"features": features, "feature_count": len(features)},
        pooled_regime_thresholds=source["regime_thresholds"],
        sector_symbol=SECTORS[symbol],
        allowed_sessions=["regular"],
        calibrated=True,
        num_classes=2,
        target_type="binary",
        target_contract_version=3,
        target_min_move=0.001,
        target_horizon="60min",
        target_horizon_bars=4,
        decision_threshold=choice["best_threshold"],
        artifact_decision_threshold=choice["best_threshold"],
        threshold_optimization=choice,
        feature_importance={"top_features": []},
        trained_at=report["fit_label_end_max"],
        training_data_through=report["fit_label_end_max"],
        training_completed_at=now.isoformat(),
        validated_through=validation_end.isoformat(),
        promotion_evaluation={
            "accepted": True,
            "session_approval_version": 1,
            "scopes": scopes,
        },
        champion_revalidation={
            "version": 1,
            "checked_at": now.isoformat(),
            "scopes": {"regular": regular},
        },
        extended_hours_trained=False,
        metrics=metrics,
        walk_forward_evaluation=source["per_symbol"][symbol]["evaluation"],
        pooled_promotion={
            "holdout_sha256": item["holdout_sha256"],
            "source_sha256": item["source_sha256"],
            "cost_bps": COST_BPS,
            "cohort": source["training_symbols"],
            "replay_max_error": float(
                np.max(np.abs(probabilities - expected.probability.to_numpy()))
            ),
            "integration_note": "Live daily/intraday blending, sizing and risk rules remain in effect; holdout tested the standalone model.",
        },
    )
    return artifact, test[features].iloc[[-1]]


def install(artifacts, model_dir, now, expected_active_files=None):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "pooled_promotion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if expected_active_files is not None:
            for filename, expected in expected_active_files.items():
                active = model_dir / filename
                actual = digest(active) if active.exists() else None
                if actual != expected:
                    raise ValueError(
                        "Incumbent changed before installation; keeping current files"
                    )
        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        from uuid import uuid4

        backup = model_dir / "promotion_backups" / f"pooled_{stamp}_{uuid4().hex[:8]}"
        backup.mkdir(parents=True, exist_ok=False)
        manifest = {"backup_dir": str(backup.resolve()), "models": []}
        with tempfile.TemporaryDirectory(
            prefix=".pooled_stage_", dir=model_dir
        ) as stage:
            pending = []
            for artifact, example in artifacts:
                filename = f"{artifact['symbol']}_{artifact['mode']}_xgb.pkl"
                target = model_dir / filename
                staged = Path(stage) / filename
                joblib.dump(artifact, staged)
                loaded = joblib.load(staged)
                np.testing.assert_allclose(
                    loaded["model"].predict_proba(example),
                    artifact["model"].predict_proba(example),
                    rtol=0,
                    atol=1e-12,
                )
                old = backup / filename
                if target.exists():
                    shutil.copy2(target, old)
                manifest["models"].append(
                    dict(
                        target=str(target.resolve()),
                        previous=str(old.resolve()) if old.exists() else None,
                        previous_sha256=digest(old) if old.exists() else None,
                        installed_sha256=digest(staged),
                    )
                )
                pending.append((staged, target, old))
            write_json(backup / "manifest.json", manifest)
            replaced = []
            try:
                for staged, target, old in pending:
                    staged.replace(target)
                    replaced.append((target, old))
            except BaseException:
                for target, old in reversed(replaced):
                    if old.exists():
                        shutil.copy2(old, target)
                    else:
                        target.unlink(missing_ok=True)
                raise
        print(f"[POOLED PROMOTION BACKUP] {backup.resolve()}", flush=True)
        for entry in manifest["models"]:
            print(f"[POOLED PROMOTED] {entry['target']} regular-hours only", flush=True)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    now = pd.Timestamp(datetime.now(timezone.utc))
    items = verify_inputs(args.panel, args.benchmark, now)
    built = []
    for item in items:
        built.append(reconstruct(item, now))
        print(
            f"[POOLED PROMOTION VERIFIED] {item['symbol']}/{item['source']['mode']} "
            f"CatBoost regular; frozen predictions reproduced",
            flush=True,
        )
    if args.apply:
        from config import MODEL_DIR

        install(built, MODEL_DIR, now)
    else:
        print("[POOLED PROMOTION] Verification only. --apply installs both artifacts.")


if __name__ == "__main__":
    main()
