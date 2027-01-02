"""Confirm the four frozen pooled candidates on the original reserved holdout.

Read-only market research: no downloads, orders or active-model installation.
Successful results are reused on --resume; they are never fitted/scored again.
"""

import argparse
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from predictive_model.model_evaluation import _fit_estimator, economic_promotion_reasons
from train_model.pooled_model_evaluation import (
    MODEL_PARAMS,
    calendar_plan,
    make_windows,
    sample_symbols,
    score,
    select_regime,
    validate_panel,
)
from train_model.pooled_research_data import BROAD_SYMBOLS, EVALUATION_SYMBOLS

SHORTLIST = (
    ("daily__broader__catboost", "PLTR", "daily"),
    ("intraday_mom__broader__ridge", "AAPL", "regular"),
    ("intraday_mom__broader__catboost", "ABBV", "regular"),
    ("intraday_mr__five__catboost", "SPY", "regular"),
)
COST_BPS = 10.0


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def original_plan(panel, saved):
    plan = calendar_plan(panel, n_splits=len(saved["folds"]))
    # Verify every original boundary rather than creating a different holdout.
    if json.loads(json.dumps(plan, default=str)) != saved:
        raise ValueError("Saved panel calendar differs from the original benchmark")
    return plan


def holdout_window(panel, plan):
    common = None
    for symbol in EVALUATION_SYMBOLS:
        index = pd.DatetimeIndex(
            panel.loc[panel.symbol.eq(symbol), "timestamp"]
        ).sort_values()
        common = index if common is None else common.intersection(index)
    prior = common[(common >= plan["routing_end"]) & (common < plan["holdout_start"])]
    if len(prior) < 80:
        raise ValueError(
            "Insufficient pre-holdout calendar for the frozen split policy"
        )
    return dict(
        fold=1,
        fit_start=plan["routing_end"],
        calibration_start=prior[int(len(prior) * 0.6)],
        threshold_start=prior[int(len(prior) * 0.8)],
        test_start=plan["holdout_start"],
        test_end=panel.label_end.max() + pd.Timedelta(nanoseconds=1),
    )


def preflight(bundle, benchmark, benchmark_path):
    if (
        bundle.get("dataset_contract_version") != 4
        or benchmark.get("dataset_contract_version") != 4
    ):
        raise ValueError("Requires the original contract-4 panel and benchmark")
    if (
        float(bundle.get("cost_bps", -1)) != COST_BPS
        or float(benchmark.get("cost_bps", -1)) != COST_BPS
    ):
        raise ValueError("The frozen cost is 10 bps")
    if (
        tuple(bundle.get("training_symbols", ())) != BROAD_SYMBOLS
        or tuple(bundle.get("evaluation_symbols", ())) != EVALUATION_SYMBOLS
    ):
        raise ValueError("Panel universe differs from the agreed cohorts")
    if benchmark.get("cohorts") != {
        "five": list(EVALUATION_SYMBOLS),
        "broader": list(BROAD_SYMBOLS),
    }:
        raise ValueError("Benchmark cohorts differ")
    if bundle.get("request") != benchmark.get("history_request") or bundle.get(
        "coverage"
    ) != benchmark.get("coverage"):
        raise ValueError("Panel request/coverage differs from the original benchmark")
    if benchmark.get("final_holdout") != "reserved_unscored":
        raise ValueError("Reference benchmark must reserve an unscored holdout")
    if (
        benchmark.get("calibration_population") != "fixed_five"
        or benchmark.get("threshold_selection") != "per_symbol_fixed_five"
    ):
        raise ValueError("Original calibration/threshold policy differs")
    prepared = []
    for key, symbol, scope in SHORTLIST:
        path = Path(benchmark["candidates"][key])
        if not path.is_file():
            path = benchmark_path.parent / path.name
        source = json.loads(path.read_text())
        mode, cohort, family = key.split("__")
        training_symbols = BROAD_SYMBOLS if cohort == "broader" else EVALUATION_SYMBOLS
        if (
            source.get("mode") != mode
            or source.get("family") != family
            or tuple(source.get("training_symbols", ())) != training_symbols
        ):
            raise ValueError(f"Candidate metadata changed: {key}")
        if source.get("model_params") != MODEL_PARAMS:
            raise ValueError(
                f"Candidate model settings differ from the frozen research defaults: {key}"
            )
        assessment = source["per_symbol"][symbol]["assessment"]
        if not assessment["accepted"] or (
            scope != "daily" and not assessment["scopes"][scope]["accepted"]
        ):
            raise ValueError(
                f"Shortlisted development scope did not pass: {key}/{symbol}/{scope}"
            )
        raw_mode = "daily" if mode == "daily" else "intraday"
        panel, features = bundle["panels"][raw_mode], bundle["features"][raw_mode]
        validate_panel(panel, features, BROAD_SYMBOLS)
        plan = original_plan(panel, benchmark["plans"][mode])
        if source.get("regime_thresholds") is None or (
            mode != "daily" and not source["regime_thresholds"]
        ):
            raise ValueError("Missing frozen routing thresholds")
        # Original reports predate panel fingerprints. Verify all recorded source
        # target outcomes as well as request, coverage and calendar provenance.
        lookup = panel.loc[panel.symbol.eq(symbol)].set_index("timestamp")
        for row in source["per_symbol"][symbol]["evaluation"]["predictions"]:
            stamp = pd.Timestamp(row["timestamp"])
            if stamp >= plan["holdout_start"] or stamp not in lookup.index:
                raise ValueError(
                    "Development predictions overlap holdout or differ from panel"
                )
            actual = lookup.loc[stamp]
            if actual.label_end >= plan["holdout_start"]:
                raise ValueError("Development label endpoint overlaps holdout")
            if int(actual.actual) != int(row["actual"]) or not np.isclose(
                float(actual.forward_return),
                float(row["forward_return"]),
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError(
                    "Source development labels/returns differ from the panel"
                )
        prepared.append(
            dict(
                key=key,
                symbol=symbol,
                scope=scope,
                source=source,
                panel=panel,
                features=features,
                plan=plan,
                source_sha256=digest(path),
            )
        )
    return prepared


def assess_holdout(metrics, rows, mode, scope):
    reasons = [
        reason.replace("fold-local", "pre-holdout training").replace(
            "walk-forward", "holdout"
        )
        for reason in economic_promotion_reasons(metrics, mode)
    ]
    minimum_trades = 20 if mode == "daily" else 10
    minimum_samples = 0 if scope == "daily" else (100 if scope == "regular" else 20)
    sessions = len(
        pd.DatetimeIndex(rows.timestamp)
        .tz_convert("America/New_York")
        .normalize()
        .unique()
    )
    if len(rows) < minimum_samples:
        reasons.append(f"only {len(rows)} holdout samples; need {minimum_samples}")
    if mode != "daily" and sessions < 8:
        reasons.append(f"only {sessions} holdout sessions; need 8")
    sufficient = (
        metrics["trade_count"] >= minimum_trades
        and len(rows) >= minimum_samples
        and (mode == "daily" or sessions >= 8)
    )
    return dict(
        accepted=not reasons,
        evidence_sufficient=sufficient,
        status=(
            "passed"
            if not reasons
            else ("failed" if sufficient else "insufficient_evidence")
        ),
        reasons=reasons,
        samples=len(rows),
        sessions=sessions,
        minimum_trades=minimum_trades,
        minimum_samples=minimum_samples,
        minimum_sessions=0 if mode == "daily" else 8,
        development_fold_requirement="verified in original benchmark; this is one holdout period",
        production_promotion=False,
    )


def evaluate_holdout(item):
    source, panel, features, plan = (
        item[name] for name in ("source", "panel", "features", "plan")
    )
    mode, family = source["mode"], source["family"]
    symbol, scope = item["symbol"], item["scope"]
    selected = select_regime(panel, mode, source["regime_thresholds"])
    window = holdout_window(panel, plan)
    fit, cal, threshold, test = make_windows(
        selected, window, source["training_symbols"]
    )
    cal = sample_symbols(cal, mode)
    if (
        len(fit) < 50
        or len(cal) < 20
        or fit.actual.nunique() != 2
        or cal.actual.nunique() != 2
    ):
        raise ValueError("Insufficient pre-holdout fit/calibration rows or classes")
    if set(source["training_symbols"]) - set(fit.symbol):
        raise ValueError("Some frozen cohort symbols have no fit rows")
    # This is the same fit/calibration/threshold policy as development. The
    # numerical threshold may update using pre-holdout data only, then stays fixed.
    classifier = _fit_estimator(
        family,
        source["model_params"],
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
    threshold = threshold.loc[threshold.symbol.eq(symbol)].copy()
    test = sample_symbols(test, mode)
    test = test.loc[test.symbol.eq(symbol) & test.session.eq(scope)].copy()
    if threshold.empty or test.empty:
        raise ValueError("No threshold-selection or selected-scope holdout rows")
    threshold["probability"] = calibrated.predict_proba(threshold[features])[:, 1]
    from predictive_model.model_evaluation import optimize_cost_aware_threshold

    choice = optimize_cost_aware_threshold(
        threshold.actual.to_numpy(),
        threshold.probability.to_numpy(),
        threshold.forward_return.to_numpy(),
        cost_bps=COST_BPS,
        periods_per_year=252 if mode == "daily" else 252 * 26 // 4,
        minimum_trades=3 if mode == "daily" else 5,
        trade_accounting="held_position" if mode == "daily" else "independent_horizons",
    )
    test["probability"] = calibrated.predict_proba(test[features])[:, 1]
    test["calibration_probability"] = test.probability
    baseline = fit.loc[fit.symbol.eq(symbol), "actual"]
    if baseline.empty:
        raise ValueError("Missing target-symbol training-prevalence baseline")
    test["baseline_probability"] = float(baseline.mean())
    test["threshold"] = choice["best_threshold"]
    test["trade_enabled"] = bool(choice["eligible"])
    test["threshold_eligible"] = bool(choice["eligible"])
    test["fold"] = 1
    metrics = score(test, COST_BPS, mode)
    always_long = test.copy()
    always_long["probability"] = always_long["calibration_probability"] = 1.0
    always_long["threshold"] = 0.5
    reference = score(always_long, COST_BPS, mode)
    baseline_metrics = {
        key: reference[key]
        for key in ("net_return", "profit_factor", "max_drawdown", "trade_count")
    }
    assessment = assess_holdout(metrics, test, mode, scope)
    return dict(
        candidate=item["key"],
        symbol=symbol,
        scope=scope,
        kind="single_reserved_holdout",
        deployment="research_only",
        cost_bps=COST_BPS,
        window=window,
        features=features,
        model_params=source["model_params"],
        fitted_estimator_settings=classifier.get_params(),
        frozen_regime_thresholds=source["regime_thresholds"],
        fit_rows=len(fit),
        calibration_rows=len(cal),
        threshold_rows=len(threshold),
        fit_symbols=fit.groupby("symbol").size().to_dict(),
        calibration_symbols=sorted(cal.symbol.unique()),
        fit_label_end_max=str(fit.label_end.max()),
        calibration_label_end_max=str(cal.label_end.max()),
        threshold_label_end_max=str(threshold.label_end.max()),
        holdout_feature_start=str(test.timestamp.min()),
        holdout_label_end=str(test.label_end.max()),
        threshold_selection=choice,
        threshold_fixed_during_holdout=True,
        metrics=metrics,
        assessment=assessment,
        reference_baselines=dict(
            always_long_on_evaluation_rows=baseline_metrics,
            cash_net_return=0.0,
            description="Daily: contiguous close-to-close buy-and-hold on available evaluation rows; intraday: one round trip per sampled forecast. No allocation simulation.",
        ),
        predictions=test[
            [
                "timestamp",
                "label_end",
                "symbol",
                "session",
                "actual",
                "forward_return",
                "probability",
                "calibration_probability",
                "baseline_probability",
                "threshold",
                "trade_enabled",
                "threshold_eligible",
                "fold",
            ]
        ].to_dict("records"),
    )


def display(key, result):
    if "error" in result:
        print(f"[HOLDOUT FAILED] {key}: {result['error']}", flush=True)
    else:
        print(f"[HOLDOUT RESULT] {key}: {result['metrics']}", flush=True)
        print(f"[HOLDOUT ASSESSMENT] {key}: {result['assessment']}", flush=True)
        print(f"[HOLDOUT BASELINE] {key}: {result['reference_baselines']}", flush=True)


def run(panel_path, benchmark_path, resume=False):
    panel_path, benchmark_path = (
        Path(panel_path).resolve(),
        Path(benchmark_path).resolve(),
    )
    bundle, benchmark = joblib.load(panel_path), json.loads(benchmark_path.read_text())
    prepared = preflight(bundle, benchmark, benchmark_path)
    # Check optional dependency before creating a record of a holdout run.
    from catboost import CatBoostClassifier  # noqa: F401

    packages = {}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "catboost"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "missing"
    code_root = Path(__file__).resolve().parents[1]
    code_files = (
        "train_model/test_pooled_holdout.py",
        "train_model/pooled_model_evaluation.py",
        "predictive_model/model_evaluation.py",
        "predictive_model/time_features.py",
    )
    frozen = dict(
        version=1,
        panel_sha256=digest(panel_path),
        benchmark_sha256=digest(benchmark_path),
        shortlist=[
            dict(
                key=x["key"],
                symbol=x["symbol"],
                scope=x["scope"],
                source_sha256=x["source_sha256"],
            )
            for x in prepared
        ],
        code_sha256={name: digest(code_root / name) for name in code_files},
        packages=packages,
        cost_bps=COST_BPS,
    )
    output = benchmark_path.parent / "reserved_holdout"
    output.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This reserved holdout run is already active") from exc
        state_path = output / "run.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state["frozen"] != frozen:
                raise ValueError(
                    "Frozen holdout inputs/code/settings changed; refusing a new test"
                )
            if not resume:
                raise ValueError(
                    "Holdout run already recorded; --resume only reuses successes/retries incomplete work"
                )
        else:
            if resume:
                raise ValueError(
                    "No holdout state to resume; run without --resume initially"
                )
            state = dict(
                frozen=frozen,
                completed={},
                panel=str(panel_path),
                benchmark=str(benchmark_path),
            )
            write_json(state_path, state)
        summary = []
        for item in prepared:
            key = f"{item['key']}__{item['symbol']}__{item['scope']}"
            path = output / f"{key}.json"
            if state["completed"].get(key):
                result = json.loads(path.read_text())
                if state["completed"][key] != digest(path):
                    raise ValueError("Saved successful holdout report changed")
            else:
                try:
                    print(
                        f"[HOLDOUT START] {key}: start={item['plan']['holdout_start']}",
                        flush=True,
                    )
                    result = evaluate_holdout(item)
                    write_json(path, result)
                    pd.DataFrame(result["predictions"]).to_csv(
                        path.with_suffix(".csv"), index=False
                    )
                    state["completed"][key] = digest(path)
                    write_json(state_path, state)
                except Exception as exc:
                    result = dict(error=f"{type(exc).__name__}: {exc}")
                    write_json(path, result)
            display(key, result)
            if "error" in result:
                summary.append(
                    dict(candidate=key, status="error", error=result["error"])
                )
            else:
                summary.append(
                    dict(
                        candidate=key,
                        status=result["assessment"]["status"],
                        accepted=result["assessment"]["accepted"],
                        trades=result["metrics"]["trade_count"],
                        net_return=result["metrics"]["net_return"],
                        profit_factor=result["metrics"]["profit_factor"],
                        max_drawdown=result["metrics"]["max_drawdown"],
                        brier_score=result["metrics"]["brier_score"],
                        baseline_brier=result["metrics"]["baseline_brier_score"],
                    )
                )
        pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
        write_json(
            output / "holdout.json",
            dict(
                frozen=frozen,
                results=summary,
                deployment="research_only",
                periods=1,
                production_promotion=False,
            ),
        )
        print(f"[HOLDOUT REPORT] {(output/'holdout.json').resolve()}", flush=True)
        return int(any(row["status"] == "error" for row in summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    return run(args.panel, args.benchmark, args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
