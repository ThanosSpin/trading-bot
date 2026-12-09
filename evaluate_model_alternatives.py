#!/usr/bin/env python3
"""Retrospective CatBoost/return-regression study; no broker or promotion calls.

This command deliberately labels the last historical period as exposed data.
It is not a new holdout and cannot establish forward trading performance.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from evaluate_predictive_models import read_bars
from predictive_model.policy_validation import (
    EVENT, EXTRA_TREES_PARAMS, RESEARCH_FAMILIES, RETURN_FAMILIES, RIDGE_ALPHA, RETURN_MARGIN_BPS, evaluate_policies,
    fit_policy, independent_trade_metrics, prepare_binary_problem,
    production_model_params, purge_before, score_policy,
)


def stress_existing_signals(records, costs=(10., 20., 30.)):
    """Change costs without refitting or reselecting thresholds on test data."""
    frame = pd.DataFrame(records)
    index = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True))
    ends = pd.Series(pd.to_datetime(frame.label_end, utc=True).to_numpy(), index=index)
    return {str(cost): independent_trade_metrics(frame.actual, frame.calibration_probability,
                frame.forward_return, frame.decision_score >= frame.threshold,
                index, ends, cost) for cost in costs}


def evaluate_one_family(problem, family, mode, cost_bps=10.):
    X, actual = problem["X"], problem["actual"]
    ends, returns = problem["label_end"], problem["returns"]
    historical_test = X.iloc[int(.8 * len(X)):]
    development = purge_before(X.iloc[:int(.8 * len(X))], ends, historical_test.index[0])
    params = production_model_params(mode)
    arguments = dict(model_params=params, mode=mode, training_target=problem["direction"],
                     movement_target=problem["movement"], max_features=min(30, X.shape[1]),
                     n_splits=4, gap_bars=1, holding_period_bars=problem["horizon_bars"],
                     cost_bps=cost_bps, families=(family,))
    evaluation = evaluate_policies(development, actual, returns,
                                   ends.reindex(development.index), **arguments)[family]
    policy = fit_policy(development, actual, problem["direction"], problem["movement"],
                        returns, ends.reindex(development.index), mode=mode, model_params=params,
                        max_features=min(30, X.shape[1]), family=family, cost_bps=cost_bps)
    metrics, records = score_policy(policy, historical_test, actual, returns, ends, mode, cost_bps)
    truth = np.array([record["actual"] for record in records])
    baseline = float(brier_score_loss(truth, np.full(len(truth), policy["baseline_probability"])))
    metrics.update(baseline_brier_score=baseline,
                   brier_skill_score=1 - metrics["brier_score"] / baseline if baseline else 0.)
    costs = sorted(set((float(cost_bps), 20., 30.)))
    result = {"status": "completed", "family": family,
        "target_event": EVENT, "score_kind": policy["score_kind"],
        "walk_forward": evaluation["aggregate"],
        "walk_forward_folds": evaluation["folds"],
        "historical_test": metrics,
        "historical_test_status": "exposed_retrospective_period_not_fresh_holdout",
        "historical_test_start": str(historical_test.index[0]),
        "historical_test_end": str(historical_test.index[-1]),
        "policy_split": policy["split_metadata"],
        "decision_threshold": policy["decision_threshold"],
        "threshold_units": "fractional_return" if family in RETURN_FAMILIES else "probability",
        "threshold_eligible": policy["threshold_optimization"]["eligible"],
        "walk_forward_cost_stress": stress_existing_signals(evaluation["predictions"], costs),
        "historical_test_cost_stress": stress_existing_signals(records, costs),
        "deployment_eligible": False,
        "deployment_reason": "Retrospective research only; new forward evidence and execution validation required"}
    return result, evaluation["predictions"], records


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_report(output, manifest, results):
    lines = ["# Alternative predictive models — retrospective study", "",
        "No production models were replaced. The final historical period has already been exposed to model development; it is not a fresh holdout. These are one-position, fixed-horizon, close-to-close research returns after assumed round-trip costs, not the live portfolio.", "",
        "Candidate settings were specified before this run. Ridge uses alpha=100 and fit-only median imputation/scaling. Extra Trees uses 300 trees, depth 4, minimum leaf size 20, half the features per split, no bootstrap, seed 42 and one worker, with fit-only median imputation. Return models use all valid forward returns (including neutral moves) and a separate calibration window for event probabilities. Entries require predicted return to cover costs plus a buffer selected only on the policy-tuning window. CatBoost uses 200 ordered trees of depth 3, learning rate 0.03 and L2 regularization 10, with chronological input order and one worker. No test-period hyperparameter search was performed.", "",
        "| Symbol | Candidate | Status | Walk-forward return | Historical test return | Walk-forward Brier skill | Return MSE skill |",
        "|---|---|---|---:|---:|---:|---:|"]
    for symbol, families in results.items():
        for family, result in families.items():
            if result["status"] != "completed":
                lines.append(f"| {symbol} | {family} | {result['status']} | — | — | — | — |")
                continue
            wf, test = result["walk_forward"], result["historical_test"]
            mse = f"{wf['return_mse_skill_score']:.3f}" if "return_mse_skill_score" in wf else "—"
            lines.append(f"| {symbol} | {family} | completed | {wf['net_return']:.2%} | {test['net_return']:.2%} | {wf['brier_skill_score']:.3f} | {mse} |")
    lines += ["", "Brier skill compares event probabilities with each fold's fit-only base rate; return MSE skill compares return forecasts with each fold's fit-only mean return. Positive skill is better; zero means no improvement. Return forecasts and event probabilities are stored separately. Cost stress at 20/30 basis points reuses the originally chosen signals and thresholds without retuning.", "",
              "## Availability and evidence limits", ""]
    for symbol, families in results.items():
        for family, result in families.items():
            if result["status"] != "completed":
                lines.append(f"- {symbol}/{family}: {result['reason']}")
    lines += ["", "Source snapshots, code hashes, runtime/dependency versions and predeclared settings are in manifest.json. Each completed candidate has saved walk-forward/test predictions, fold details, cost-stress results and any return-error metrics. Production defaults still use the original four comparison families. This command never promotes or saves an active trading artifact.", "",
        "A model that fails to improve consistently across assets, periods, forecast-error baselines and costs should not replace XGBoost. This study alone cannot validate a replacement; the next independent evidence must come from genuinely later data or forward paper outcomes.", ""]
    (output / "README.md").write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["SPY", "AAPL", "NVDA", "ABBV", "PLTR"])
    parser.add_argument("--mode", choices=("daily", "intraday", "intraday_mom", "intraday_mr"), default="daily")
    parser.add_argument("--families", nargs="+", choices=RESEARCH_FAMILIES, default=list(RESEARCH_FAMILIES))
    parser.add_argument("--data-dir", type=Path, default=Path("predictive_model/data_cache"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cost-bps", type=float, default=10.)
    args = parser.parse_args(argv)
    from config import MODEL_DIR
    output = args.output.resolve()
    if output == Path(MODEL_DIR).resolve() or Path(MODEL_DIR).resolve() in output.parents:
        parser.error("Research output must be outside the production model directory")
    if (output / "manifest.json").exists():
        parser.error("Use a new output directory to preserve the predeclared experiment")
    if args.cost_bps < 0 or not np.isfinite(args.cost_bps):
        parser.error("Cost must be a finite nonnegative number")
    source_paths = {}
    suffix = "3y_1d" if args.mode == "daily" else "60d_15m"
    for symbol in dict.fromkeys(["SPY", *[s.upper() for s in args.symbols]]):
        path = args.data_dir / f"{symbol}_{suffix}.parquet"
        source_paths[symbol] = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    root = Path(__file__).resolve().parent
    code = ["evaluate_model_alternatives.py", "evaluate_predictive_models.py",
            "predictive_model/policy_validation.py", "predictive_model/features.py", "predictive_model/model_xgb.py"]
    versions = {}
    for package in ("scikit-learn", "xgboost", "catboost", "numpy", "pandas"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    manifest = {"started_at": datetime.now(timezone.utc).isoformat(), "symbols": [s.upper() for s in args.symbols],
        "mode": args.mode, "families": args.families, "cost_bps": args.cost_bps,
        "cost_stress_bps": sorted(set((args.cost_bps, 20., 30.))),
        "split": "first_80_percent_purged_walk_forward_last_20_percent_exposed_historical_test",
        "target_event": EVENT, "ridge_alpha": RIDGE_ALPHA,
        "extra_trees": EXTRA_TREES_PARAMS,
        "return_margin_bps": RETURN_MARGIN_BPS,
        "catboost": {"iterations": 200, "depth": 3, "learning_rate": .03, "l2_leaf_reg": 10,
                     "has_time": True, "boosting_type": "Ordered", "random_seed": 42},
        "feature_selection": "classifier_fit_only_tree_gain_cap_30; linear_and_return_models_use_all_predictor_features",
        "python": platform.python_version(), "dependencies": versions,
        "sources": source_paths,
        "code_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in code},
        "deployment_eligible": False}
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "manifest.json", manifest)
    benchmark, _ = read_bars(source_paths["SPY"]["path"])
    results = {}
    for symbol in manifest["symbols"]:
        bars, _ = read_bars(source_paths[symbol]["path"])
        common_start, common_end = max(bars.index.min(), benchmark.index.min()), min(bars.index.max(), benchmark.index.max())
        bars = bars.loc[(bars.index >= common_start) & (bars.index <= common_end)]
        bench = benchmark.loc[benchmark.index <= common_end]
        problem = prepare_binary_problem(bars, symbol, args.mode, True, benchmark_df=bench)
        results[symbol] = {}
        for family in args.families:
            print(f"Evaluating {symbol}/{args.mode}/{family}", flush=True)
            if family == "catboost" and util.find_spec("catboost") is None:
                result = {"status": "dependency_unavailable", "reason": "CatBoost is not installed; package-server access is unavailable in this environment. No CatBoost result was generated."}
            else:
                try:
                    result, oof, historical = evaluate_one_family(problem, family, args.mode, args.cost_bps)
                    directory = output / f"{symbol}_{args.mode}" / family
                    directory.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(oof).to_csv(directory / "walk_forward_predictions.csv", index=False)
                    pd.DataFrame(historical).to_csv(directory / "historical_test_predictions.csv", index=False)
                    _write_json(directory / "summary.json", result)
                    print(f"  walk-forward={result['walk_forward']['net_return']:.2%}; historical test={result['historical_test']['net_return']:.2%}", flush=True)
                except ValueError as error:
                    result = {"status": "insufficient_evidence", "reason": str(error)}
            results[symbol][family] = result
            _write_json(output / "results.json", results)
    write_report(output, manifest, results)
    print(f"Research report: {output / 'README.md'}", flush=True)
    # Missing candidates are material to the requested study, even if others ran.
    return 0 if all(r["status"] == "completed" for families in results.values() for r in families.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
