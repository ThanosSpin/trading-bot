#!/usr/bin/env python3
"""Offline comparisons from explicit OHLCV snapshots; never promote a model.

Example:
  python evaluate_predictive_models.py --symbol SPY --mode daily \
    --data predictive_model/data_cache/SPY_3y_1d.parquet \
    --benchmark predictive_model/data_cache/SPY_3y_1d.parquet \
    --output research/model_validation/SPY_daily --save-challenger
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import joblib
import pandas as pd
import sklearn
import xgboost

from predictive_model.model_evaluation import promotion_decision
from predictive_model.policy_validation import train_binary_artifact


def read_bars(path):
    path = Path(path).resolve()
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{path}: expected a datetime index")
    return frame, {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "rows": len(frame), "first_bar": str(frame.index.min()), "last_bar": str(frame.index.max())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--mode", choices=("daily", "intraday", "intraday_mom", "intraday_mr"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-stage", action="store_true")
    parser.add_argument("--save-challenger", action="store_true")
    args = parser.parse_args(argv)
    from config import MODEL_DIR
    output = args.output.resolve()
    if output == Path(MODEL_DIR).resolve() or Path(MODEL_DIR).resolve() in output.parents:
        parser.error("Research output must be outside the production model directory")
    bars, source = read_bars(args.data)
    benchmark, benchmark_source = read_bars(args.benchmark)
    if bars.index.tz != benchmark.index.tz:
        raise ValueError("Asset and benchmark snapshots must use the same timezone")
    # Use their common history explicitly, rather than silently filling missing
    # benchmark history with neutral features.
    common_start, common_end = max(bars.index.min(), benchmark.index.min()), min(bars.index.max(), benchmark.index.max())
    bars = bars.loc[(bars.index >= common_start) & (bars.index <= common_end)]
    benchmark = benchmark.loc[benchmark.index <= common_end]
    print(f"Evaluating {args.symbol}/{args.mode}: {len(bars)} snapshot bars through {bars.index[-1]}", flush=True)
    provenance = {"data": source, "benchmark": benchmark_source,
                  "python": platform.python_version(), "sklearn": sklearn.__version__,
                  "xgboost": xgboost.__version__, "evaluation_start": str(common_start),
                  "evaluation_end": str(common_end), "evaluation_rows": len(bars)}
    root = Path(__file__).resolve().parent
    provenance["code_sha256"] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("evaluate_predictive_models.py", "predictive_model/policy_validation.py",
                     "predictive_model/features.py", "predictive_model/model_xgb.py",
                     "predictive_model/model_evaluation.py")}
    output.mkdir(parents=True, exist_ok=True)
    try:
        artifact = train_binary_artifact(bars, args.symbol.upper(), args.mode,
                                         not args.single_stage, benchmark_df=benchmark)
    except ValueError as error:
        (output / "failure.json").write_text(json.dumps({"status": "insufficient_evidence",
            "symbol": args.symbol.upper(), "mode": args.mode, "reason": str(error),
            "provenance": provenance}, indent=2) + "\n")
        print(f"Evaluation stopped: {error}", flush=True)
        return 1
    artifact["provenance"] = provenance
    comparisons = {"xgb": artifact["walk_forward_evaluation"], **artifact["model_comparisons"]}
    summary = {"symbol": artifact["symbol"], "mode": artifact["mode"],
               "trained_at": artifact["trained_at"], "target_event": artifact["target_event"],
               "min_move": artifact["min_move"], "provenance": provenance,
               "execution_scope": "fixed_horizon_close_to_close_research",
               "portfolio_replay_required": True,
               "comparisons": {name: evaluation["aggregate"] for name, evaluation in comparisons.items()},
               "holdout_comparisons": artifact["holdout_comparisons"],
               "holdout": artifact["holdout_evaluation"],
               "split_metadata": artifact["split_metadata"],
               "promotion_check": promotion_decision(artifact, None)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for name, evaluation in comparisons.items():
        pd.DataFrame(evaluation["predictions"]).to_csv(output / f"{name}_oof.csv", index=False)
    if args.save_challenger:
        joblib.dump(artifact, output / "challenger.pkl")
    for name, evaluation in comparisons.items():
        metrics = evaluation["aggregate"]
        print(f"{name:12s} Brier={metrics['brier_score']:.4f} skill={metrics['brier_skill_score']:.3f} "
              f"research_return={metrics['net_return']:.2%} trades={metrics['trade_count']}")
    print("Promotion eligibility:", summary["promotion_check"]["accepted"],
          "; ".join(summary["promotion_check"]["reasons"]))
    print(f"Saved research results: {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
