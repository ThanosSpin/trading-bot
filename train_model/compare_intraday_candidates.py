"""Compare ABBV momentum candidates without installing an active artifact.

Run with BOT_ENV=live python -m train_model.compare_intraday_candidates.
The report supports research selection. Confirm the selected approach on later,
untouched observations before promoting it.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="Reuse an exported evaluation dataset")
    source.add_argument("--snapshot", type=Path, help="Use raw ABBV/SPY bars from the row audit")
    parser.add_argument("--feature-set", choices=["compact", "full"], default="compact")
    parser.add_argument("--history-source", choices=["yahoo", "alpaca"], default="yahoo")
    parser.add_argument("--history-days", type=int)
    parser.add_argument("--feed", choices=["sip", "iex"], default="sip")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/intraday_comparison"))
    from predictive_model.model_evaluation import SUPPORTED_ESTIMATORS
    parser.add_argument("--families", nargs="+", choices=SUPPORTED_ESTIMATORS,
                        default=["xgboost", "logistic"])
    args = parser.parse_args()
    from predictive_model.model_evaluation import evaluate_walk_forward, promotion_decision
    from train_model.research_history import COMPACT_FEATURES, load_research_inputs
    from train_model.audit_intraday_rows import describe

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.dataset or args.output_dir / f"ABBV_intraday_mom_{stamp}.joblib"
    history_summary = None
    raw_snapshot = args.snapshot
    if args.dataset is None:
        from predictive_model.model_xgb import train_model
        from train_model.retrain_model import (
            USE_MULTICLASS, USE_TWO_STAGE,
        )
        if USE_MULTICLASS:
            raise ValueError("This comparison requires the binary/two-stage pipeline")
        if args.snapshot:
            raw = joblib.load(args.snapshot)
            if raw.get("symbol") != "ABBV":
                raise ValueError("Raw snapshot must belong to ABBV")
            data, benchmark = raw["bars"], raw["benchmark"]
        else:
            raw = load_research_inputs(args.history_source, args.history_days, args.feed)
            data, benchmark = raw["bars"], raw["benchmark"]
            raw_snapshot = args.output_dir / f"ABBV_{stamp}_raw.joblib"
            joblib.dump(raw, raw_snapshot)
        if data is None or data.empty or benchmark is None or benchmark.empty:
            raise ValueError("ABBV and SPY intraday data are required")
        history_summary = {"asset": describe(data), "benchmark": describe(benchmark),
                           "source": data.attrs.get("data_source", "unknown"),
                           "request": raw.get("history_request")}
        print(f"[COMPARISON HISTORY] {history_summary}")
        # train_model returns an in-memory object. No save/promotion is called.
        train_model(data, "ABBV", mode="intraday_mom", use_multiclass=False,
                    use_two_stage=USE_TWO_STAGE, benchmark_df=benchmark,
                    evaluation_dataset_path=str(dataset_path), export_evaluation_only=True,
                    evaluation_feature_names=list(COMPACT_FEATURES) if args.feature_set == "compact" else None)

    inputs = joblib.load(dataset_path)
    if inputs.pop("dataset_contract_version", None) != 2:
        raise ValueError("Old comparison dataset predates target/regime fixes; fetch a new dataset")
    regime_config = inputs.pop("regime_config", None)
    if inputs.pop("symbol", None) != "ABBV":
        raise ValueError("Comparison dataset must belong to ABBV")
    if inputs.get("mode") != "intraday_mom":
        raise ValueError("Comparison dataset must use intraday_mom")
    if args.dataset and args.feature_set == "full" and set(inputs["X"].columns) == set(COMPACT_FEATURES):
        raise ValueError("Compact dataset cannot supply the full feature set; use a raw snapshot")
    if args.feature_set == "compact":
        missing = set(COMPACT_FEATURES) - set(inputs["X"].columns)
        if missing:
            raise ValueError(f"Compact features unavailable: {sorted(missing)}")
        inputs["X"] = inputs["X"].loc[:, list(COMPACT_FEATURES)].copy()
        inputs["max_features"] = len(COMPACT_FEATURES)
    print(f"[COMPARISON FEATURES] profile={args.feature_set} count={len(inputs['X'].columns)}")
    results = {}
    for family in dict.fromkeys(args.families):
        try:
            evaluation = evaluate_walk_forward(**inputs, estimator_family=family)
            artifact = {"mode": "intraday_mom", "walk_forward_evaluation": evaluation}
            assessment = promotion_decision(artifact, None)
            results[family] = {"evaluation": evaluation, "session_assessment": assessment}
            print(f"[COMPARISON] {family}: {evaluation['aggregate']}")
            for session, result in assessment["scopes"].items():
                print(f"[COMPARISON SESSION] {family}/{session}: "
                      f"accepted={result['accepted']} reasons={result['reasons']}")
        except Exception as exc:
            results[family] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[COMPARISON FAILED] {family}: {exc}")
    successful = [result["evaluation"] for result in results.values() if "evaluation" in result]
    if successful:
        expected = [(r["timestamp"], r["fold"], r["actual"])
                    for r in successful[0]["predictions"]]
        for evaluation in successful[1:]:
            if expected != [(r["timestamp"], r["fold"], r["actual"])
                            for r in evaluation["predictions"]]:
                raise ValueError("Candidate evaluation timestamps/labels do not match")
    report = {
        "symbol": "ABBV", "mode": "intraday_mom", "created_at": stamp,
        "dataset": str(dataset_path.resolve()), "deployment": "research_only",
        "regime_config": regime_config, "dataset_contract_version": 2,
        "raw_snapshot": str(raw_snapshot) if raw_snapshot else None,
        "history": history_summary, "feature_set": args.feature_set,
        "features": list(inputs["X"].columns),
        "selection_note": "Confirm any selected approach on later untouched data before deployment",
        "candidates": results,
    }
    path = args.output_dir / f"ABBV_intraday_mom_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"[COMPARISON REPORT] {path.resolve()}")
    return 1 if any("error" in result for result in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
