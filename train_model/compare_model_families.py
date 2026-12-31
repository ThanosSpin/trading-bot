"""Compare calibrated model families on an existing research dataset.

Supports daily, intraday_mr and intraday_mom. No downloads or active model writes.
Only load joblib datasets you created or trust.
"""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from predictive_model.model_evaluation import evaluate_walk_forward, promotion_decision

FAMILIES = ("catboost", "ridge", "xgboost", "random_forest")
MODES = ("daily", "intraday", "intraday_mr", "intraday_mom")


def load_dataset(path):
    saved = joblib.load(path)
    contract = saved.get("dataset_contract_version")
    if contract == 2:
        inputs = {
            k: v
            for k, v in saved.items()
            if k not in {"dataset_contract_version", "symbol", "regime_config"}
        }
    elif contract == 3:
        inputs = dict(saved["evaluation_inputs"])
    else:
        raise ValueError(
            "Requires a prepared research dataset with contract version 2 or 3"
        )
    symbol = saved.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Dataset must identify its symbol")
    if inputs.get("mode") not in MODES:
        raise ValueError(f"Dataset mode must be one of {MODES}")
    return symbol, inputs


def compare(inputs, families=FAMILIES):
    results = {}
    expected = None
    for family in dict.fromkeys(families):
        if family not in FAMILIES:
            raise ValueError(f"Unsupported comparison family: {family}")
        try:
            evaluation = evaluate_walk_forward(
                **copy.deepcopy(inputs), estimator_family=family
            )
            keys = [
                (r["timestamp"], r["fold"], r["actual"])
                for r in evaluation["predictions"]
            ]
            if expected is not None and keys != expected:
                raise ValueError("Candidate evaluation timestamps/labels do not match")
            expected = keys
            assessment = promotion_decision(
                {"mode": inputs["mode"], "walk_forward_evaluation": evaluation}, None
            )
            results[family] = {"evaluation": evaluation, "assessment": assessment}
        except Exception as exc:
            results[family] = {"error": f"{type(exc).__name__}: {exc}"}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--families", nargs="+", choices=FAMILIES, default=list(FAMILIES)
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/model_family_comparison")
    )
    args = parser.parse_args()
    symbol, inputs = load_dataset(args.dataset)
    results = compare(inputs, args.families)
    for family, result in results.items():
        if "error" in result:
            print(f"[FAMILY FAILED] {family}: {result['error']}")
        else:
            print(
                f"[FAMILY COMPARISON] {symbol}/{inputs['mode']}/{family}: "
                f"{result['evaluation']['aggregate']}"
            )
            print(f"[FAMILY ASSESSMENT] {family}: {result['assessment']}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Symbol belongs to dataset metadata, not to the report's filesystem path.
    output = args.output_dir / f"families_{stamp}.json"
    output.write_text(
        json.dumps(
            {
                "symbol": symbol,
                "mode": inputs["mode"],
                "created_at": stamp,
                "dataset": str(args.dataset.resolve()),
                "deployment": "research_only",
                "cost_bps": inputs.get("cost_bps", 10.0),
                "selection_note": "Confirm selection on later untouched data before deployment",
                "candidates": results,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    print(f"[FAMILY REPORT] {output.resolve()}")
    return int(any("error" in result for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
