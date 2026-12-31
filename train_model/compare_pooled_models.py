"""Research-only four-family x two-cohort x daily/MR/momentum benchmark."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from train_model.compare_model_families import FAMILIES
from train_model.pooled_model_evaluation import (
    calendar_plan,
    evaluate_pooled,
    validate_panel,
)
from train_model.pooled_research_data import BROAD_SYMBOLS, EVALUATION_SYMBOLS


def prediction_keys(result):
    return sorted(
        (symbol, str(row["timestamp"]), row["fold"], row["actual"])
        for symbol, item in result["per_symbol"].items()
        for row in item["evaluation"]["predictions"]
    )


def run_matrix(bundle, families, modes, output_dir, n_splits=4):
    if bundle.get("dataset_contract_version") != 4:
        raise ValueError("Requires a frozen pooled panel with contract version 4")
    if (
        tuple(bundle.get("training_symbols", ())) != BROAD_SYMBOLS
        or tuple(bundle.get("evaluation_symbols", ())) != EVALUATION_SYMBOLS
    ):
        raise ValueError(
            "Panel cohorts differ from the agreed five-versus-forty universe"
        )
    if float(bundle.get("cost_bps", -1)) != 10.0:
        raise ValueError("This benchmark keeps the agreed default cost at 10 bps")
    if not families or set(families) - set(FAMILIES):
        raise ValueError("Unsupported or empty model-family selection")
    if not modes or set(modes) - {"daily", "intraday_mr", "intraday_mom"}:
        raise ValueError("Unsupported or empty mode selection")
    output_dir.mkdir(parents=True, exist_ok=True)
    results, plans, summary = {}, {}, []
    for mode in dict.fromkeys(modes):
        raw_mode = "daily" if mode == "daily" else "intraday"
        panel = bundle["panels"][raw_mode]
        features = bundle["features"][raw_mode]
        validate_panel(panel, features, BROAD_SYMBOLS)
        plan = calendar_plan(panel, n_splits=n_splits)
        plans[mode] = plan
        print(
            f"[POOLED CALENDAR] {mode}: holdout_start={plan['holdout_start']} "
            f"common_timestamps={plan['common_timestamps']}",
            flush=True,
        )
        expected = None
        for cohort, symbols in (
            ("five", EVALUATION_SYMBOLS),
            ("broader", BROAD_SYMBOLS),
        ):
            for family in dict.fromkeys(families):
                key = f"{mode}__{cohort}__{family}"
                path = output_dir / f"{key}.json"
                if path.exists():
                    raise ValueError(
                        f"Report exists; choose a fresh output directory: {path}"
                    )
                try:
                    result = evaluate_pooled(
                        panel, features, mode, symbols, family, plan
                    )
                    keys = prediction_keys(result)
                    if expected is not None and keys != expected:
                        raise ValueError(
                            "Cohorts/families do not score identical five-symbol rows"
                        )
                    expected = keys
                    for symbol, item in result["per_symbol"].items():
                        print(
                            f"[POOLED ASSESSMENT] {key}/{symbol}: "
                            f"accepted={item['assessment']['accepted']} "
                            f"reasons={item['assessment']['reasons']}",
                            flush=True,
                        )
                    row = dict(
                        mode=mode,
                        cohort=cohort,
                        family=family,
                        training_symbols=len(symbols),
                        evaluation_symbols=5,
                        status="evaluated",
                        **{
                            f"macro_mean_symbol_{name}": value
                            for name, value in result["macro_equal_symbol"].items()
                        },
                    )
                    print(f"[POOLED COMPARISON] {key}: {row}", flush=True)
                except Exception as exc:
                    result = dict(error=f"{type(exc).__name__}: {exc}")
                    row = dict(
                        mode=mode,
                        cohort=cohort,
                        family=family,
                        status="error",
                        error=result["error"],
                    )
                    print(f"[POOLED FAILED] {key}: {result['error']}", flush=True)
                path.write_text(json.dumps(result, indent=2, default=str) + "\n")
                results[key] = str(path.resolve())
                summary.append(row)
                del result
    pd.DataFrame(summary).to_csv(output_dir / "matrix.csv", index=False)
    (output_dir / "benchmark.json").write_text(
        json.dumps(
            dict(
                deployment="research_only",
                dataset_contract_version=4,
                cost_bps=10.0,
                cohorts={
                    "five": list(EVALUATION_SYMBOLS),
                    "broader": list(BROAD_SYMBOLS),
                },
                evaluation_symbols=list(EVALUATION_SYMBOLS),
                plans=plans,
                candidates=results,
                calibration_population="fixed_five",
                threshold_selection="per_symbol_fixed_five",
                final_holdout="reserved_unscored",
                portfolio_simulation=False,
                selection_note="Development comparisons only; final holdout is not scored by this command",
                history_request=bundle.get("request"),
                coverage=bundle.get("coverage"),
            ),
            indent=2,
            default=str,
        )
        + "\n"
    )
    print(f'[POOLED REPORT] {(output_dir/"benchmark.json").resolve()}')
    return int(any(row["status"] == "error" for row in summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", required=True, type=Path, help="Trusted contract-4 joblib panel"
    )
    parser.add_argument(
        "--families", nargs="+", choices=FAMILIES, default=list(FAMILIES)
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["daily", "intraday_mr", "intraday_mom"],
        default=["daily", "intraday_mr", "intraday_mom"],
    )
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir or Path("logs/pooled_model_comparison") / stamp
    return run_matrix(
        joblib.load(args.panel), args.families, args.modes, output, args.folds
    )


if __name__ == "__main__":
    raise SystemExit(main())
