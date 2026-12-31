"""Audit and compare ABBV target definitions on a saved, prepared dataset.

Research only. No history download, broker access or model installation.
"""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from predictive_model.model_evaluation import (
    SUPPORTED_ESTIMATORS,
    evaluate_walk_forward,
    evaluation_sample_positions,
    promotion_decision,
    walk_forward_splits,
)
from predictive_model.time_features import intraday_session_types
from train_model.research_history import COMPACT_FEATURES

CALIBRATION_PROFILES = {
    "legacy15": (0.15, 20),
    "larger30": (0.30, 60),
    "larger45": (0.45, 100),
}
VARIANTS = ("current_two_stage", "economic_single_stage", "economic_two_stage")


def load_dataset(path):
    inputs = joblib.load(path)
    if (
        inputs.pop("dataset_contract_version", None) != 2
        or inputs.pop("symbol", None) != "ABBV"
    ):
        raise ValueError("Requires an ABBV prepared dataset with contract version 2")
    regime = inputs.pop("regime_config", None)
    if inputs.get("mode") != "intraday_mom" or inputs.get("holding_period_bars") != 4:
        raise ValueError("Requires the saved 60-minute ABBV momentum dataset")
    X = inputs["X"]
    if (
        not isinstance(X.index, pd.DatetimeIndex)
        or X.index.tz is None
        or not X.index.is_unique
        or not X.index.is_monotonic_increasing
    ):
        raise ValueError("Features require sorted, unique, timezone-aware timestamps")
    for key in ("y", "forward_returns", "training_target", "movement_target"):
        values = inputs.get(key)
        if not isinstance(values, pd.Series) or not values.index.equals(X.index):
            raise ValueError(f"Saved {key} must align exactly with feature timestamps")
    for key in ("y", "movement_target"):
        if not inputs[key].isin([0, 1]).all():
            raise ValueError(f"Saved {key} must contain binary labels")
    if not inputs["training_target"].dropna().isin([0, 1]).all():
        raise ValueError("Invalid conditional training labels")
    if (
        not np.isfinite(inputs["forward_returns"]).all()
        or not (inputs["forward_returns"] > -1).all()
    ):
        raise ValueError("Saved forward returns are invalid")
    missing = set(COMPACT_FEATURES) - set(X.columns)
    if missing:
        raise ValueError(f"Compact features unavailable: {sorted(missing)}")
    inputs["X"] = X.loc[:, list(COMPACT_FEATURES)].copy()
    inputs["max_features"] = len(COMPACT_FEATURES)
    cost = float(inputs["cost_bps"])
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Cost assumption must be finite and non-negative")
    return inputs, regime


def target_audit(inputs):
    returns = inputs["forward_returns"]
    cost = float(inputs["cost_bps"]) / 10000
    economic = returns.gt(cost)
    old = inputs["y"].astype(bool)
    labeled = inputs["training_target"].notna()
    moving = inputs["movement_target"].astype(bool)
    sessions = intraday_session_types(returns.index)
    groups = {"all": pd.Series(True, index=returns.index)}
    groups.update(
        {
            session: sessions.eq(session).set_axis(returns.index)
            for session in ("regular", "premarket", "after_hours")
        }
    )
    result = {}
    for name, mask in groups.items():
        r = returns.loc[mask]
        result[name] = {
            "rows": len(r),
            "old_positive_labels": int((old & mask).sum()),
            "economic_positive_labels": int((economic & mask).sum()),
            "economic_profitable_but_old_negative": int((economic & ~old & mask).sum()),
            "old_positive_but_not_economic_profitable": int(
                (old & ~economic & mask).sum()
            ),
            "profitable_rows_excluded_from_direction_training": int(
                (economic & ~labeled & mask).sum()
            ),
            "old_positive_outside_movement_event": int((old & ~moving & mask).sum()),
            "conditional_labels_disagree_with_saved_evaluation": int(
                (labeled & inputs["training_target"].ne(inputs["y"]) & mask).sum()
            ),
            "mean_forward_return": float(r.mean()) if len(r) else None,
            "economic_positive_rate": (
                float(economic.loc[mask].mean()) if len(r) else None
            ),
        }
    return {
        "cost_bps": float(inputs["cost_bps"]),
        "economic_positive_definition": "forward_return > round_trip_cost_bps / 10000",
        "economic_movement_definition": "abs(forward_return) > round_trip_cost_bps / 10000",
        "coverage": result,
        "scope": "Only the saved momentum-regime evaluation universe, excluding its reserved final holdout. No broader market coverage is inferred.",
    }


def variant_inputs(inputs, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown target variant")
    result = copy.copy(inputs)
    result["model_params"] = dict(inputs["model_params"])
    # The saved class weight can reflect the original target's full-data
    # prevalence. Keep direction estimators unweighted in every research arm.
    # Existing movement-stage weighting remains fold-local. Cap workers.
    result["model_params"].pop("scale_pos_weight", None)
    result["model_params"]["n_jobs"] = 1
    if variant != "current_two_stage":
        returns = inputs["forward_returns"]
        cost = float(inputs["cost_bps"]) / 10000
        result["y"] = returns.gt(cost).astype(int)
        if variant == "economic_single_stage":
            result["training_target"] = result["y"].astype(float)
            result["movement_target"] = pd.Series(1, index=returns.index, dtype=int)
        else:
            moving = returns.abs().gt(cost)
            result["movement_target"] = moving.astype(int)
            result["training_target"] = result["y"].astype(float).where(moving)
    return result


def expected_dates(inputs):
    folds = walk_forward_splits(
        len(inputs["X"]),
        n_splits=inputs.get("n_splits", 4),
        gap_bars=max(inputs.get("gap_bars", 1), inputs["holding_period_bars"]),
    )
    result = []
    for fold in folds:
        index = inputs["X"].index[fold["test_start"] : fold["test_end"]]
        selected = evaluation_sample_positions(
            index, inputs["holding_period_bars"], inputs["mode"]
        )
        result.extend((str(timestamp), fold["fold"]) for timestamp in index[selected])
    return result


def run_comparison(inputs, profiles, families, variants):
    dates = expected_dates(inputs)
    results = {}
    for variant in variants:
        for profile in profiles:
            fraction, minimum = CALIBRATION_PROFILES[profile]
            for family in families:
                name = f"{variant}_{profile}_{family}"
                try:
                    arguments = variant_inputs(inputs, variant)
                    evaluation = evaluate_walk_forward(
                        **arguments,
                        estimator_family=family,
                        calibration_fraction=fraction,
                        calibration_min_rows=minimum,
                    )
                    if [
                        (row["timestamp"], row["fold"])
                        for row in evaluation["predictions"]
                    ] != dates:
                        raise ValueError(
                            "Research arm changed the fixed evaluation dates"
                        )
                    event = (
                        "saved_meaningful_up_event"
                        if variant == "current_two_stage"
                        else "net_positive_after_round_trip_cost"
                    )
                    evaluation["probability_event"] = event
                    assessment = promotion_decision(
                        {"mode": inputs["mode"], "walk_forward_evaluation": evaluation},
                        None,
                    )
                    results[name] = {
                        "variant": variant,
                        "calibration_profile": profile,
                        "family": family,
                        "probability_event": event,
                        "evaluation": evaluation,
                        "research_session_checks": assessment,
                    }
                    print(f"[TARGET COMPARISON] {name}: {evaluation['aggregate']}")
                    print(
                        f"[TARGET CALIBRATION] {name}: "
                        + str(
                            [
                                {
                                    key: fold[key]
                                    for key in (
                                        "fold",
                                        "fit_rows",
                                        "calibration_rows",
                                        "calibration_rows_all",
                                        "threshold_calibration_samples",
                                        "threshold_eligible",
                                    )
                                }
                                for fold in evaluation["folds"]
                            ]
                        )
                    )
                    for scope, check in assessment["scopes"].items():
                        print(
                            f"[TARGET SESSION] {name}/{scope}: passed={check['accepted']} reasons={check['reasons']}"
                        )
                except Exception as exc:
                    results[name] = {
                        "variant": variant,
                        "calibration_profile": profile,
                        "family": family,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    print(f"[TARGET FAILED] {name}: {exc}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--calibration-profiles",
        nargs="+",
        choices=list(CALIBRATION_PROFILES),
        default=list(CALIBRATION_PROFILES),
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=SUPPORTED_ESTIMATORS,
        default=["xgboost", "logistic"],
    )
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/intraday_target_comparison")
    )
    args = parser.parse_args()
    inputs, regime = load_dataset(args.dataset)
    audit = target_audit(inputs)
    for group, counts in audit["coverage"].items():
        print(f"[TARGET AUDIT] {group}: {counts}")
    candidates = run_comparison(
        inputs, args.calibration_profiles, args.families, args.variants
    )
    report = {
        "dataset": str(args.dataset.resolve()),
        "symbol": "ABBV",
        "mode": inputs["mode"],
        "deployment": "research_only",
        "regime_config": regime,
        "target_audit": audit,
        "direction_class_weight_policy": "unweighted_all_arms",
        "movement_class_weight_policy": "existing_fold_local_xgboost_weighting_other_families_unweighted",
        "calibration_profiles": CALIBRATION_PROFILES,
        "features": list(COMPACT_FEATURES),
        "candidates": candidates,
        "notes": [
            "Economic single-stage and economic two-stage estimate the same net-positive event. Compare their Brier/baseline scores within matching calibration profiles.",
            "The current two-stage control estimates a different event. Its native Brier score is not directly comparable with the economic-target Brier scores. Financial returns use the same horizons/costs.",
            "Each profile preserves test timestamps, targets within its variant, horizon, embargo, features, costs and estimator settings. Larger calibration windows reduce earlier fit data. Infeasible arms fail explicitly without shrinking windows.",
            "Probability calibration and threshold selection still share the pre-test calibration window. Results require confirmation on later untouched data. No winner is automatically selected or installed.",
            "The frozen saved dataset excludes its reserved final holdout. This command never loads or scores that holdout.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = args.output_dir / f"ABBV_targets_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    print(f"[TARGET REPORT] {path.resolve()}")
    return 1 if any("error" in arm for arm in candidates.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
