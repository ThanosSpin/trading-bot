"""Rebuild all eligible ABBV bars for session/sector-aware research only."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from predictive_model.model_evaluation import SUPPORTED_ESTIMATORS, evaluate_walk_forward, promotion_decision
from train_model.compare_intraday_targets import CALIBRATION_PROFILES, load_dataset
from train_model.research_history import fetch_alpaca_research_history
from train_model.research_universe import UNIVERSE_FEATURES, rebuild_dataset


def load_raw_sources(reference_path, raw_path=None, sector_path=None):
    report = json.loads(reference_path.read_text())
    reference_inputs, _ = load_dataset(Path(report["dataset"]))
    evaluations = [
        candidate["evaluation"]
        for candidate in report["candidates"].values()
        if "evaluation" in candidate
    ]
    if not evaluations or not evaluations[0].get("folds"):
        raise ValueError("Reference report must contain original calendar folds")
    raw_path = raw_path or Path(report["raw_snapshot"])
    raw = joblib.load(raw_path)
    if raw.get("symbol") != "ABBV":
        raise ValueError("Raw snapshot must belong to ABBV")
    sector = joblib.load(sector_path) if sector_path else raw.get("sector")
    if isinstance(sector, dict):
        if "sector" in sector:
            sector = sector["sector"]
        elif sector.get("symbol") == "XLV":
            sector = sector["bars"]
        else:
            raise ValueError(
                "Sector snapshot must identify XLV or contain an explicit sector frame"
            )
    downloaded = False
    feed = (raw.get("history_request") or {}).get("feed")
    source = str(raw["bars"].attrs.get("data_source", ""))
    if feed is None:
        feed = (
            "sip"
            if "alpaca_sip" in source
            else "iex" if "alpaca_iex" in source else None
        )
    if sector is None:
        if feed not in ("sip", "iex") or "alpaca" not in source:
            raise ValueError(
                "Supply an XLV snapshot or an original Alpaca snapshot with a declared matching feed"
            )
        start = min(raw["bars"].index.min(), raw["benchmark"].index.min())
        end = reference_inputs["X"].index.max() + pd.Timedelta(minutes=15)
        days = max(1, math.ceil((end - start).total_seconds() / 86400) + 1)
        print(
            f"[UNIVERSE SECTOR] Fetching XLV only, feed={feed}, start={start}, end={end}"
        )
        sector = fetch_alpaca_research_history("XLV", days=days, feed=feed, end=end)
        sector = sector.loc[(sector.index >= start) & (sector.index <= end)]
        downloaded = True
    sector_source = str(sector.attrs.get("data_source", "unknown"))
    if feed and any(
        f"alpaca_{other}" in sector_source for other in ("sip", "iex") if other != feed
    ):
        raise ValueError("XLV feed differs from the original raw-bar feed")
    provenance = {
        "original_raw_snapshot": str(raw_path.resolve()),
        "sector_snapshot": str(sector_path.resolve()) if sector_path else None,
        "sector_downloaded": downloaded,
        "asset_source": source,
        "sector_source": sector_source,
        "feed": feed,
        "sector_rows": len(sector),
        "sector_start": str(sector.index.min()),
        "sector_end": str(sector.index.max()),
    }
    return raw, sector, reference_inputs, evaluations[0]["folds"], provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--raw-snapshot", type=Path)
    parser.add_argument(
        "--sector-snapshot",
        type=Path,
        help="Reuse saved XLV bars or a combined raw snapshot",
    )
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
        "--output-dir", type=Path, default=Path("logs/intraday_universe_comparison")
    )
    args = parser.parse_args()
    raw, sector, reference_inputs, reference_folds, provenance = load_raw_sources(
        args.reference_report, args.raw_snapshot, args.sector_snapshot
    )
    inputs, coverage = rebuild_dataset(
        raw["bars"], raw["benchmark"], sector, reference_inputs, reference_folds
    )
    print(f"[UNIVERSE SOURCE] {provenance}")
    print(f"[UNIVERSE COVERAGE] {coverage}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dataset_path = args.output_dir / f"ABBV_universe_{stamp}.joblib"
    joblib.dump(
        {
            "dataset_contract_version": 3,
            "deployment": "research_only",
            "symbol": "ABBV",
            "evaluation_inputs": inputs,
            "coverage": coverage,
        },
        dataset_path,
    )
    sector_path = args.output_dir / f"XLV_{stamp}_raw.joblib"
    joblib.dump(sector, sector_path)
    print(f"[UNIVERSE DATASET] {dataset_path.resolve()}")
    print(f"[UNIVERSE SECTOR SNAPSHOT] {sector_path.resolve()}")
    results = {}
    shared_dates = None
    for profile in args.calibration_profiles:
        fraction, minimum = CALIBRATION_PROFILES[profile]
        for family in args.families:
            name = f"session_sector_{profile}_{family}"
            try:
                evaluation = evaluate_walk_forward(
                    **inputs,
                    estimator_family=family,
                    calibration_fraction=fraction,
                    calibration_min_rows=minimum,
                )
                dates = [
                    (row["timestamp"], row["fold"], row["actual"])
                    for row in evaluation["predictions"]
                ]
                if shared_dates is not None and dates != shared_dates:
                    raise ValueError("Research arms changed the test dates/labels")
                shared_dates = dates
                evaluation["probability_event"] = (
                    "60min_net_positive_after_round_trip_cost"
                )
                assessment = promotion_decision(
                    {"mode": "intraday", "walk_forward_evaluation": evaluation}, None
                )
                results[name] = {
                    "evaluation": evaluation,
                    "research_session_checks": assessment,
                }
                print(f"[UNIVERSE COMPARISON] {name}: {evaluation['aggregate']}")
                print(
                    f"[UNIVERSE CALIBRATION] {name}: "
                    + str(
                        [
                            {
                                key: fold[key]
                                for key in (
                                    "fold",
                                    "fit_rows",
                                    "calibration_rows",
                                    "probability_calibration_rows_all",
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
                        f"[UNIVERSE SESSION] {name}/{scope}: passed={check['accepted']} reasons={check['reasons']}"
                    )
            except Exception as exc:
                results[name] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[UNIVERSE FAILED] {name}: {exc}")
    report = {
        "deployment": "research_only",
        "symbol": "ABBV",
        "reference_report": str(args.reference_report.resolve()),
        "dataset": str(dataset_path.resolve()),
        "sector_snapshot": str(sector_path.resolve()),
        "features": list(UNIVERSE_FEATURES),
        "coverage": coverage,
        "provenance": provenance,
        "candidates": results,
        "model_params": inputs["model_params"],
        "notes": [
            "All eligible same-session 60-minute labels are included. No hard momentum or volatility regime filter is applied.",
            "Bar timestamps identify the provider's 15-minute bar start. Features become available after that bar closes; forward close-to-close targets last 60 minutes.",
            "Benchmark/sector features use exact timestamps with no future or overnight fill. Missing inputs are handled by existing fold-local imputation/XGBoost missing-value logic and are counted in coverage.",
            "Calendar windows come from the old report. Overlapping cross-fold target windows are embargoed. The old OOF cutoff and its label endpoints conservatively exclude the reserved final holdout.",
            "Probability calibration and threshold selection occupy disjoint chronological partitions with an embargo. Window enlargement reduces earlier fit data. Infeasible arms fail explicitly.",
            "This broader evaluation universe differs from the former momentum-only population. Its aggregate returns and Brier scores are not an identical-population before/after comparison.",
            "No research winner is selected or installed. Confirm any proposed model on later untouched data.",
        ],
    }
    path = args.output_dir / f"ABBV_universe_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    print(f"[UNIVERSE REPORT] {path.resolve()}")
    return 1 if any("error" in arm for arm in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
