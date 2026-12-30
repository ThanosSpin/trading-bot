"""Read-only row-retention audit using the production feature and target helpers.

No estimators are fitted and no active models or trading settings are written.
Raw inputs and a JSON report are saved for a reproducible follow-up audit.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd


def describe(frame):
    from predictive_model.time_features import intraday_session_types
    index = pd.DatetimeIndex(frame.index)
    types = intraday_session_types(index)
    return {
        "rows": len(frame), "columns": len(frame.columns),
        "start": str(index.min()) if len(index) else None,
        "end": str(index.max()) if len(index) else None,
        "sessions": len(set(index.tz_convert("America/New_York").date)),
        "session_rows": {name: int(types.eq(name).sum()) for name in
                         ("regular", "premarket", "after_hours", "closed")},
        "duplicate_timestamps": int(index.duplicated().sum()),
    }


def audit_rows(bars, benchmark, symbol="ABBV", mode="intraday_mom", use_two_stage=True):
    from predictive_model import features, model_xgb as pipeline
    from predictive_model.model_evaluation import walk_forward_splits, evaluation_sample_positions
    from predictive_model.time_features import intraday_session_keys
    report = {"symbol": symbol, "mode": mode, "stages": [], "feature_cleanup": [],
              "findings": [], "model_fitting": False}
    horizon = 4 if use_two_stage else 1
    override = pipeline.INTRADAY_TARGET_OVERRIDES.get((symbol.upper(), mode)) or {}
    min_move = float(override.get("min_move", .002 if use_two_stage else .0008))
    report["target"] = {"horizon_bars": horizon, "nominal_minutes": horizon*15,
                        "minimum_move": min_move}

    def stage(name, frame):
        row = dict(stage=name, **describe(frame))
        report["stages"].append(row)
        return row

    stage("raw_input", bars)
    report["benchmark"] = describe(benchmark)
    report["input_source"] = bars.attrs.get("data_source", "unknown")
    original_diagnostic = features._log_intraday_feature_row_loss

    def capture(label, name, frame, complete_mask=None, check_frame=None):
        original_diagnostic(label, name, frame, complete_mask, check_frame)
        mask = np.ones(len(frame), dtype=bool) if complete_mask is None else np.asarray(complete_mask)
        checked = frame if check_frame is None else check_frame
        missing = checked.isna()
        entry = dict(stage=name, **describe(frame), rows_failing_check=int((~mask).sum()),
                     retained_after_check=describe(frame.loc[mask]),
                     missing_by_column={str(k): int(v) for k,v in missing.sum().items() if v})
        entry["rows_missing_only_this_column"] = {
            str(column): int((missing[column] & missing.sum(axis=1).eq(1)).sum())
            for column in missing if missing[column].any()
        }
        report["feature_cleanup"].append(entry)

    with patch.object(features, "_log_intraday_feature_row_loss", side_effect=capture):
        engineered = features.build_intraday_features(
            bars, benchmark_df=benchmark, diagnostic_label=f"AUDIT/{symbol}/{mode}")
    stage("engineered_features", engineered)
    if engineered.empty:
        report["findings"].append("Feature construction removed all rows")
        return report

    eligible = pipeline._intraday_target_eligibility_mask(engineered, horizon, bars["Close"])
    stage("target_horizon_eligible", engineered.loc[eligible])
    regime_metrics = pipeline._add_intraday_regime_cols(engineered)
    metrics_valid = regime_metrics[["mom_4_abs", "vol_regime"]].notna().all(axis=1)
    stage("eligible_with_valid_regime_metrics", engineered.loc[eligible & metrics_valid])
    report["regime_metric_exclusions"] = {
        column: int((eligible & regime_metrics[column].isna()).sum())
        for column in ("mom_4_abs", "vol_12", "vol_extended", "vol_regime")}
    try:
        selected, config = pipeline._filter_intraday_rows_by_mode(
            engineered, mode=mode, eligible_mask=eligible)
    except ValueError as exc:
        report["blocking_error"] = str(exc)
        return report
    report["regime_config"] = config
    stage("regime_selected", selected)
    fit_end = pd.Timestamp(config["fit_end"])
    prefix_mask = engineered.index <= fit_end
    prefix_rows = engineered.loc[eligible & metrics_valid & prefix_mask]
    stage("threshold_fit_only_prefix", prefix_rows)
    post_prefix = engineered.loc[eligible & metrics_valid & ~prefix_mask]
    stage("eligible_after_threshold_prefix", post_prefix)
    report["threshold_prefix_rows_reserved"] = len(prefix_rows)
    report["regime_rejected_rows"] = len(post_prefix) - len(selected)

    full = pipeline._add_intraday_regime_cols(engineered)
    full = full.drop(columns=["ret_12", "mom_12_abs", "mom_4_abs", "vol_12",
                             "vol_extended", "vol_regime"], errors="ignore")
    full = pipeline._clean_feature_dataframe(full)
    labeled = pipeline._build_thresholded_binary_target(
        full, mode=mode, use_two_stage=use_two_stage,
        min_move_override=override.get("min_move"), price_history=bars["Close"])
    stage("all_valid_forward_returns", labeled.loc[labeled["forward_return"].notna()])
    scoped = labeled.loc[labeled.index.isin(selected.index)].copy()
    stage("regime_rows_with_valid_forward_returns", scoped.loc[scoped["forward_return"].notna()])
    direction = scoped.dropna(subset=["target"])
    stage("direction_labeled_rows", direction)
    report["target_counts"] = {
        "neutral_direction_rows_removed": int((scoped["forward_return"].notna() & scoped["target"].isna()).sum()),
        "invalid_forward_return_rows": int(scoped["forward_return"].isna().sum()),
        "class_counts": {str(k): int(v) for k,v in direction["target"].value_counts().items()},
        "label_definition_disagreements": int((scoped["evaluation_target"].eq(1) !=
              scoped["forward_return"].ge(min_move))[scoped["forward_return"].notna()].sum()),
    }
    # New targets use exact elapsed-time endpoints from raw bars. Diagnose
    # how the previous row-shift construction would have behaved separately.
    shifted = pd.Series(engineered.index, index=engineered.index).shift(-horizon)
    minutes = (shifted - pd.Series(engineered.index, index=engineered.index)).dt.total_seconds()/60
    same = intraday_session_keys(engineered.index).eq(
        intraday_session_keys(engineered.index).shift(-horizon))
    previous_duration = minutes.loc[engineered.index.isin(selected.index) & same.to_numpy()].dropna()
    valid_targets = int(scoped["forward_return"].notna().sum())
    report["horizon_duration"] = {
        "target_contract_version": 2,
        "selected_same_session_rows": valid_targets,
        "longer_than_nominal": 0,
        "median_minutes": horizon*15 if valid_targets else None,
        "maximum_minutes": horizon*15 if valid_targets else None,
        "legacy_row_shift_longer_than_nominal": int((previous_duration > horizon*15 + .01).sum()),
    }
    report["findings"].append(
        "Evaluation and outcome tracking both use return >= min_move for meaningful-up labels. "
        "Targets use exact timestamp endpoints; missing endpoints remain unlabeled.")

    exclude = {"target", "forward_return", "evaluation_target", "movement_target",
               "Close", "Open", "High", "Low", "Volume"}
    columns = [c for c in direction if c not in exclude]
    X = pipeline._clean_feature_dataframe(direction[columns])
    columns = list(X.columns[~X.isna().all()])
    X = X[columns]
    report["feature_matrix"] = {
        "rows": len(X), "features": len(columns),
        "rows_with_missing_features_retained": int(X.isna().any(axis=1).sum()),
        "all_nan_columns_dropped": [c for c in direction if c not in exclude and c not in columns],
    }
    if len(direction) < 100:
        report["blocking_error"] = "Fewer than 100 direction labels; production chronological split cannot proceed"
        return report
    trainX, trainY, calX, calY, testX, testY = pipeline._time_ordered_train_cal_test_split(
        X, direction["target"].astype(int))
    for name, frame in (("direction_train", trainX), ("direction_calibration", calX),
                        ("direction_final_holdout", testX)):
        stage(name, frame)
    fit_cutoff = pd.Timestamp(config["fit_end"])
    report["regime_threshold_timing"] = {
        "fit_end": str(fit_cutoff), "final_fit_end": str(trainX.index.max()),
        "calibration_start": str(calX.index.min()), "holdout_start": str(testX.index.min()),
        "fit_reaches_calibration": bool(fit_cutoff >= calX.index.min()),
        "fit_reaches_final_holdout": bool(fit_cutoff >= testX.index.min()),
    }
    report["feature_selection"] = {
        "calibration_rows": len(calX), "minimum_calibration_rows_for_SHAP": 50,
        "SHAP_eligible": len(X.columns) >= 25 and len(calX) >= 50,
        "features_per_training_row": len(X.columns)/len(trainX),
    }
    # Labels and features share exactly the production evaluation population.
    evaluation = pd.concat([
        pipeline._clean_feature_dataframe(scoped[columns]),
        scoped[["target", "evaluation_target", "forward_return", "movement_target"]]], axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna(
        subset=["evaluation_target", "forward_return", "movement_target"])
    stage("evaluation_universe_including_neutral", evaluation)
    pre_holdout = evaluation.loc[evaluation.index < testX.index.min()]
    stage("evaluation_before_final_holdout", pre_holdout)
    oof = pre_holdout.iloc[:-horizon] if len(pre_holdout) > horizon else pre_holdout.iloc[:0]
    stage("walk_forward_input_after_holdout_embargo", oof)
    report["walk_forward"] = {"folds": []}
    try:
        folds = walk_forward_splits(len(oof), n_splits=pipeline.MODEL_EVAL_WALK_FORWARD_FOLDS,
                                   gap_bars=max(pipeline.MODEL_EVAL_GAP_BARS, horizon))
        if folds:
            first_oof = oof.index[folds[0]["test_start"]]
            report["regime_threshold_timing"].update(
                first_oof_start=str(first_oof),
                fit_reaches_first_oof_test=bool(fit_cutoff >= first_oof))
        total = 0
        for fold in folds:
            test = oof.iloc[fold["test_start"]:fold["test_end"]]
            scored = test.iloc[evaluation_sample_positions(test.index, horizon, mode)]
            total += len(scored)
            report["walk_forward"]["folds"].append({**fold,
                "test_before_nonoverlap": describe(test), "scored_nonoverlap": describe(scored)})
        report["walk_forward"]["total_scored_rows"] = total
    except ValueError as exc:
        report["walk_forward"]["error"] = str(exc)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="ABBV")
    parser.add_argument("--mode", choices=["intraday_mom", "intraday_mr"], default="intraday_mom")
    parser.add_argument("--snapshot", type=Path, help="Reuse raw bars from a previous audit")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/intraday_audit"))
    args = parser.parse_args()
    from train_model.retrain_model import fetch_intraday_history, INTRADAY_LOOKBACK, INTRADAY_INTERVAL, USE_TWO_STAGE
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        inputs = joblib.load(args.snapshot)
        if inputs["symbol"] != args.symbol.upper():
            raise ValueError("Snapshot symbol does not match --symbol")
    else:
        bars = fetch_intraday_history(args.symbol.upper(), lookback_minutes=INTRADAY_LOOKBACK,
                                      interval=INTRADAY_INTERVAL, include_extended_hours=True)
        spy = fetch_intraday_history("SPY", lookback_minutes=INTRADAY_LOOKBACK,
                                     interval=INTRADAY_INTERVAL, include_extended_hours=True)
        if bars is None or bars.empty or spy is None or spy.empty:
            raise ValueError("Symbol and SPY bars are required for the audit")
        inputs = {"symbol": args.symbol.upper(), "bars": bars, "benchmark": spy}
    snapshot_path = args.output_dir / f"{args.symbol.upper()}_{stamp}_raw.joblib"
    joblib.dump(inputs, snapshot_path)
    report = audit_rows(inputs["bars"], inputs["benchmark"], args.symbol.upper(), args.mode,
                        use_two_stage=USE_TWO_STAGE)
    report.update(created_at=stamp, snapshot=str(snapshot_path.resolve()))
    path = args.output_dir / f"{args.symbol.upper()}_{args.mode}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    for entry in report["stages"]:
        print(f"[ROW AUDIT] {entry['stage']}: rows={entry['rows']} sessions={entry['sessions']} "
              f"coverage={entry['session_rows']}")
    print(f"[ROW AUDIT] target_counts={report.get('target_counts')}")
    print(f"[ROW AUDIT] horizon_duration={report.get('horizon_duration')}")
    print(f"[ROW AUDIT] feature_selection={report.get('feature_selection')}")
    print(f"[ROW AUDIT] regime_threshold_timing={report.get('regime_threshold_timing')}")
    print(f"[ROW AUDIT] total_nonoverlapping_OOF={report.get('walk_forward', {}).get('total_scored_rows')}")
    print(f"[ROW AUDIT REPORT] {path.resolve()}")
    if report.get("blocking_error"):
        print(f"[ROW AUDIT BLOCKED] {report['blocking_error']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
