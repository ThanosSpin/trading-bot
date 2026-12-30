"""Explain saved comparison losses without market access, fitting, or promotion.

Run python -m train_model.analyze_intraday_losses --report PATH_TO_COMPARISON_JSON.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predictive_model.time_features import intraday_session_types


def prediction_frame(evaluation):
    if int(evaluation.get("version", 0)) < 9:
        raise ValueError("Report predates separate decision/joint probabilities")
    if not str(evaluation.get("mode", "")).startswith("intraday"):
        raise ValueError("This analyzer requires an intraday evaluation")
    frame = pd.DataFrame(evaluation.get("predictions", []))
    required = {
        "timestamp",
        "fold",
        "actual",
        "probability",
        "calibration_probability",
        "forward_return",
        "threshold",
        "movement_probability",
        "movement_threshold",
    }
    if frame.empty or required - set(frame):
        raise ValueError(
            f"Prediction rows missing or incomplete: {sorted(required-set(frame))}"
        )
    times = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    if (
        times.isna().any()
        or not times.is_monotonic_increasing
        or times.duplicated().any()
    ):
        raise ValueError("Predictions must have sorted unique valid timestamps")
    for name in required - {"timestamp", "fold"}:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"Non-finite {name}")
    for name in (
        "probability",
        "calibration_probability",
        "movement_probability",
        "movement_threshold",
    ):
        if not frame[name].between(0, 1).all():
            raise ValueError(f"Invalid probability range: {name}")
    if int(evaluation.get("version", 0)) >= 11:
        if evaluation.get("trade_accounting") != "independent_horizons":
            raise ValueError(
                "Current intraday reports require independent-horizon accounting"
            )
        if "trade_enabled" not in frame or "threshold_eligible" not in frame:
            raise ValueError(
                "Current reports must declare per-forecast threshold support"
            )
        enabled = frame["trade_enabled"].eq(True)
        if not frame["trade_enabled"].isin([True, False]).all() or not enabled.equals(
            frame["threshold_eligible"].eq(True)
        ):
            raise ValueError("Invalid threshold support flags")
        if not (
            frame.loc[enabled, "threshold"].between(0, 1, inclusive="right").all()
            and frame.loc[~enabled, "threshold"].eq(1.01).all()
        ):
            raise ValueError("Unsupported thresholds must use the abstention boundary")
    else:
        frame["trade_enabled"] = True
        if not frame["threshold"].between(0, 1, inclusive="right").all():
            raise ValueError(
                "Entry thresholds must be positive and no greater than one"
            )
    if not (frame["forward_return"] > -1).all():
        raise ValueError("Forward returns must be greater than -100%")
    frame["timestamp"] = times.map(lambda value: value.isoformat())
    frame["session"] = intraday_session_types(pd.DatetimeIndex(times)).to_numpy()
    frame["session_date"] = times.dt.tz_convert("America/New_York").dt.strftime(
        "%Y-%m-%d"
    )
    frame["gate_passed"] = frame["movement_probability"] >= frame["movement_threshold"]
    # Old reports preserve the joint probability. Recover P(up | move) only
    # where division is defined. Never guess a direction when P(move) is zero.
    raw = frame.get(
        "direction_probability", pd.Series(np.nan, index=frame.index)
    ).copy()
    raw = pd.to_numeric(raw, errors="coerce")
    passed = frame["gate_passed"] & raw.isna()
    raw.loc[passed] = frame.loc[passed, "probability"]
    recover = raw.isna() & frame["movement_probability"].gt(0)
    raw.loc[recover] = (
        frame.loc[recover, "calibration_probability"]
        / frame.loc[recover, "movement_probability"]
    )
    if not raw.dropna().between(-1e-10, 1 + 1e-10).all():
        raise ValueError(
            "Recovered direction probabilities are inconsistent with the report"
        )
    frame["direction_probability"] = raw.clip(0, 1)
    known = raw.notna()
    if not np.allclose(
        raw.loc[known] * frame.loc[known, "movement_probability"],
        frame.loc[known, "calibration_probability"],
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            "Direction and movement probabilities do not reproduce the saved joint probability"
        )
    expected = raw.where(frame["gate_passed"], 0.0)
    if not np.allclose(expected, frame["probability"], atol=1e-10, rtol=0):
        raise ValueError("Movement gate and saved decision probabilities disagree")
    frame["direction_eligible"] = frame["direction_probability"] >= frame["threshold"]
    frame["signal"] = frame["trade_enabled"] & frame["probability"].ge(
        frame["threshold"]
    )
    return frame


def ledger(frame, signals, cost_bps, trade_accounting="held_position"):
    """Reproduce the declared scorer, retaining support for historical reports."""
    result = frame.copy()
    signals = np.asarray(signals, dtype=bool)
    changed_fold = np.r_[
        True, result["fold"].to_numpy()[1:] != result["fold"].to_numpy()[:-1]
    ]
    previous_signal = np.r_[False, signals[:-1]]
    if trade_accounting not in {"held_position", "independent_horizons"}:
        raise ValueError("Unknown trade accounting")
    entries = (
        signals.copy()
        if trade_accounting == "independent_horizons"
        else signals & (~previous_signal | changed_fold)
    )
    result["signal"] = signals
    result["entry"] = entries
    result["cost_allowance"] = entries.astype(float) * cost_bps / 10000
    result["gross_horizon_return"] = np.where(signals, result["forward_return"], 0.0)
    result["net_horizon_return"] = (
        result["gross_horizon_return"] - result["cost_allowance"]
    )
    equity = np.cumprod(1 + result["net_horizon_return"].to_numpy())
    result["equity"] = equity
    result["pnl_contribution"] = np.r_[1.0, equity[:-1]] * result["net_horizon_return"]
    result["trade_id"] = np.where(signals, np.cumsum(entries), 0)
    trades = []
    for trade_id, rows in result.loc[signals].groupby("trade_id", sort=False):
        first = rows.iloc[0]
        net = float(np.prod(1 + rows["net_horizon_return"]) - 1)
        gap = pd.to_datetime(rows["timestamp"], utc=True).diff().dt.total_seconds() / 60
        trades.append(
            {
                "trade_id": int(trade_id),
                "fold": first["fold"],
                "entry_time": first["timestamp"],
                "last_forecast_time": rows.iloc[-1]["timestamp"],
                "entry_session": first["session"],
                "entry_threshold": float(first["threshold"]),
                "entry_direction_probability": float(first["direction_probability"]),
                "horizons": len(rows),
                "net_return": net,
                "pnl_contribution": float(rows["pnl_contribution"].sum()),
                "spans_session_dates": rows["session_date"].nunique() > 1,
                "spans_session_types": rows["session"].nunique() > 1,
                "maximum_forecast_gap_minutes": (
                    float(gap.max()) if len(rows) > 1 else 0.0
                ),
            }
        )
    return result, pd.DataFrame(trades)


def ledger_summary(rows, trades):
    returns = trades["net_return"] if len(trades) else pd.Series(dtype=float)
    wins = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())
    return {
        "samples": len(rows),
        "trade_count": len(trades),
        "net_return": float(rows.iloc[-1]["equity"] - 1),
        "bars_in_market": int(rows["signal"].sum()),
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
        "profit_factor": wins / losses if losses else None,
        "sum_positive_trade_returns": wins,
        "sum_negative_trade_returns": -losses,
        "cost_allowance_sum": float(rows["cost_allowance"].sum()),
    }


def grouped_contributions(rows, keys):
    records = []
    for values, part in rows.groupby(keys, sort=True, dropna=False):
        values = values if isinstance(values, tuple) else (values,)
        record = dict(zip(keys, values))
        record.update(
            samples=len(part),
            entries=int(part["entry"].sum()),
            active_horizons=int(part["signal"].sum()),
            pnl_contribution=float(part["pnl_contribution"].sum()),
            cost_allowance_sum=float(part["cost_allowance"].sum()),
            brier=float(
                np.mean((part["calibration_probability"] - part["actual"]) ** 2)
            ),
        )
        if "baseline_probability" in part:
            record["baseline_brier"] = float(
                np.mean((part["baseline_probability"] - part["actual"]) ** 2)
            )
        records.append(record)
    return records


def analyze_evaluation(evaluation):
    frame = prediction_frame(evaluation)
    cost = float(evaluation["cost_bps"])
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Invalid cost assumption")
    accounting = evaluation.get("trade_accounting", "held_position")
    rows, trades = ledger(frame, frame["signal"], cost, accounting)
    summary = ledger_summary(rows, trades)
    reported = evaluation["aggregate"]
    if not np.isclose(
        summary["net_return"], float(reported["net_return"]), atol=1e-10, rtol=0
    ) or summary["trade_count"] != int(reported["trade_count"]):
        raise ValueError(
            "Reconstructed return/trade count does not match the saved aggregate"
        )
    gate = []
    for passed, part in frame.groupby("gate_passed"):
        eligible = part.loc[part["direction_eligible"]]
        standalone = eligible["forward_return"] - cost / 10000
        gate.append(
            {
                "gate_passed": bool(passed),
                "samples": len(part),
                "direction_known": int(part["direction_probability"].notna().sum()),
                "direction_eligible": len(eligible),
                "selected_horizons": int(part["signal"].sum()),
                "eligible_standalone_net_positive_horizons": int(
                    (standalone > 0).sum()
                ),
                "eligible_mean_standalone_net_return": (
                    float(standalone.mean()) if len(standalone) else None
                ),
            }
        )
    counterfactuals = []
    if frame["direction_probability"].notna().all():
        policies = [
            (
                "movement_gate_disabled",
                frame["trade_enabled"]
                & frame["direction_probability"].ge(frame["threshold"]),
            )
        ]
        for threshold in (0.50, 0.55, 0.60, 0.65):
            policies.append(
                (
                    f"fixed_direction_threshold_{threshold:.2f}",
                    frame["trade_enabled"]
                    & frame["gate_passed"]
                    & frame["direction_probability"].ge(threshold),
                )
            )
        for policy, signals in policies:
            alternative_rows, alternative_trades = ledger(
                frame, signals, cost, accounting
            )
            result = ledger_summary(alternative_rows, alternative_trades)
            counterfactuals.append(
                {
                    "policy": policy,
                    **result,
                    "delta_net_return": result["net_return"] - summary["net_return"],
                }
            )
    horizon_minutes = 15 * int(evaluation.get("holding_period_bars", 4))
    spans_gaps = (
        trades.loc[trades["maximum_forecast_gap_minutes"] > horizon_minutes]
        if len(trades)
        else trades
    )
    diagnostics = {
        "reconciled_with_saved_aggregate": True,
        "trade_accounting": accounting,
        "abstained_forecasts": int((~frame["trade_enabled"]).sum()),
        "actual_policy": summary,
        "by_fold": grouped_contributions(rows, ["fold"]),
        "by_session": grouped_contributions(rows, ["session"]),
        "by_fold_session": grouped_contributions(rows, ["fold", "session"]),
        "by_entry_threshold": grouped_contributions(rows, ["threshold"]),
        "movement_gate": gate,
        "counterfactuals": counterfactuals,
        "unknown_direction_rows": int(frame["direction_probability"].isna().sum()),
        "fold_threshold_selection": [
            {
                key: fold.get(key)
                for key in (
                    "fold",
                    "decision_threshold",
                    "movement_threshold",
                    "threshold_eligible",
                    "fit_rows",
                    "calibration_rows",
                    "test_start_timestamp",
                    "test_end_timestamp",
                )
            }
            for fold in evaluation.get("folds", [])
        ],
        "calibration_threshold_selection": [
            {
                key: fold.get(key)
                for key in (
                    "fold",
                    "best_threshold",
                    "best_score",
                    "eligible",
                    "minimum_trades",
                    "selected_metrics",
                )
            }
            for fold in evaluation.get("threshold_optimization", {}).get("folds", [])
        ],
        "accounting_checks": {
            "trades_spanning_dates": (
                int(trades["spans_session_dates"].sum()) if len(trades) else 0
            ),
            "trades_spanning_session_types": (
                int(trades["spans_session_types"].sum()) if len(trades) else 0
            ),
            "trades_spanning_forecast_gaps": len(spans_gaps),
        },
        "worst_trades": (
            trades.sort_values("net_return").head(10).to_dict("records")
            if len(trades)
            else []
        ),
        "notes": [
            "Contributions use the original equity path and sum to its compounded return. Entries and costs remain assigned to their original rows.",
            (
                "Independent-horizon accounting opens/closes each selected target and charges one round-trip cost per selected horizon."
                if accounting == "independent_horizons"
                else "Legacy accounting groups consecutive signals within a fold and can span dates, sessions and forecast gaps. No missing price path is reconstructed."
            ),
            "Current-report counterfactuals preserve unsupported-fold abstention. A trade's last forecast time is not a broker fill/exit time.",
            "Standalone gate opportunities charge a round-trip cost per isolated horizon. They are descriptive and do not sum to the held-position simulation.",
            "Gate-disabled and fixed-threshold results reuse test outcomes. They are exploratory, cannot select deployable thresholds, and require later untouched validation.",
            "Profit factor is null when no losses occurred. The original scorer caps it at 10.",
        ],
    }
    return diagnostics, rows, trades


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/intraday_loss_analysis")
    )
    args = parser.parse_args()
    source = json.loads(args.report.read_text())
    analyses = {}
    ledgers = {}
    for family, candidate in source["candidates"].items():
        if not family.replace("_", "").isalnum():
            raise ValueError("Invalid candidate name")
        if "evaluation" in candidate:
            analyses[family], rows, trades = analyze_evaluation(candidate["evaluation"])
            ledgers[family] = (rows, trades)
    if not analyses:
        raise ValueError("No candidate evaluations found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.report.stem + "_losses"
    report = {
        "source_report": str(args.report.resolve()),
        "deployment": "research_only",
        "candidates": analyses,
    }
    output = args.output_dir / (prefix + ".json")
    output.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    for family, analysis in analyses.items():
        rows, trades = ledgers[family]
        rows.to_csv(args.output_dir / f"{prefix}_{family}_horizons.csv", index=False)
        trades.to_csv(args.output_dir / f"{prefix}_{family}_trades.csv", index=False)
        print(f"[LOSS SUMMARY] {family}: {analysis['actual_policy']}")
        for group in (
            "by_fold",
            "by_session",
            "by_fold_session",
            "by_entry_threshold",
            "movement_gate",
            "counterfactuals",
        ):
            for record in analysis[group]:
                print(f"[LOSS {group.upper()}] {family}: {record}")
        print(f"[LOSS ACCOUNTING] {family}: {analysis['accounting_checks']}")
        print(
            f"[LOSS THRESHOLD SELECTION] {family}: {analysis['fold_threshold_selection']}"
        )
        print(
            f"[LOSS CALIBRATION THRESHOLDS] {family}: {analysis['calibration_threshold_selection']}"
        )
    print(
        "[LOSS NOTE] Counterfactuals reuse test outcomes and require later untouched validation."
    )
    print(f"[LOSS REPORT] {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
