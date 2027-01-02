"""Audit a frozen monthly daily holdout without fitting, downloads or promotion."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_model.monthly_pooled_core import DAILY_CONTRACT, predictions
from train_model.pooled_model_evaluation import score
from train_model.test_pooled_holdout import digest

COST_BPS = 10.0


def path_return(values):
    values = np.asarray(values, dtype=float)
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return {
        "net_return": float(equity[-1] - 1.0),
        "max_drawdown": float(np.min(equity / peaks - 1.0)),
    }


def validate_rows(rows):
    rows = rows.copy().reset_index(drop=True)
    required = {"timestamp", "label_end", "probability", "threshold", "forward_return"}
    if rows.empty or required - set(rows):
        raise ValueError("Missing daily prediction rows or required columns")
    for name in ("timestamp", "label_end"):
        rows[name] = pd.to_datetime(rows[name], utc=True, errors="raise")
    if (
        rows.timestamp.isna().any()
        or rows.label_end.isna().any()
        or not rows.timestamp.is_monotonic_increasing
        or rows.timestamp.duplicated().any()
        or not rows.label_end.gt(rows.timestamp).all()
    ):
        raise ValueError("Daily intervals must be sorted, unique and forward-looking")
    if (
        len(rows) > 1
        and (
            rows.label_end.iloc[:-1].to_numpy() > rows.timestamp.iloc[1:].to_numpy()
        ).any()
    ):
        raise ValueError("Daily return intervals overlap")
    for name in ("probability", "threshold", "forward_return"):
        rows[name] = pd.to_numeric(rows[name], errors="raise")
        if not np.isfinite(rows[name]).all():
            raise ValueError(f"Non-finite {name}")
    if (
        not rows.probability.between(0, 1).all()
        or not rows.threshold.between(0, 1, inclusive="right").all()
    ):
        raise ValueError("Invalid probability or supported entry threshold")
    if rows.threshold.nunique() != 1:
        raise ValueError("Frozen holdout threshold must remain fixed")
    if not rows.forward_return.gt(-1).all():
        raise ValueError("Return is at or below -100%")
    if "fold" in rows and rows.fold.nunique() != 1:
        raise ValueError("Audit requires one frozen holdout, not concatenated folds")
    if "trade_enabled" in rows and not rows.trade_enabled.eq(True).all():
        raise ValueError("Frozen candidate has an unsupported threshold")
    return rows


def daily_ledger(rows):
    rows = validate_rows(rows)
    signals = rows.probability.ge(rows.threshold).to_numpy()
    entries = signals & ~np.r_[False, signals[:-1]]
    rows["signal"] = signals
    rows["entry"] = entries
    rows["episode_id"] = np.where(signals, np.cumsum(entries), 0)
    rows["cost_allowance"] = entries.astype(float) * COST_BPS / 10000
    rows["strategy_return"] = (
        np.where(signals, rows.forward_return, 0) - rows.cost_allowance
    )
    rows["benchmark_return"] = rows.forward_return.copy()
    rows.loc[0, "benchmark_return"] -= COST_BPS / 10000
    for name in ("strategy", "benchmark"):
        if not rows[f"{name}_return"].gt(-1).all():
            raise ValueError("Net return is at or below -100% after costs")
        rows[f"{name}_equity"] = (1 + rows[f"{name}_return"]).cumprod()
        before = rows[f"{name}_equity"].shift(1, fill_value=1.0)
        rows[f"{name}_contribution"] = before * rows[f"{name}_return"]
    episodes = []
    for number, group in rows.loc[rows.signal].groupby("episode_id", sort=False):
        last_index = group.index[-1]
        boundary = last_index == rows.index[-1]
        episodes.append(
            {
                "episode_id": int(number),
                "entry_time": group.timestamp.iloc[0].isoformat(),
                "mark_time": group.label_end.iloc[-1].isoformat(),
                "end_reason": "holdout_boundary_mark" if boundary else "signal_off",
                "closed_by_signal": not boundary,
                "holding_sessions": len(group),
                "calendar_days": float(
                    (group.label_end.iloc[-1] - group.timestamp.iloc[0]).total_seconds()
                    / 86400
                ),
                "gross_return": float(np.prod(1 + group.forward_return) - 1),
                **path_return(group.strategy_return),
                "pnl_contribution": float(group.strategy_contribution.sum()),
                "cost_allowance_sum": float(group.cost_allowance.sum()),
            }
        )
    return rows, episodes


def subperiod(group, label):
    return {
        "period": str(label),
        "start": group.timestamp.iloc[0].isoformat(),
        "end": group.label_end.iloc[-1].isoformat(),
        "sessions": len(group),
        "sessions_invested": int(group.signal.sum()),
        "episodes_started": int(group.entry.sum()),
        "strategy": path_return(group.strategy_return),
        "benchmark": path_return(group.benchmark_return),
        "strategy_contribution": float(group.strategy_contribution.sum()),
        "benchmark_contribution": float(group.benchmark_contribution.sum()),
        "cost_allowance_sum": float(group.cost_allowance.sum()),
    }


def concentration(ledger, episodes):
    positive_episode = [max(0.0, item["pnl_contribution"]) for item in episodes]
    positive_day = ledger.strategy_contribution.clip(lower=0).to_numpy()
    episode_total, day_total = sum(positive_episode), float(positive_day.sum())
    result = {
        "share_denominator": "sum of positive normalized-wealth PnL contributions, not total net profit",
        "largest_episode_share_of_positive_pnl": (
            max(positive_episode) / episode_total if episode_total else None
        ),
        "largest_day_share_of_positive_pnl": (
            float(positive_day.max() / day_total) if day_total else None
        ),
        "top_five_days_share_of_positive_pnl": (
            float(np.sort(positive_day)[-5:].sum() / day_total) if day_total else None
        ),
        "without_best_episode_net_return": None,
        "best_episode_id": None,
        "exclusion_definition": "Remove the entire best episode including its cost; compound remaining intervals. Diagnostic only.",
    }
    if episodes:
        best = max(episodes, key=lambda item: item["pnl_contribution"])
        returns = ledger.strategy_return.where(
            ledger.episode_id.ne(best["episode_id"]), 0
        )
        result.update(
            best_episode_id=best["episode_id"],
            without_best_episode_net_return=path_return(returns)["net_return"],
        )
    return result


def analyze(rows, expected_metrics):
    ledger, episodes = daily_ledger(rows)
    metrics = score(rows, COST_BPS, "daily")
    for key in (
        "samples",
        "trade_count",
        "bars_in_market",
        "net_return",
        "profit_factor",
        "max_drawdown",
        "brier_score",
        "baseline_brier_score",
    ):
        observed, expected = metrics.get(key), expected_metrics.get(key)
        if observed is None or expected is None:
            matches = observed is None and expected is None
        else:
            matches = bool(np.isclose(observed, expected, rtol=1e-10, atol=1e-12))
        if not matches:
            raise ValueError(
                f"Frozen result does not reproduce: {key}: {observed} != {expected}"
            )
    actual_return = float(ledger.strategy_equity.iloc[-1] - 1)
    if (
        len(episodes) != metrics["trade_count"]
        or not np.isclose(actual_return, metrics["net_return"], atol=1e-12, rtol=0)
        or not np.isclose(
            sum(item["pnl_contribution"] for item in episodes),
            actual_return,
            atol=1e-12,
            rtol=0,
        )
    ):
        raise ValueError("Episode accounting does not reconcile with the frozen scorer")
    gaps = [
        {
            "previous_label_end": ledger.label_end.iloc[i - 1].isoformat(),
            "next_timestamp": ledger.timestamp.iloc[i].isoformat(),
        }
        for i in range(1, len(ledger))
        if ledger.label_end.iloc[i - 1] != ledger.timestamp.iloc[i]
    ]
    # Assign the close-to-close return to its ending session; do not restart
    # positions or charge extra entry costs at month/block boundaries.
    months = ledger.label_end.dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
    monthly = [
        subperiod(group, label) for label, group in ledger.groupby(months, sort=True)
    ]
    blocks = [
        subperiod(ledger.iloc[indexes], f"block_{number}")
        for number, indexes in enumerate(
            np.array_split(np.arange(len(ledger)), min(3, len(ledger))), 1
        )
    ]
    strategy, benchmark = path_return(ledger.strategy_return), path_return(
        ledger.benchmark_return
    )
    report = {
        "version": 1,
        "cost_bps": COST_BPS,
        "production_promotion": False,
        "policy_changed": False,
        "accounting": "held_position; full round-trip cost allowance subtracted on entry; flat cash earns zero",
        "benchmark_definition": "Buy and hold over identical saved return intervals, with one 10-bps round-trip allowance at the first interval",
        "continuous_buy_and_hold_comparable": not gaps,
        "interval_gaps": gaps,
        "warnings": (
            [
                "Saved intervals contain gaps: benchmark is not continuous buy-and-hold; do not infer timing edge"
            ]
            if gaps
            else []
        ),
        "samples": len(ledger),
        "sessions_invested": int(ledger.signal.sum()),
        "exposure_fraction": float(ledger.signal.mean()),
        "episode_count": len(episodes),
        "signal_closed_episode_count": sum(
            item["closed_by_signal"] for item in episodes
        ),
        "boundary_marked_episode_count": sum(
            not item["closed_by_signal"] for item in episodes
        ),
        "average_holding_sessions": (
            float(np.mean([item["holding_sessions"] for item in episodes]))
            if episodes
            else None
        ),
        "strategy": strategy,
        "benchmark": benchmark,
        "return_difference": strategy["net_return"] - benchmark["net_return"],
        "drawdown_difference": strategy["max_drawdown"] - benchmark["max_drawdown"],
        "comparison_note": "Return difference is descriptive, not risk-adjusted alpha or a significance test",
        "saved_metrics_reconciled": True,
        "saved_metrics": metrics,
        "episodes": episodes,
        "monthly": monthly,
        "chronological_blocks": blocks,
        "subperiod_accounting": "Intervals assigned by label-end New York date; existing position/cost path carried across boundaries; contributions sum to full-window return",
        "concentration": concentration(ledger, episodes),
    }
    return report, ledger


def load_campaign(root, symbol):
    root = Path(root).resolve()
    if not symbol or not symbol.isalnum():
        raise ValueError("Daily audit symbol must be alphanumeric")
    target = f"{symbol}__daily"
    manifest_path = root / "campaign.json"
    manifest = json.loads(manifest_path.read_text())
    if float(manifest["policy"]["cost_bps"]) != COST_BPS:
        raise ValueError("Frozen campaign cost is not 10 bps")
    entry = manifest["candidates"][target]
    candidate_path = root / "frozen" / f"{target}.joblib"
    panel_path = root / f"confirmation_{target}.joblib"
    result_path = root / f"confirmation_{target}.json"
    inputs = {
        path: digest(path)
        for path in (manifest_path, candidate_path, panel_path, result_path)
    }
    if (
        inputs[candidate_path] != entry["candidate_sha256"]
        or inputs[panel_path] != entry["confirmation_panel_sha256"]
    ):
        raise ValueError("Frozen candidate or confirmation dataset changed")
    artifact = joblib.load(candidate_path)
    panel = joblib.load(panel_path)
    if (
        artifact.get("symbol") != symbol
        or artifact.get("mode") != "daily"
        or artifact.get("feature_contract") != DAILY_CONTRACT
    ):
        raise ValueError("Frozen candidate is not the selected pooled daily model")
    start, end = pd.Timestamp(entry["confirmation_start"]), pd.Timestamp(
        entry["confirmation_end"]
    )
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("Invalid frozen confirmation window")
    for field in ("training_data_through", "threshold_selection_data_through"):
        through = pd.Timestamp(artifact[field])
        if through.tzinfo is None or through >= start:
            raise ValueError(f"{field} overlaps the frozen holdout")
    if (
        pd.Timestamp(artifact["monthly_selection"]["confirmation_start"]) != start
        or pd.Timestamp(artifact["monthly_selection"]["confirmation_end"]) != end
    ):
        raise ValueError("Frozen artifact and campaign windows differ")
    stamps, ends = pd.to_datetime(panel.timestamp, utc=True), pd.to_datetime(
        panel.label_end, utc=True
    )
    if not (panel.symbol.eq(symbol) & stamps.ge(start) & ends.lt(end)).all():
        raise ValueError(
            "Confirmation dataset contains other symbols or out-of-window rows"
        )
    rows = predictions(artifact, panel, start, end)
    if len(rows) != len(panel):
        raise ValueError("Audit unexpectedly dropped saved daily observations")
    saved = json.loads(result_path.read_text())
    report, ledger = analyze(rows, saved["metrics"])
    report.update(
        symbol=symbol,
        mode="daily",
        selected=entry["selected"],
        confirmation_start=str(start),
        confirmation_end=str(end),
        provenance={str(path): value for path, value in inputs.items()},
        frozen_campaign_pipeline_signature=manifest.get("pipeline_signature"),
        frozen_result_accepted=saved.get("accepted"),
        frozen_rejection_reasons=saved.get("reasons", []),
    )
    if any(digest(path) != value for path, value in inputs.items()):
        raise ValueError("Frozen inputs changed during the audit")
    return report, ledger


def run(campaign_dir, output_dir, symbol="ABBV"):
    campaign_dir, output_dir = Path(campaign_dir).resolve(), Path(output_dir).resolve()
    if output_dir == campaign_dir or campaign_dir in output_dir.parents:
        raise ValueError("Audit output must be outside the frozen campaign")
    report, ledger = load_campaign(campaign_dir, symbol)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_dir / f"{symbol}_daily_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    ledger.to_csv(output / "daily_ledger.csv", index=False)
    pd.DataFrame(report["episodes"]).to_csv(output / "episodes.csv", index=False)
    periods = []
    for name in ("monthly", "chronological_blocks"):
        for row in report[name]:
            flat = {
                key: value
                for key, value in row.items()
                if key not in ("strategy", "benchmark")
            }
            flat["grouping"] = name
            for kind in ("strategy", "benchmark"):
                flat.update(
                    {f"{kind}_{key}": value for key, value in row[kind].items()}
                )
            periods.append(flat)
    pd.DataFrame(periods).to_csv(output / "subperiods.csv", index=False)
    print(
        f"[DAILY AUDIT SOURCE] {symbol}: {report['selected']}; saved_metrics_reconciled=True; cost_bps={COST_BPS}"
    )
    print(
        f"[DAILY AUDIT SUMMARY] samples={report['samples']} invested={report['sessions_invested']} exposure={report['exposure_fraction']:.2%} episodes={report['episode_count']}"
    )
    print(
        f"[DAILY AUDIT BENCHMARK] strategy={report['strategy']} buy_hold={report['benchmark']} return_difference={report['return_difference']:.6f} continuous={report['continuous_buy_and_hold_comparable']}"
    )
    for episode in report["episodes"]:
        print(f"[DAILY AUDIT EPISODE] {episode}")
    for name in ("monthly", "chronological_blocks"):
        for period in report[name]:
            print(f"[DAILY AUDIT SUBPERIOD] {name}: {period}")
    print(f"[DAILY AUDIT CONCENTRATION] {report['concentration']}")
    for warning in report["warnings"]:
        print(f"[DAILY AUDIT WARNING] {warning}")
    print(f"[DAILY AUDIT REPORT] {output / 'audit.json'}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", required=True, type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/daily_model_audit")
    )
    parser.add_argument("--symbol", default="ABBV")
    args = parser.parse_args(argv)
    run(args.campaign_dir, args.output_dir, args.symbol.upper())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
