"""Inspect rejected paper quotes and reprice frozen research forecasts.

Default remains 10 bps. No refitting, order mutation or configuration changes.
"""

import argparse
from collections import Counter, defaultdict
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from checks.paper_execution_costs import (
    measure_fills,
    quote_key,
    timestamp,
    valid_quote,
    verified_paper_api,
    value,
)
from predictive_model.model_evaluation import _metrics_from_signals
from predictive_model.time_features import intraday_session_types
from train_model.analyze_intraday_losses import prediction_frame

COST_GRID = (5.0, 7.5, 10.0, 15.0)
DEFAULT_COST_BPS = 10.0
CONDITION_FIELDS = ("c", "bx", "ax", "z")


def same_quote(left, right):
    """Condition enrichment must never replace a saved price/timestamp."""
    try:
        return timestamp(left["t"]) == timestamp(right["t"]) and all(
            float(left[field]) == float(right[field])
            for field in ("bp", "ap", "bs", "as")
        )
    except (ValueError, TypeError, KeyError):
        return False


def enrich_conditions(snapshot, api, now=None):
    result = copy.deepcopy(snapshot)
    now = timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    counts = Counter()
    denied = None
    for number, (key, lookup) in enumerate(result["quotes"].items(), 1):
        raw = lookup.get("raw")
        if raw is None:
            counts["no_saved_quote"] += 1
            continue
        if raw.get("c") is not None and raw.get("z") is not None:
            counts["already_captured"] += 1
            continue
        if denied:
            lookup["condition_enrichment"] = "access_denied"
            counts["access_denied"] += 1
            continue
        symbol, point = key.split("|", 1)
        when = timestamp(point)
        if when > now - pd.Timedelta(minutes=16):
            lookup["condition_enrichment"] = "too_recent_for_historical_protocol"
            counts[lookup["condition_enrichment"]] += 1
            continue
        try:
            fetched = next(
                iter(
                    api.get_quotes_iter(
                        symbol,
                        start=(when - pd.Timedelta(seconds=60)).isoformat(),
                        end=when.isoformat(),
                        limit=1,
                        feed="sip",
                        sort="desc",
                        raw=True,
                    )
                ),
                None,
            )
            if fetched is None or not same_quote(raw, fetched):
                lookup["condition_enrichment"] = "quote_identity_mismatch"
            else:
                for field in CONDITION_FIELDS:
                    if field in fetched:
                        raw[field] = fetched[field]
                lookup["condition_enrichment"] = (
                    "matched"
                    if raw.get("c") is not None
                    else "provider_conditions_missing"
                )
            counts[lookup["condition_enrichment"]] += 1
        except Exception as exc:
            lookup["condition_enrichment"] = "api_error"
            lookup["condition_error"] = f"{type(exc).__name__}: {exc}"
            counts["api_error"] += 1
            if str(getattr(exc, "status_code", "")) in ("401", "403") or any(
                text in str(exc).lower()
                for text in ("unauthorized", "forbidden", "permission", "subscription")
            ):
                denied = lookup["condition_error"]
        if number % 25 == 0:
            print(
                f"[QUOTE ENRICH PROGRESS] {number}/{len(result['quotes'])} quote references"
            )
    maps = {}
    map_errors = {}
    tapes = {
        lookup["raw"].get("z")
        for lookup in result["quotes"].values()
        if lookup.get("raw")
    }
    for tape in sorted(tape for tape in tapes if tape in ("A", "B", "C")):
        try:
            mapping = api.data_get(
                "/stocks/meta/conditions/quote", data={"tape": tape}, api_version="v2"
            )
            if not isinstance(mapping, dict):
                raise ValueError("Condition mapping must be a code/name dictionary")
            maps[tape] = mapping
        except Exception as exc:
            map_errors[tape] = f"{type(exc).__name__}: {exc}"
    result["quote_condition_maps"] = maps
    result["condition_enrichment_summary"] = {
        "counts": dict(counts),
        "access_error": denied,
        "mapping_errors": map_errors,
    }
    return result


def age_band(age):
    if age is None:
        return "unknown"
    if age < 0:
        return "future"
    for upper, label in (
        (0.5, "0-0.5s"),
        (1, "0.5-1s"),
        (2, "1-2s"),
        (5, "2-5s"),
        (15, "5-15s"),
        (60, "15-60s"),
    ):
        if age <= upper:
            return label
    return ">60s"


def quote_evidence(snapshot, maximum_age=2.0):
    rows = measure_fills(snapshot, maximum_age)
    evidence = []
    for row in rows:
        for reference in ("arrival", "fill"):
            point = row.get(f"{reference}_time")
            if point is None:
                continue
            key = quote_key(row["symbol"], point)
            lookup = snapshot["quotes"].get(key, {})
            raw = lookup.get("raw") or {}
            try:
                age = (timestamp(point) - timestamp(raw.get("t"))).total_seconds()
            except (TypeError, ValueError):
                age = None
            conditions = raw.get("c")
            captured = isinstance(conditions, list) and all(
                isinstance(code, str) for code in conditions
            )
            tape = raw.get("z")
            mapping = snapshot.get("quote_condition_maps", {}).get(tape, {})
            names = (
                [str(mapping.get(code, "unmapped")) for code in conditions]
                if captured
                else []
            )
            item = {
                "fill_id": row["fill_id"],
                "order_id": row["order_id"],
                "symbol": row["symbol"],
                "session": row["session"],
                "reference": reference,
                "quote_key": key,
                "status": row.get(f"{reference}_quote_status", "not_attempted"),
                "age_seconds": age,
                "age_band": age_band(age),
                "conditions_captured": captured,
                "condition_codes": conditions if captured else None,
                "condition_names": names,
                "tape": tape,
                "bid_exchange": raw.get("bx"),
                "ask_exchange": raw.get("ax"),
                "condition_enrichment": lookup.get(
                    "condition_enrichment", "not_requested"
                ),
            }
            # Diagnostic only. Do not silently relax the two-second cost audit.
            if age is not None and age > maximum_age and not lookup.get("error"):
                structural, reason = valid_quote(raw, point, max(age, maximum_age))
                item["other_price_size_checks_pass"] = structural is not None
            evidence.append(item)
    groups = defaultdict(list)
    for row in evidence:
        groups[(row["symbol"], row["session"], row["reference"], row["status"])].append(
            row
        )
    summaries = []
    for (symbol, session, reference, status), group in sorted(groups.items()):
        ages = [row["age_seconds"] for row in group if row["age_seconds"] is not None]
        code_counts = Counter(
            (
                "|".join(row["condition_codes"])
                if row["conditions_captured"]
                else "unknown"
            )
            for row in group
        )
        name_counts = Counter(
            (
                "|".join(row["condition_names"])
                if row["conditions_captured"]
                else "unknown"
            )
            for row in group
        )
        summaries.append(
            {
                "symbol": symbol,
                "session": session,
                "reference": reference,
                "status": status,
                "fill_references": len(group),
                "distinct_orders": len({row["order_id"] for row in group}),
                "unique_quote_references": len({row["quote_key"] for row in group}),
                "age_bands": dict(Counter(row["age_band"] for row in group)),
                "age_mean_seconds": float(np.mean(ages)) if ages else None,
                "age_median_seconds": float(np.median(ages)) if ages else None,
                "age_p90_seconds": float(np.quantile(ages, 0.9)) if ages else None,
                "conditions_known_references": sum(
                    row["conditions_captured"] for row in group
                ),
                "condition_codes": dict(code_counts),
                "condition_names": dict(name_counts),
                "age_rejected_other_checks_pass": sum(
                    row.get("other_price_size_checks_pass", False) for row in group
                ),
            }
        )
    return {
        "freshness_limit_seconds_unchanged": maximum_age,
        "groups": summaries,
        "enrichment": snapshot.get("condition_enrichment_summary"),
        "condition_maps": snapshot.get("quote_condition_maps", {}),
        "notes": [
            "Unknown condition metadata is never treated as a regular quote. Names are decoded only with the API's matching tape mapping.",
            "A one-flag condition applies to both sides; a two-flag list identifies bid then ask. Codes are reported without changing quote acceptance.",
            "Quote age alone does not establish that the last displayed price ceased to be valid. This diagnostic does not relax freshness or condition checks.",
            "Counts are fill references and can repeat a submission quote for partial fills. Distinct orders/reference keys are reported separately.",
        ],
    }, evidence


def frozen_sensitivity(report):
    results = {}
    csv_rows = []
    for name, candidate in report["candidates"].items():
        if "evaluation" not in candidate:
            results[name] = {"source_error": candidate.get("error", "no evaluation")}
            continue
        evaluation = candidate["evaluation"]
        if evaluation.get(
            "trade_accounting"
        ) != "independent_horizons" or not np.isclose(
            float(evaluation.get("cost_bps", -1)), DEFAULT_COST_BPS, rtol=0, atol=1e-12
        ):
            raise ValueError(
                "Sensitivity requires an independent-horizon report with the unchanged 10-bps default"
            )
        frame = prediction_frame(evaluation)
        periods = max(1, 252 * 26 // int(evaluation["holding_period_bars"]))
        signals = frame["signal"].to_numpy()
        original = _metrics_from_signals(
            frame,
            signals,
            DEFAULT_COST_BPS,
            periods,
            trade_accounting="independent_horizons",
        )
        for key in ("net_return", "trade_count", "profit_factor", "max_drawdown"):
            if not np.isclose(
                original[key], evaluation["aggregate"][key], rtol=0, atol=1e-10
            ):
                raise ValueError(f"10-bps control does not reconcile for {name}/{key}")
        sessions = intraday_session_types(
            pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
        )
        groups = {"all": frame}
        groups.update(
            {
                session: frame.loc[sessions.eq(session).to_numpy()]
                for session in ("regular", "premarket", "after_hours")
            }
        )
        by_cost = []
        for cost in COST_GRID:
            record = {
                "cost_bps": cost,
                "default": cost == DEFAULT_COST_BPS,
                "scopes": {},
            }
            for scope, part in groups.items():
                if part.empty:
                    continue
                metrics = _metrics_from_signals(
                    part,
                    part["signal"].to_numpy(),
                    cost,
                    periods,
                    trade_accounting="independent_horizons",
                )
                record["scopes"][scope] = metrics
                csv_rows.append(
                    {
                        "candidate": name,
                        "scope": scope,
                        "cost_bps": cost,
                        "default": cost == DEFAULT_COST_BPS,
                        **metrics,
                    }
                )
            by_cost.append(record)
        results[name] = {
            "method": "frozen_policy_repricing",
            "ten_bps_reconciled": True,
            "by_cost": by_cost,
            "original_research_session_checks": candidate.get(
                "research_session_checks", candidate.get("session_assessment")
            ),
        }
    if not any("by_cost" in row for row in results.values()):
        raise ValueError("No valid saved evaluations found")
    return {
        "default_cost_bps": DEFAULT_COST_BPS,
        "cost_grid_bps": list(COST_GRID),
        "candidates": results,
        "notes": [
            "Only execution charges change. Features, labels, probabilities, thresholds, selected timestamps and unsupported-fold abstentions are frozen.",
            "Labels and calibration targets remain exactly as stored in the 10-bps source report. They are not relabelled for alternative costs. These are not refitted candidates or validation results for alternative target definitions.",
            "No alternative-cost promotion check or winner selection is performed. Original 10-bps session checks are retained as source evidence.",
            "Uniform costs in extended sessions are hypothetical because the paper audit did not establish extended-hours execution costs. Session returns compound independently and do not sum to the aggregate return.",
            "No model, quote-freshness rule or configured transaction-cost default is changed.",
        ],
    }, csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-snapshot", type=Path, required=True)
    parser.add_argument("--comparison-report", type=Path, required=True)
    parser.add_argument(
        "--enrich-conditions",
        action="store_true",
        help="Read matching historical quote metadata using the verified paper account",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs_paper/execution_cost_sensitivity")
    )
    args = parser.parse_args()
    snapshot = json.loads(args.audit_snapshot.read_text())
    if snapshot.get("environment") != "paper" or snapshot.get("feed") != "sip":
        raise ValueError("Requires a saved paper/SIP audit snapshot")
    if args.enrich_conditions:
        snapshot = enrich_conditions(snapshot, verified_paper_api())
    quote_report, evidence = quote_evidence(snapshot)
    model_report = json.loads(args.comparison_report.read_text())
    sensitivity, csv_rows = frozen_sensitivity(model_report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = args.output_dir / f"ABBV_cost_sensitivity_{stamp}"
    result = {
        "audit_snapshot": str(args.audit_snapshot.resolve()),
        "comparison_report": str(args.comparison_report.resolve()),
        "quote_diagnostics": quote_report,
        "sensitivity": sensitivity,
        "configuration_changed": False,
    }
    base.with_suffix(".json").write_text(
        json.dumps(result, indent=2, default=str, allow_nan=False) + "\n"
    )
    pd.DataFrame(evidence).to_csv(str(base) + "_quotes.csv", index=False)
    pd.DataFrame(csv_rows).to_csv(str(base) + "_models.csv", index=False)
    if args.enrich_conditions:
        Path(str(base) + "_enriched_snapshot.json").write_text(
            json.dumps(snapshot, indent=2, default=str, allow_nan=False) + "\n"
        )
    for group in quote_report["groups"]:
        print(f"[QUOTE DIAGNOSTIC] {group}")
    print(f"[QUOTE ENRICHMENT] {quote_report['enrichment']}")
    for name, row in sensitivity["candidates"].items():
        for case in row.get("by_cost", []):
            for scope, metrics in case["scopes"].items():
                print(
                    f"[COST SENSITIVITY] {name}/{scope} cost_bps={case['cost_bps']} default={case['default']} trades={metrics['trade_count']} net_return={metrics['net_return']:.8f} profit_factor={metrics['profit_factor']:.6f}"
                )
    print(
        "[COST DEFAULT] 10 bps unchanged; saved policies frozen; no promotion or refitting"
    )
    print(f"[COST SENSITIVITY REPORT] {base.with_suffix('.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
