"""Read-only paper fill/quote audit. Never submits, cancels or replaces orders."""

import argparse
from collections import Counter, defaultdict, deque
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from predictive_model.time_features import intraday_session_types


def value(record, key, default=None):
    return (
        record.get(key, default)
        if isinstance(record, dict)
        else getattr(record, key, default)
    )


def timestamp(text):
    result = pd.Timestamp(text)
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError("An explicit timezone-aware timestamp is required")
    return result.tz_convert("UTC")


def quote_key(symbol, when):
    return f"{symbol}|{timestamp(when).isoformat()}"


def valid_quote(raw, when, maximum_age):
    if raw is None:
        return None, "missing_quote"
    try:
        t = timestamp(raw["t"])
        bid, ask = float(raw["bp"]), float(raw["ap"])
        age = (timestamp(when) - t).total_seconds()
        if age < 0:
            return None, "future_quote_rejected"
        if age > maximum_age:
            return None, "stale_quote_rejected"
        if not (np.isfinite(bid) and np.isfinite(ask) and 0 < bid <= ask):
            return None, "invalid_bid_ask"
        if any(
            raw.get(size) is not None and float(raw[size]) <= 0 for size in ("bs", "as")
        ):
            return None, "zero_quote_size"
        mid = bid + (ask - bid) / 2
        return {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "age_seconds": age,
            "timestamp": t.isoformat(),
            "spread_bps": 10000 * (ask - bid) / mid,
        }, "ok"
    except (ValueError, TypeError, KeyError, OverflowError):
        return None, "invalid_quote"


def fetch_fills(api, start, end, symbols, page_size=100):
    fills = []
    seen = set()
    cursor = None
    while True:
        page = api.get_activities(
            activity_types="FILL",
            after=start.isoformat(),
            until=end.isoformat(),
            direction="asc",
            page_size=page_size,
            page_token=cursor,
        )
        if not page:
            break
        next_id = value(page[-1], "id")
        if next_id is None or not str(next_id):
            raise ValueError("Fill activity has no unique ID")
        next_cursor = str(next_id)
        if next_cursor == cursor and len(page) >= page_size:
            raise ValueError("Fill pagination failed to advance")
        for item in page:
            identity = value(item, "id")
            if identity is None or not str(identity):
                raise ValueError("Fill activity has no unique ID")
            fill_id = str(identity)
            if fill_id in seen:
                continue
            seen.add(fill_id)
            if str(value(item, "symbol", "")).upper() not in symbols:
                continue
            fill = {
                key: value(item, key)
                for key in (
                    "id",
                    "order_id",
                    "symbol",
                    "side",
                    "qty",
                    "price",
                    "transaction_time",
                )
            }
            # Canonicalize broker timestamps, never substitute local log times.
            fill["transaction_time"] = timestamp(fill["transaction_time"]).isoformat()
            if start <= timestamp(fill["transaction_time"]) < end:
                fills.append(fill)
        if len(page) < page_size:
            break
        cursor = next_cursor
    return sorted(
        fills, key=lambda fill: (timestamp(fill["transaction_time"]), str(fill["id"]))
    )


def collect_snapshot(api, start, end, symbols, maximum_age):
    fills = fetch_fills(api, start, end, set(symbols))
    orders = {}
    quotes = {}
    order_errors = {}
    quote_errors = Counter()
    denied = None
    for number, fill in enumerate(fills, 1):
        order_id = str(fill.get("order_id") or "")
        if order_id not in orders:
            try:
                order = api.get_order(order_id)
                orders[order_id] = {
                    key: value(order, key)
                    for key in (
                        "id",
                        "symbol",
                        "side",
                        "type",
                        "submitted_at",
                        "created_at",
                        "extended_hours",
                        "status",
                    )
                }
                for name in ("submitted_at", "created_at"):
                    if orders[order_id][name] is not None:
                        orders[order_id][name] = timestamp(
                            orders[order_id][name]
                        ).isoformat()
            except Exception as exc:
                orders[order_id] = {}
                order_errors[order_id] = f"{type(exc).__name__}: {exc}"
        points = [fill["transaction_time"]]
        order = orders[order_id]
        arrival = order.get("submitted_at")
        if arrival:
            points.append(arrival)
        for point in points:
            key = quote_key(fill["symbol"], point)
            if key in quotes:
                continue
            if denied:
                quotes[key] = {"raw": None, "error": denied}
                continue
            try:
                when = timestamp(point)
                raw = next(
                    iter(
                        api.get_quotes_iter(
                            fill["symbol"],
                            start=(
                                when - pd.Timedelta(seconds=max(60, maximum_age))
                            ).isoformat(),
                            end=when.isoformat(),
                            limit=1,
                            feed="sip",
                            sort="desc",
                            raw=True,
                        )
                    ),
                    None,
                )
                quotes[key] = {
                    "raw": (
                        {
                            field: value(raw, field)
                            for field in (
                                "t",
                                "bp",
                                "ap",
                                "bs",
                                "as",
                                "c",
                                "bx",
                                "ax",
                                "z",
                            )
                        }
                        if raw is not None
                        else None
                    )
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                quotes[key] = {"raw": None, "error": error}
                quote_errors[type(exc).__name__] += 1
                if str(getattr(exc, "status_code", "")) in ("401", "403") or any(
                    text in error.lower()
                    for text in (
                        "unauthorized",
                        "forbidden",
                        "subscription",
                        "permission",
                    )
                ):
                    denied = error
        if number % 25 == 0:
            print(f"[COST PROGRESS] Read {number}/{len(fills)} individual fills")
    return {
        "environment": "paper",
        "feed": "sip",
        "account_verified": True,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "symbols": symbols,
        "fills": fills,
        "orders": orders,
        "quotes": quotes,
        "order_errors": order_errors,
        "quote_errors": dict(quote_errors),
        "quote_access_error": denied,
    }


def measure_fills(snapshot, maximum_age):
    rows = []
    for fill in snapshot["fills"]:
        base = {
            "fill_id": str(fill.get("id")),
            "order_id": str(fill.get("order_id") or ""),
            "symbol": str(fill.get("symbol", "")).upper(),
            "side": str(fill.get("side", "")).lower(),
        }
        try:
            when = timestamp(fill["transaction_time"])
            price, quantity = float(fill["price"]), float(fill["qty"])
            if base["side"] not in ("buy", "sell") or not (
                np.isfinite(price)
                and np.isfinite(quantity)
                and price > 0
                and quantity > 0
            ):
                raise ValueError("invalid fill")
        except (ValueError, TypeError, KeyError):
            rows.append(dict(base, measurement_status="invalid_fill"))
            continue
        order = snapshot["orders"].get(base["order_id"], {})
        if order and (
            str(order.get("symbol", "")).upper() != base["symbol"]
            or str(order.get("side", "")).lower() != base["side"]
        ):
            order = {}
        sign = 1 if base["side"] == "buy" else -1
        row = dict(
            base,
            fill_time=when.isoformat(),
            price=price,
            qty=quantity,
            session=intraday_session_types(pd.DatetimeIndex([when])).iloc[0],
            session_date=when.tz_convert("America/New_York").date().isoformat(),
            order_type=str(order.get("type") or "unknown").lower(),
            measurement_status="partial",
            arrival_reference="broker_submitted_at",
        )
        points = {"fill": when}
        try:
            arrival = timestamp(order.get("submitted_at"))
            if arrival > when:
                raise ValueError("submission after fill")
            points["arrival"] = arrival
            row["arrival_time"] = arrival.isoformat()
            row["arrival_session"] = intraday_session_types(
                pd.DatetimeIndex([arrival])
            ).iloc[0]
            row["arrival_date"] = (
                arrival.tz_convert("America/New_York").date().isoformat()
            )
            row["broker_submission_to_fill_seconds"] = (when - arrival).total_seconds()
        except (TypeError, ValueError):
            row["arrival_quote_status"] = "missing_or_invalid_submission_timestamp"
        for name, point in points.items():
            lookup = snapshot["quotes"].get(quote_key(base["symbol"], point), {})
            quote, status = valid_quote(lookup.get("raw"), point, maximum_age)
            row[f"{name}_quote_status"] = (
                "quote_api_error" if lookup.get("error") else status
            )
            if quote is None or lookup.get("error"):
                continue
            for key, number in quote.items():
                row[f"{name}_{key}"] = number
            touch = quote["ask"] if sign == 1 else quote["bid"]
            row[f"{name}_midpoint_cost_bps"] = (
                sign * (price - quote["mid"]) / quote["mid"] * 10000
            )
            row[f"{name}_beyond_touch_bps"] = (
                sign * (price - touch) / quote["mid"] * 10000
            )
            row[f"{name}_half_spread_bps"] = quote["spread_bps"] / 2
        if row.get("arrival_mid") and row.get("fill_mid"):
            row["signed_market_drift_bps"] = (
                sign
                * (row["fill_mid"] - row["arrival_mid"])
                / row["arrival_mid"]
                * 10000
            )
            row["measurement_status"] = "complete"
        rows.append(row)
    return sorted(rows, key=lambda row: (row.get("fill_time", ""), row["fill_id"]))


def matched_portions(rows):
    inventory = defaultdict(deque)
    pairs = []
    unmatched_sell = 0.0
    for row in rows:
        if "price" not in row:
            continue
        qty = row["qty"]
        if row["side"] == "buy":
            inventory[row["symbol"]].append([row, qty])
            continue
        lots = inventory[row["symbol"]]
        while qty > 1e-9 and lots:
            buy, available = lots[0]
            matched = min(qty, available)
            holding = (
                timestamp(row["fill_time"]) - timestamp(buy["fill_time"])
            ).total_seconds() / 60
            pair = {
                "symbol": row["symbol"],
                "buy_fill_id": buy["fill_id"],
                "sell_fill_id": row["fill_id"],
                "buy_order_id": buy["order_id"],
                "sell_order_id": row["order_id"],
                "qty": matched,
                "buy_time": buy["fill_time"],
                "sell_time": row["fill_time"],
                "holding_minutes": holding,
                "same_session": buy["session_date"] == row["session_date"]
                and buy["session"] == row["session"],
                "buy_session": buy["session"],
                "sell_session": row["session"],
                "exit_date": row["session_date"],
                "both_market_orders": buy["order_type"] == "market"
                and row["order_type"] == "market",
                "buy_fill_price": buy["price"],
                "sell_fill_price": row["price"],
                "immediate_regular_orders": all(
                    leg.get("arrival_session") == "regular"
                    and leg.get("arrival_date") == leg["session_date"]
                    and 0
                    <= leg.get("broker_submission_to_fill_seconds", float("inf"))
                    <= 30
                    for leg in (buy, row)
                ),
            }
            for reference in ("arrival", "fill"):
                if buy.get(f"{reference}_mid") and row.get(f"{reference}_mid"):
                    basis = matched * buy[f"{reference}_mid"]
                    cost = matched * (
                        buy["price"]
                        - buy[f"{reference}_mid"]
                        + row[f"{reference}_mid"]
                        - row["price"]
                    )
                    pair[f"{reference}_basis_notional"] = basis
                    pair[f"{reference}_cost_dollars"] = cost
                    pair[f"{reference}_round_trip_bps"] = 10000 * cost / basis
            pairs.append(pair)
            qty -= matched
            lots[0][1] -= matched
            if lots[0][1] <= 1e-9:
                lots.popleft()
        unmatched_sell += max(qty, 0)
    return pairs, {
        "unmatched_sell_qty": unmatched_sell,
        "unmatched_buy_qty": sum(qty for lots in inventory.values() for _, qty in lots),
    }


def distribution(values, weights=None):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "p95": None,
            "weighted_mean": None,
        }
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "p95": float(np.quantile(values, 0.95)),
        "weighted_mean": (
            float(np.average(values, weights=weights)) if weights is not None else None
        ),
    }


def summarize(snapshot, rows, pairs, unmatched, assumption):
    groups = defaultdict(list)
    for row in rows:
        if "price" in row:
            groups[(row["symbol"], row["session"], row["order_type"])].append(row)
    cohorts = []
    for (symbol, session, kind), fills in sorted(groups.items()):
        result = {
            "symbol": symbol,
            "session": session,
            "order_type": kind,
            "fills": len(fills),
            "distinct_orders": len({row["order_id"] for row in fills}),
        }
        for metric in (
            "fill_spread_bps",
            "fill_midpoint_cost_bps",
            "fill_beyond_touch_bps",
            "arrival_midpoint_cost_bps",
            "arrival_beyond_touch_bps",
            "signed_market_drift_bps",
        ):
            valid = [row for row in fills if metric in row]
            result[metric] = distribution(
                [row[metric] for row in valid],
                [row["price"] * row["qty"] for row in valid],
            )
        cohorts.append(result)
    comparable = [
        pair
        for pair in pairs
        if pair["both_market_orders"]
        and pair["immediate_regular_orders"]
        and pair["same_session"]
        and pair["buy_session"] == "regular"
        and 30 <= pair["holding_minutes"] <= 90
    ]
    measured = [pair for pair in comparable if "arrival_round_trip_bps" in pair]
    coverage = len(measured) / len(comparable) if comparable else None
    notional_coverage = (
        (
            sum(pair["qty"] * pair["buy_fill_price"] for pair in measured)
            / sum(pair["qty"] * pair["buy_fill_price"] for pair in comparable)
        )
        if comparable
        else None
    )
    cost_summary = distribution(
        [pair["arrival_round_trip_bps"] for pair in measured],
        [pair["arrival_basis_notional"] for pair in measured],
    )
    exits = len({pair["sell_order_id"] for pair in measured})
    dates = len({pair["exit_date"] for pair in measured})
    if not rows:
        status = "no_paper_fills"
    elif not comparable:
        status = "no_comparable_round_trips"
    elif not measured:
        status = "no_measurable_round_trips"
    elif exits < 30 or dates < 5 or coverage < 0.9 or notional_coverage < 0.9:
        status = "limited_paper_evidence"
    else:
        status = "paper_execution_evidence_available"
    relation = "unmeasurable"
    if measured:
        relation = (
            "observed_execution_mean_below_assumption"
            if cost_summary["weighted_mean"] < assumption
            else "observed_execution_mean_at_or_above_assumption"
        )
    return {
        "environment": "paper",
        "feed": "sip",
        "fills": len(rows),
        "fill_status_counts": dict(Counter(row["measurement_status"] for row in rows)),
        "arrival_quote_status_counts": dict(
            Counter(row.get("arrival_quote_status", "not_attempted") for row in rows)
        ),
        "fill_quote_status_counts": dict(
            Counter(row.get("fill_quote_status", "not_attempted") for row in rows)
        ),
        "cohorts": cohorts,
        "fifo_window_matches": len(pairs),
        "unmatched_inventory": unmatched,
        "simulation_comparable": {
            "definition": "market orders, same regular session, holding 30-90 minutes; each submission-to-fill within 30 seconds in the same regular session",
            "matched_portions": len(comparable),
            "measured_portions": len(measured),
            "quote_coverage": coverage,
            "quote_coverage_basis": "both broker-submission reference quotes",
            "fill_notional_quote_coverage": notional_coverage,
            "distinct_exit_orders": exits,
            "distinct_exit_sessions": dates,
            "round_trip_execution_bps": cost_summary,
        },
        "assessment": {
            "status": status,
            "assumed_round_trip_bps": assumption,
            "comparison": relation,
            "fees": "not_measured",
            "configuration_changed": False,
            "live_cost_conclusion": "not_established_by_paper_fills",
        },
        "notes": [
            "Costs are signed: adverse execution is positive, improvement is negative. Midpoint shortfall already contains spread; do not add full spread again.",
            "Submission references are broker submitted_at, not strategy decision time. Pre-submission delay is not measured. Fill-reference shortfall uses the contemporaneous midpoint.",
            "Arrival shortfall for resting limit orders includes waiting-period market movement. Limits and market orders are summarized separately; only markets enter the simulation-comparable cohort.",
            "FIFO matches use observed buy/sell flow within the requested window, not tax lots or proven flat-to-flat position cycles. Unmatched inventory is excluded. Matched portions and partial fills are not independent trades.",
            "Round-trip cash cost is (buy_fill-buy_reference_mid)+(sell_reference_mid-sell_fill), divided by buy reference mid. Weighted means use matched buy-reference notional.",
            "The evidence screen requires at least 30 distinct exit orders, five exit sessions and 90% measurable comparable portions and fill notional. It is not a statistical confidence guarantee.",
            "Paper execution does not model all live latency, market-impact or queue effects. Fees are not measured. A paper estimate below 10 bps does not prove a live all-in allowance is excessive.",
            "All account fills for the chosen symbols are included, including manual orders. No model attribution or Alpaca paper-symbol local simulated CSV fills are inferred.",
        ],
    }


def verified_paper_api():
    """Verify environment/account/endpoint before any online paper audit reads."""
    from broker import get_active_env, get_trading_api, verify_active_account

    if get_active_env() != "paper":
        raise ValueError("Run with BOT_ENV=paper to audit the paper account")
    verify_active_account()
    api = get_trading_api()
    endpoint = urlparse(str(api._base_url))
    if endpoint.scheme != "https" or endpoint.hostname != "paper-api.alpaca.markets":
        raise ValueError("Paper audit requires the verified paper endpoint")
    return api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["ABBV"])
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--start", help="UTC date or timezone-aware ISO timestamp")
    parser.add_argument(
        "--end",
        help="Exclusive UTC date or timezone-aware ISO timestamp; default now minus 30 minutes",
    )
    parser.add_argument("--max-quote-age-seconds", type=float, default=2.0)
    parser.add_argument("--assumed-round-trip-bps", type=float, default=10.0)
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Replay a saved audit snapshot without any API access",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs_paper/execution_cost_audit")
    )
    args = parser.parse_args()
    if (
        not 1 <= args.days <= 1825
        or not np.isfinite(args.max_quote_age_seconds)
        or args.max_quote_age_seconds <= 0
    ):
        parser.error("Days must be 1..1825 and quote age must be finite and positive")
    if not np.isfinite(args.assumed_round_trip_bps) or args.assumed_round_trip_bps < 0:
        parser.error("Cost assumption must be finite and non-negative")
    if args.snapshot:
        snapshot = json.loads(args.snapshot.read_text())
        if snapshot.get("environment") != "paper" or snapshot.get("feed") != "sip":
            raise ValueError("Snapshot must identify paper fills with SIP quotes")
    else:
        api = verified_paper_api()

        def boundary(text):
            return timestamp(text + "T00:00:00Z" if len(text) == 10 else text)

        end = (
            boundary(args.end)
            if args.end
            else pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=30)
        )
        start = (
            boundary(args.start) if args.start else end - pd.Timedelta(days=args.days)
        )
        if start >= end or end > pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16):
            raise ValueError(
                "Use an ordered historical window ending at least 16 minutes ago"
            )
        print(
            f"[COST SOURCE] Verified paper account, symbols={args.symbols}, start={start}, end={end}, SIP quotes only"
        )
        snapshot = collect_snapshot(
            api,
            start,
            end,
            [symbol.upper() for symbol in args.symbols],
            args.max_quote_age_seconds,
        )
    rows = measure_fills(snapshot, args.max_quote_age_seconds)
    pairs, unmatched = matched_portions(rows)
    summary = summarize(snapshot, rows, pairs, unmatched, args.assumed_round_trip_bps)
    summary["window"] = {key: snapshot.get(key) for key in ("start", "end", "symbols")}
    summary["quote_access_error"] = snapshot.get("quote_access_error")
    summary["order_lookup_errors"] = snapshot.get("order_errors", {})
    summary["maximum_quote_age_seconds"] = args.max_quote_age_seconds
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = args.output_dir / f"paper_costs_{stamp}"
    base.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n"
    )
    Path(str(base) + "_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, default=str, allow_nan=False) + "\n"
    )
    pd.DataFrame(rows).to_csv(str(base) + "_fills.csv", index=False)
    pd.DataFrame(pairs).to_csv(str(base) + "_matches.csv", index=False)
    print(
        f"[COST COVERAGE] fills={summary['fills']} statuses={summary['fill_status_counts']} quote_access_error={summary['quote_access_error']}"
    )
    print(
        f"[COST QUOTE STATUS] arrival={summary['arrival_quote_status_counts']} fill={summary['fill_quote_status_counts']} order_lookup_errors={len(summary['order_lookup_errors'])}"
    )
    for cohort in summary["cohorts"]:
        print(f"[COST COHORT] {cohort}")
    print(f"[COST ROUND TRIPS] {summary['simulation_comparable']}")
    print(f"[COST ASSESSMENT] {summary['assessment']}")
    print(f"[COST REPORT] {base.with_suffix('.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
