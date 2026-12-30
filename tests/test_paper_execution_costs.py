import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from checks.paper_execution_costs import (
    collect_snapshot,
    fetch_fills,
    main,
    matched_portions,
    measure_fills,
    quote_key,
    summarize,
    valid_quote,
)


def fixture():
    buy = pd.Timestamp("2026-12-03T15:00:00Z")
    sell = buy + pd.Timedelta(hours=1)
    fills = [
        {
            "id": "fill1",
            "order_id": "buy1",
            "symbol": "ABBV",
            "side": "buy",
            "qty": "20",
            "price": "100.02",
            "transaction_time": buy.isoformat(),
        },
        {
            "id": "fill2",
            "order_id": "sell1",
            "symbol": "ABBV",
            "side": "sell",
            "qty": "20",
            "price": "101.98",
            "transaction_time": sell.isoformat(),
        },
    ]
    orders = {
        "buy1": {
            "id": "buy1",
            "symbol": "ABBV",
            "side": "buy",
            "type": "market",
            "submitted_at": (buy - pd.Timedelta(seconds=1)).isoformat(),
        },
        "sell1": {
            "id": "sell1",
            "symbol": "ABBV",
            "side": "sell",
            "type": "market",
            "submitted_at": (sell - pd.Timedelta(seconds=1)).isoformat(),
        },
    }
    quotes = {}
    for order, time, mid in [("buy1", buy, 100.0), ("sell1", sell, 102.0)]:
        for point in (time, pd.Timestamp(orders[order]["submitted_at"])):
            quotes[quote_key("ABBV", point)] = {
                "raw": {
                    "t": (point - pd.Timedelta(milliseconds=1)).isoformat(),
                    "bp": mid - 0.01,
                    "ap": mid + 0.01,
                    "bs": 100,
                    "as": 100,
                }
            }
    return {
        "environment": "paper",
        "feed": "sip",
        "account_verified": True,
        "fills": fills,
        "orders": orders,
        "quotes": quotes,
        "start": "2026-12-03T00:00Z",
        "end": "2026-12-04T00:00Z",
        "symbols": ["ABBV"],
    }


def analyze(snapshot):
    rows = measure_fills(snapshot, 2.0)
    pairs, inventory = matched_portions(rows)
    return rows, pairs, summarize(snapshot, rows, pairs, inventory, 10.0)


class PaperExecutionCostsTests(unittest.TestCase):
    def test_signed_spread_and_slippage_do_not_double_count(self):
        rows, pairs, summary = analyze(fixture())
        buy, sell = rows
        self.assertAlmostEqual(buy["arrival_midpoint_cost_bps"], 2.0)
        self.assertAlmostEqual(buy["arrival_half_spread_bps"], 1.0)
        self.assertAlmostEqual(buy["arrival_beyond_touch_bps"], 1.0)
        self.assertAlmostEqual(
            buy["arrival_midpoint_cost_bps"],
            buy["arrival_half_spread_bps"] + buy["arrival_beyond_touch_bps"],
        )
        self.assertGreater(sell["arrival_midpoint_cost_bps"], 0)
        self.assertAlmostEqual(pairs[0]["arrival_round_trip_bps"], 4.0)
        self.assertAlmostEqual(pairs[0]["arrival_cost_dollars"], 0.8)
        self.assertEqual(summary["simulation_comparable"]["measured_portions"], 1)
        self.assertEqual(summary["assessment"]["status"], "limited_paper_evidence")
        self.assertEqual(
            summary["assessment"]["comparison"],
            "observed_execution_mean_below_assumption",
        )
        self.assertFalse(summary["assessment"]["configuration_changed"])

    def test_price_improvement_remains_negative(self):
        snapshot = fixture()
        snapshot["fills"][0]["price"] = "99.98"
        rows, _, _ = analyze(snapshot)
        self.assertAlmostEqual(rows[0]["arrival_midpoint_cost_bps"], -2.0)
        self.assertAlmostEqual(rows[0]["arrival_beyond_touch_bps"], -3.0)

    def test_future_stale_crossed_and_zero_sized_quotes_are_rejected(self):
        t = pd.Timestamp("2026-12-03T15:00Z")
        base = {"t": t.isoformat(), "bp": 100.0, "ap": 100.02, "bs": 1, "as": 1}
        for update, status in [
            (
                {"t": (t + pd.Timedelta(nanoseconds=1)).isoformat()},
                "future_quote_rejected",
            ),
            ({"t": (t - pd.Timedelta(seconds=3)).isoformat()}, "stale_quote_rejected"),
            ({"bp": 101.0}, "invalid_bid_ask"),
            ({"as": 0}, "zero_quote_size"),
            ({"t": "2026-12-03T15:00"}, "invalid_quote"),
        ]:
            with self.subTest(update=update):
                quote, reason = valid_quote(dict(base, **update), t, 2.0)
                self.assertIsNone(quote)
                self.assertEqual(reason, status)
        self.assertIsNotNone(valid_quote(dict(base, ap=100.0), t, 2.0)[0])

    def test_missing_quotes_are_not_reported_as_zero_cost(self):
        snapshot = fixture()
        snapshot["quotes"] = {}
        _, _, summary = analyze(snapshot)
        self.assertEqual(summary["assessment"]["status"], "no_measurable_round_trips")
        self.assertIsNone(
            summary["simulation_comparable"]["round_trip_execution_bps"]["mean"]
        )
        self.assertEqual(summary["simulation_comparable"]["quote_coverage"], 0)

    def test_resting_limits_and_queued_market_orders_are_excluded_from_comparable_cohort(
        self,
    ):
        for field in ("limit", "queued"):
            snapshot = fixture()
            if field == "limit":
                snapshot["orders"]["buy1"]["type"] = "limit"
            else:
                snapshot["orders"]["buy1"]["submitted_at"] = "2026-12-03T14:00:00Z"
            _, _, summary = analyze(snapshot)
            self.assertEqual(summary["simulation_comparable"]["matched_portions"], 0)
            self.assertEqual(
                summary["assessment"]["status"], "no_comparable_round_trips"
            )

    def test_partial_fills_are_matched_without_inventing_inventory(self):
        snapshot = fixture()
        snapshot["fills"][0]["qty"] = "10"
        second = dict(snapshot["fills"][0], id="fill1b", qty="5")
        snapshot["fills"].insert(1, second)
        rows, pairs, summary = analyze(snapshot)
        self.assertEqual(sum(pair["qty"] for pair in pairs), 15)
        self.assertEqual(summary["unmatched_inventory"]["unmatched_sell_qty"], 5)
        self.assertEqual(summary["simulation_comparable"]["distinct_exit_orders"], 1)
        self.assertEqual(summary["simulation_comparable"]["measured_portions"], 2)

    def test_non_fill_records_are_not_inferred_from_order_averages(self):
        snapshot = fixture()
        snapshot["orders"]["buy1"]["filled_avg_price"] = 500.0
        rows, _, _ = analyze(snapshot)
        self.assertEqual(rows[0]["price"], 100.02)

    def test_missing_submission_timestamp_does_not_substitute_created_at(self):
        snapshot = fixture()
        snapshot["orders"]["buy1"]["created_at"] = snapshot["orders"]["buy1"].pop(
            "submitted_at"
        )
        rows, _, summary = analyze(snapshot)
        self.assertEqual(
            rows[0]["arrival_quote_status"], "missing_or_invalid_submission_timestamp"
        )
        self.assertIn("fill_midpoint_cost_bps", rows[0])
        self.assertEqual(summary["simulation_comparable"]["measured_portions"], 0)

    def test_activity_pagination_deduplicates_and_preserves_partial_fill_ids(self):
        records = fixture()["fills"]

        class API:
            def __init__(self):
                self.calls = []

            def get_activities(self, **kwargs):
                self.calls.append(kwargs)
                return records if len(self.calls) == 1 else [records[1]]

        api = API()
        fills = fetch_fills(
            api,
            pd.Timestamp("2026-12-03T00:00Z"),
            pd.Timestamp("2026-12-04T00:00Z"),
            {"ABBV"},
            page_size=2,
        )
        self.assertEqual(len(fills), 2)
        self.assertEqual(api.calls[1]["page_token"], "fill2")
        self.assertEqual(api.calls[0]["activity_types"], "FILL")

    def test_nonadvancing_pagination_fails_visibly(self):
        records = fixture()["fills"]
        api = SimpleNamespace(get_activities=lambda **kwargs: records)
        with self.assertRaisesRegex(ValueError, "advance"):
            fetch_fills(
                api,
                pd.Timestamp("2026-12-03T00:00Z"),
                pd.Timestamp("2026-12-04T00:00Z"),
                {"ABBV"},
                page_size=2,
            )

    def test_collection_only_calls_read_endpoints_and_uses_historical_sip_quotes(self):
        source = fixture()

        class API:
            def __init__(self):
                self.quote_calls = []

            def get_activities(self, **kwargs):
                return source["fills"]

            def get_order(self, order_id):
                return source["orders"][order_id]

            def get_quotes_iter(self, symbol, **kwargs):
                self.quote_calls.append(kwargs)
                yield source["quotes"][quote_key(symbol, kwargs["end"])]["raw"]

        api = API()
        result = collect_snapshot(
            api,
            pd.Timestamp("2026-12-03T00:00Z"),
            pd.Timestamp("2026-12-04T00:00Z"),
            ["ABBV"],
            2.0,
        )
        self.assertEqual(len(result["fills"]), 2)
        for call in api.quote_calls:
            self.assertEqual(call["feed"], "sip")
            self.assertEqual(call["sort"], "desc")
            self.assertEqual(call["limit"], 1)
            self.assertLess(pd.Timestamp(call["start"]), pd.Timestamp(call["end"]))
        self.assertEqual(
            analyze(result)[2]["simulation_comparable"]["measured_portions"], 1
        )

    def test_entitlement_failure_is_reported_without_switching_feed(self):
        source = fixture()

        class API:
            calls = 0

            def get_activities(self, **kwargs):
                return source["fills"]

            def get_order(self, order_id):
                return source["orders"][order_id]

            def get_quotes_iter(self, *args, **kwargs):
                self.calls += 1
                raise RuntimeError("forbidden subscription required")

        api = API()
        result = collect_snapshot(
            api,
            pd.Timestamp("2026-12-03T00:00Z"),
            pd.Timestamp("2026-12-04T00:00Z"),
            ["ABBV"],
            2.0,
        )
        self.assertEqual(api.calls, 1)
        self.assertIn("forbidden", result["quote_access_error"])
        self.assertEqual(
            analyze(result)[2]["assessment"]["status"], "no_measurable_round_trips"
        )

    def test_offline_cli_writes_evidence_without_network_or_mutating_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "source.json"
            output = directory / "output"
            source.write_text(json.dumps(fixture()))
            original = source.read_bytes()
            with patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Network forbidden"),
            ), patch.object(
                sys,
                "argv",
                ["costs", "--snapshot", str(source), "--output-dir", str(output)],
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(source.read_bytes(), original)
            report = json.loads(
                next(
                    path
                    for path in output.glob("*.json")
                    if not path.stem.endswith("_snapshot")
                ).read_text()
            )
            self.assertAlmostEqual(
                report["simulation_comparable"]["round_trip_execution_bps"][
                    "weighted_mean"
                ],
                4.0,
            )
            self.assertEqual(len(list(output.glob("*.csv"))), 2)

    def test_online_mode_rejects_live_environment(self):
        with patch("broker.get_active_env", return_value="live"), patch(
            "broker.verify_active_account"
        ) as verify, patch.object(sys, "argv", ["costs"]):
            with self.assertRaisesRegex(ValueError, "BOT_ENV=paper"):
                main()
            verify.assert_not_called()

    def test_paper_environment_still_requires_exact_paper_endpoint(self):
        for endpoint in (
            "https://api.alpaca.markets",
            "https://paper-api.alpaca.markets.example.com",
        ):
            with self.subTest(endpoint=endpoint), patch(
                "broker.get_active_env", return_value="paper"
            ), patch("broker.verify_active_account"), patch(
                "broker.get_trading_api",
                return_value=SimpleNamespace(_base_url=endpoint),
            ), patch.object(
                sys, "argv", ["costs"]
            ):
                with self.assertRaisesRegex(ValueError, "paper endpoint"):
                    main()
