import contextlib
import copy
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from checks.paper_cost_sensitivity import (
    COST_GRID,
    DEFAULT_COST_BPS,
    enrich_conditions,
    frozen_sensitivity,
    main,
    quote_evidence,
    same_quote,
)
from checks.paper_execution_costs import measure_fills, quote_key
from predictive_model.model_evaluation import _metrics_from_signals
from tests.test_paper_execution_costs import fixture
from tests.test_intraday_loss_analysis import evaluation_fixture


def comparison_fixture():
    evaluation = evaluation_fixture()
    evaluation.update(version=11, trade_accounting="independent_horizons")
    for row in evaluation["predictions"]:
        row.update(trade_enabled=row["fold"] != 1, threshold_eligible=row["fold"] != 1)
        if row["fold"] == 1:
            row["threshold"] = 1.01
    frame = pd.DataFrame(evaluation["predictions"])
    signals = frame["probability"].ge(frame["threshold"]).to_numpy()
    evaluation["aggregate"] = _metrics_from_signals(
        frame, signals, 10.0, 1638, trade_accounting="independent_horizons"
    )
    return {
        "candidates": {
            "candidate": {
                "evaluation": evaluation,
                "research_session_checks": {"accepted": False},
            }
        }
    }


class PaperCostSensitivityTests(unittest.TestCase):
    def test_age_bands_and_unknown_legacy_conditions_are_reported(self):
        snapshot = fixture()
        for key, entry in snapshot["quotes"].items():
            symbol, point = key.split("|", 1)
            entry["raw"]["t"] = (
                pd.Timestamp(point) - pd.Timedelta(seconds=4)
            ).isoformat()
        report, evidence = quote_evidence(snapshot)
        self.assertTrue(
            all(row["status"] == "stale_quote_rejected" for row in evidence)
        )
        self.assertTrue(all(row["age_band"] == "2-5s" for row in evidence))
        self.assertTrue(all(not row["conditions_captured"] for row in evidence))
        self.assertTrue(all(row["other_price_size_checks_pass"] for row in evidence))
        self.assertEqual(report["freshness_limit_seconds_unchanged"], 2.0)
        self.assertEqual(sum(row["fill_references"] for row in report["groups"]), 4)

    def test_exact_quote_enrichment_preserves_cost_inputs_and_acceptance(self):
        snapshot = fixture()
        original = copy.deepcopy(snapshot)

        class API:
            def get_quotes_iter(self, symbol, **kwargs):
                raw = snapshot["quotes"][quote_key(symbol, kwargs["end"])]["raw"]
                yield dict(raw, c=["R"], z="A", bx="N", ax="N")

            def data_get(self, path, data, api_version):
                assert (
                    path == "/stocks/meta/conditions/quote"
                    and data == {"tape": "A"}
                    and api_version == "v2"
                )
                return {"R": "Regular two sided open"}

        enriched = enrich_conditions(snapshot, API(), now="2026-12-30T00:00Z")
        self.assertEqual(snapshot, original)
        self.assertEqual(measure_fills(snapshot, 2.0), measure_fills(enriched, 2.0))
        self.assertEqual(
            enriched["condition_enrichment_summary"]["counts"]["matched"], 4
        )
        report, evidence = quote_evidence(enriched)
        self.assertTrue(
            all(
                row["condition_names"] == ["Regular two sided open"] for row in evidence
            )
        )
        self.assertTrue(all(row["conditions_captured"] for row in evidence))

    def test_mismatched_refetched_quote_never_changes_original_prices(self):
        snapshot = fixture()
        original = copy.deepcopy(snapshot)

        class API:
            def get_quotes_iter(self, *args, **kwargs):
                yield {
                    "t": kwargs["end"],
                    "bp": 1,
                    "ap": 2,
                    "bs": 1,
                    "as": 1,
                    "c": ["R"],
                    "z": "A",
                }

        enriched = enrich_conditions(snapshot, API(), now="2026-12-30T00:00Z")
        self.assertTrue(
            all(
                row["raw"] == original["quotes"][key]["raw"]
                for key, row in enriched["quotes"].items()
            )
        )
        self.assertTrue(
            all(
                row["condition_enrichment"] == "quote_identity_mismatch"
                for row in enriched["quotes"].values()
            )
        )

    def test_quote_identity_requires_sizes_and_nanosecond_timestamp(self):
        raw = next(iter(fixture()["quotes"].values()))["raw"]
        self.assertTrue(same_quote(raw, dict(raw, c=["R"])))
        self.assertFalse(same_quote(raw, dict(raw, bs=101)))
        changed = dict(
            raw, t=(pd.Timestamp(raw["t"]) + pd.Timedelta(nanoseconds=1)).isoformat()
        )
        self.assertFalse(same_quote(raw, changed))

    def test_enrichment_access_error_is_visible_and_requests_stop(self):
        snapshot = fixture()

        class API:
            calls = 0

            def get_quotes_iter(self, *args, **kwargs):
                self.calls += 1
                raise RuntimeError("forbidden subscription")

        api = API()
        enriched = enrich_conditions(snapshot, api, now="2026-12-30T00:00Z")
        self.assertEqual(api.calls, 1)
        self.assertIn(
            "forbidden", enriched["condition_enrichment_summary"]["access_error"]
        )
        self.assertFalse(
            any(row["conditions_captured"] for row in quote_evidence(enriched)[1])
        )

    def test_tape_specific_mapping_does_not_guess_conditions(self):
        snapshot = fixture()
        for entry in snapshot["quotes"].values():
            entry["raw"].update(c=["R", "N"], z="C")
        snapshot["quote_condition_maps"] = {
            "A": {"R": "Tape A label"},
            "C": {"R": "Regular", "N": "Non-firm"},
        }
        evidence = quote_evidence(snapshot)[1]
        self.assertTrue(
            all(row["condition_names"] == ["Regular", "Non-firm"] for row in evidence)
        )
        self.assertTrue(
            all(row["status"] == "ok" for row in evidence)
        )  # No new condition gate is silently imposed.

    def test_future_and_malformed_quote_evidence_stays_rejected(self):
        snapshot = fixture()
        for key, entry in snapshot["quotes"].items():
            entry["raw"]["t"] = (
                pd.Timestamp(key.split("|", 1)[1]) + pd.Timedelta(seconds=1)
            ).isoformat()
        evidence = quote_evidence(snapshot)[1]
        self.assertTrue(all(row["age_band"] == "future" for row in evidence))
        self.assertTrue(
            all(row["status"] == "future_quote_rejected" for row in evidence)
        )

    def test_frozen_policy_cost_grid_reconciles_ten_and_preserves_trade_count(self):
        source = comparison_fixture()
        original = copy.deepcopy(source)
        report, rows = frozen_sensitivity(source)
        cases = report["candidates"]["candidate"]["by_cost"]
        self.assertEqual([row["cost_bps"] for row in cases], list(COST_GRID))
        base = source["candidates"]["candidate"]["evaluation"]["aggregate"]
        ten = next(row for row in cases if row["cost_bps"] == 10)["scopes"]["all"]
        self.assertAlmostEqual(ten["net_return"], base["net_return"])
        self.assertEqual(
            {row["scopes"]["all"]["trade_count"] for row in cases},
            {base["trade_count"]},
        )
        self.assertEqual(
            {row["scopes"]["all"]["brier_score"] for row in cases},
            {base["brier_score"]},
        )
        self.assertEqual(report["default_cost_bps"], 10.0)
        self.assertEqual(source, original)
        self.assertTrue(all("passed" not in row for row in rows))

    def test_more_cost_cannot_improve_frozen_policy_return(self):
        report, _ = frozen_sensitivity(comparison_fixture())
        returns = [
            case["scopes"]["all"]["net_return"]
            for case in report["candidates"]["candidate"]["by_cost"]
        ]
        self.assertEqual(returns, sorted(returns, reverse=True))
        self.assertGreater(returns[0], returns[-1])

    def test_altered_default_or_corrupt_control_report_is_rejected(self):
        source = comparison_fixture()
        source["candidates"]["candidate"]["evaluation"]["cost_bps"] = 5
        with self.assertRaisesRegex(ValueError, "10-bps default"):
            frozen_sensitivity(source)
        source = comparison_fixture()
        source["candidates"]["candidate"]["evaluation"]["aggregate"][
            "net_return"
        ] += 0.01
        with self.assertRaisesRegex(ValueError, "does not reconcile"):
            frozen_sensitivity(source)

    def test_zero_trade_policy_does_not_gain_fake_cost_savings(self):
        source = comparison_fixture()
        evaluation = source["candidates"]["candidate"]["evaluation"]
        for row in evaluation["predictions"]:
            row.update(trade_enabled=False, threshold_eligible=False, threshold=1.01)
        frame = pd.DataFrame(evaluation["predictions"])
        evaluation["aggregate"] = _metrics_from_signals(
            frame,
            np.zeros(len(frame), dtype=bool),
            10.0,
            1638,
            trade_accounting="independent_horizons",
        )
        report, _ = frozen_sensitivity(source)
        self.assertTrue(
            all(
                case["scopes"]["all"]["net_return"] == 0
                for case in report["candidates"]["candidate"]["by_cost"]
            )
        )

    def test_offline_cli_writes_diagnostics_without_modifying_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            audit = directory / "audit.json"
            model = directory / "model.json"
            output = directory / "output"
            audit.write_text(json.dumps(fixture()))
            model.write_text(json.dumps(comparison_fixture()))
            original = audit.read_bytes()
            with patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Network forbidden"),
            ), patch.object(
                sys,
                "argv",
                [
                    "sensitivity",
                    "--audit-snapshot",
                    str(audit),
                    "--comparison-report",
                    str(model),
                    "--output-dir",
                    str(output),
                ],
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(audit.read_bytes(), original)
            report = json.loads(next(output.glob("*.json")).read_text())
            self.assertFalse(report["configuration_changed"])
            self.assertEqual(len(list(output.glob("*.csv"))), 2)
