import contextlib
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
from predictive_model.model_evaluation import cost_aware_metrics
from train_model.analyze_intraday_losses import analyze_evaluation, main


def evaluation_fixture(raw=None, move=None):
    timestamps = pd.to_datetime(
        [
            "2026-03-02T14:30Z",
            "2026-03-02T15:30Z",
            "2026-03-02T16:30Z",
            "2026-03-02T17:30Z",
            "2026-03-02T21:15Z",
            "2026-03-03T13:15Z",
            "2026-03-03T14:30Z",
            "2026-03-03T15:30Z",
            "2026-03-03T16:30Z",
            "2026-03-04T14:30Z",
            "2026-03-04T15:30Z",
            "2026-03-04T16:30Z",
        ]
    )
    raw = np.array(
        raw
        if raw is not None
        else [0.7, 0.8, 0.8, 0.4, 0.7, 0.7, 0.8, 0.8, 0.3, 0.8, 0.2, 0.9]
    )
    move = np.array(
        move
        if move is not None
        else [0.8, 0.8, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.2, 0.8, 0.8]
    )
    fold = np.repeat([1, 2], 6)
    threshold = np.repeat([0.6, 0.75], 6)
    forward = np.array(
        [0.01, -0.02, 0.04, -0.01, -0.03, 0.005, 0.01, -0.01, 0.003, 0.05, -0.03, 0.004]
    )
    actual = (forward > 0.002).astype(int)
    probability = np.where(move >= 0.5, raw, 0.0)
    aggregate = cost_aware_metrics(
        actual,
        (probability >= threshold).astype(float),
        forward,
        threshold=0.5,
        group_ids=fold,
        cost_bps=10,
    )
    predictions = [
        {
            "timestamp": time.isoformat(),
            "fold": int(fold[i]),
            "actual": int(actual[i]),
            "probability": float(probability[i]),
            "calibration_probability": float(raw[i] * move[i]),
            "baseline_probability": 0.4,
            "movement_probability": float(move[i]),
            "movement_threshold": 0.5,
            "forward_return": float(forward[i]),
            "threshold": float(threshold[i]),
        }
        for i, time in enumerate(timestamps)
    ]
    return {
        "version": 10,
        "mode": "intraday_mom",
        "cost_bps": 10.0,
        "holding_period_bars": 4,
        "aggregate": aggregate,
        "predictions": predictions,
        "folds": [
            {"fold": 1, "decision_threshold": 0.6, "threshold_eligible": False},
            {"fold": 2, "decision_threshold": 0.75, "threshold_eligible": True},
        ],
    }


class IntradayLossAnalysisTests(unittest.TestCase):
    def test_exact_reconciliation_and_partition_contributions(self):
        evaluation = evaluation_fixture()
        report, rows, trades = analyze_evaluation(evaluation)
        self.assertAlmostEqual(
            report["actual_policy"]["net_return"], evaluation["aggregate"]["net_return"]
        )
        self.assertEqual(len(trades), evaluation["aggregate"]["trade_count"])
        self.assertEqual(int(rows["entry"].sum()), len(trades))
        self.assertAlmostEqual(
            rows["pnl_contribution"].sum(), evaluation["aggregate"]["net_return"]
        )
        self.assertAlmostEqual(
            report["actual_policy"]["profit_factor"],
            evaluation["aggregate"]["profit_factor"],
        )
        for name in ("by_fold", "by_session", "by_fold_session", "by_entry_threshold"):
            self.assertAlmostEqual(
                sum(group["pnl_contribution"] for group in report[name]),
                evaluation["aggregate"]["net_return"],
            )
            self.assertEqual(
                sum(group["entries"] for group in report[name]), len(trades)
            )
        self.assertEqual(
            sum(row["samples"] for row in report["movement_gate"]), len(rows)
        )

    def test_legacy_direction_is_recovered_for_rejected_gate_rows(self):
        _, rows, _ = analyze_evaluation(evaluation_fixture())
        self.assertAlmostEqual(rows.loc[2, "direction_probability"], 0.8)
        self.assertFalse(rows.loc[2, "gate_passed"])
        self.assertTrue(rows.loc[2, "direction_eligible"])
        self.assertFalse(rows.loc[2, "signal"])

    def test_gate_counterfactual_captures_missed_positive_horizon(self):
        report, _, _ = analyze_evaluation(evaluation_fixture())
        disabled = next(
            row
            for row in report["counterfactuals"]
            if row["policy"] == "movement_gate_disabled"
        )
        self.assertGreater(
            disabled["net_return"], report["actual_policy"]["net_return"]
        )
        blocked = next(row for row in report["movement_gate"] if not row["gate_passed"])
        self.assertEqual(blocked["eligible_standalone_net_positive_horizons"], 2)
        self.assertEqual(blocked["selected_horizons"], 0)

    def test_unknown_zero_movement_probability_is_not_fabricated(self):
        move = [0.8, 0.8, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.2, 0.8, 0.8]
        report, rows, _ = analyze_evaluation(evaluation_fixture(move=move))
        self.assertEqual(report["unknown_direction_rows"], 1)
        self.assertTrue(pd.isna(rows.loc[2, "direction_probability"]))
        self.assertEqual(report["counterfactuals"], [])

    def test_explicit_direction_supports_zero_movement_probability(self):
        evaluation = evaluation_fixture(
            move=[0.8, 0.8, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.2, 0.8, 0.8]
        )
        evaluation["predictions"][2]["direction_probability"] = 0.8
        report, _, _ = analyze_evaluation(evaluation)
        self.assertEqual(report["unknown_direction_rows"], 0)
        self.assertEqual(len(report["counterfactuals"]), 5)

    def test_ineligible_calibration_threshold_is_preserved(self):
        report, _, _ = analyze_evaluation(evaluation_fixture())
        self.assertFalse(report["fold_threshold_selection"][0]["threshold_eligible"])
        self.assertTrue(report["fold_threshold_selection"][1]["threshold_eligible"])
        self.assertEqual(
            [x["threshold"] for x in report["by_entry_threshold"]], [0.6, 0.75]
        )

    def test_spanning_session_and_overnight_trades_are_flagged(self):
        report, _, trades = analyze_evaluation(evaluation_fixture())
        self.assertGreater(report["accounting_checks"]["trades_spanning_dates"], 0)
        self.assertGreater(
            report["accounting_checks"]["trades_spanning_session_types"], 0
        )
        self.assertGreater(
            report["accounting_checks"]["trades_spanning_forecast_gaps"], 0
        )
        worst = [trade["net_return"] for trade in report["worst_trades"]]
        self.assertEqual(worst, sorted(worst))

    def test_all_blocked_is_valid_zero_return_and_no_trades(self):
        report, rows, trades = analyze_evaluation(evaluation_fixture(raw=[0.1] * 12))
        self.assertEqual(report["actual_policy"]["net_return"], 0)
        self.assertIsNone(report["actual_policy"]["profit_factor"])
        self.assertEqual(len(trades), 0)
        self.assertEqual(rows["entry"].sum(), 0)

    def test_bad_aggregate_rejected_instead_of_misleading_breakdown(self):
        evaluation = evaluation_fixture()
        evaluation["aggregate"]["net_return"] += 0.01
        with self.assertRaisesRegex(ValueError, "does not match"):
            analyze_evaluation(evaluation)

    def test_invalid_or_duplicate_records_are_rejected(self):
        for field, value in [
            ("threshold", 0.0),
            ("probability", float("nan")),
            ("forward_return", -1.0),
            ("movement_probability", 1.1),
        ]:
            evaluation = evaluation_fixture()
            evaluation["predictions"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze_evaluation(evaluation)
        evaluation = evaluation_fixture()
        evaluation["predictions"][1]["timestamp"] = evaluation["predictions"][0][
            "timestamp"
        ]
        with self.assertRaisesRegex(ValueError, "sorted unique"):
            analyze_evaluation(evaluation)

    def test_cli_writes_reports_without_network_or_mutating_source(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "comparison.json"
            source.write_text(
                json.dumps(
                    {
                        "candidates": {
                            "xgboost": {"evaluation": evaluation_fixture()},
                            "logistic": {"evaluation": evaluation_fixture()},
                        }
                    }
                )
            )
            original = source.read_bytes()
            output = directory / "analysis"
            with patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Network forbidden"),
            ), patch.object(
                sys,
                "argv",
                ["losses", "--report", str(source), "--output-dir", str(output)],
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(len(list(output.glob("*.csv"))), 4)
            report = json.loads(next(output.glob("*.json")).read_text())
            self.assertEqual(set(report["candidates"]), {"xgboost", "logistic"})
            self.assertFalse(list(directory.rglob("*.pkl")))


if __name__ == "__main__":
    unittest.main()
