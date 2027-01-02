"""Frozen daily audit accounting, concentration, provenance and read-only IO."""

import contextlib
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from train_model import audit_daily_candidate as audit
from train_model.monthly_pooled_core import DAILY_CONTRACT, predictions
from train_model.pooled_model_evaluation import score
from train_model.test_pooled_holdout import digest


class FrozenSignalModel:
    def fit(self, *args, **kwargs):
        raise AssertionError("Audit must never fit a model")

    def predict_proba(self, X):
        p = np.where(X.signal.gt(0), 0.9, 0.1)
        return np.column_stack([1 - p, p])


def rows_fixture(signals=None):
    dates = pd.bdate_range(
        "2026-01-28", periods=9, tz="America/New_York"
    ) + pd.Timedelta(hours=16)
    returns = np.array([0.02, -0.01, 0.03, 0.04, -0.02, -0.05, 0.01, 0.015])
    signals = np.array(signals if signals is not None else [1, 1, 0, 1, 1, 0, 0, 1])
    return pd.DataFrame(
        {
            "timestamp": dates[:-1],
            "label_end": dates[1:],
            "signal": signals,
            "symbol": "ABBV",
            "actual": (returns > 0.001).astype(int),
            "forward_return": returns,
            "probability": np.where(signals, 0.9, 0.1),
            "calibration_probability": np.where(signals, 0.9, 0.1),
            "baseline_probability": 0.5,
            "threshold": 0.55,
            "fold": 1,
            "trade_enabled": True,
        }
    )


def campaign_fixture(root):
    root.mkdir()
    (root / "frozen").mkdir()
    target = "ABBV__daily"
    start, end = pd.Timestamp("2026-01-01T00:00Z"), pd.Timestamp("2026-03-01T00:00Z")
    artifact = {
        "symbol": "ABBV",
        "mode": "daily",
        "feature_contract": DAILY_CONTRACT,
        "features": ["signal"],
        "model": FrozenSignalModel(),
        "threshold_optimization": {"eligible": True},
        "decision_threshold": 0.55,
        "baseline_probability": 0.5,
        "training_data_through": "2025-11-01T00:00Z",
        "threshold_selection_data_through": "2025-12-31T00:00Z",
        "monthly_selection": {
            "confirmation_start": str(start),
            "confirmation_end": str(end),
        },
    }
    panel = rows_fixture()
    candidate_path = root / "frozen" / f"{target}.joblib"
    panel_path = root / f"confirmation_{target}.joblib"
    joblib.dump(artifact, candidate_path)
    joblib.dump(panel, panel_path)
    entry = {
        "status": "confirmation_rejected",
        "selected": "daily__broader__xgboost",
        "candidate_sha256": digest(candidate_path),
        "confirmation_panel_sha256": digest(panel_path),
        "confirmation_start": str(start),
        "confirmation_end": str(end),
    }
    (root / "campaign.json").write_text(
        json.dumps(
            {
                "policy": {"cost_bps": 10.0},
                "candidates": {target: entry},
            }
        )
    )
    metrics = score(predictions(artifact, panel, start, end), 10.0, "daily")
    (root / f"confirmation_{target}.json").write_text(
        json.dumps(
            {
                "accepted": False,
                "reasons": ["fewer than 20 evaluated trades"],
                "metrics": metrics,
            }
        )
    )


class DailyCandidateAuditTests(unittest.TestCase):
    def test_exact_episode_and_benchmark_accounting(self):
        rows = rows_fixture()
        report, ledger = audit.analyze(rows, score(rows, 10.0, "daily"))
        signal = rows.probability.ge(rows.threshold).to_numpy()
        entries = signal & ~np.r_[False, signal[:-1]]
        net = np.where(signal, rows.forward_return, 0) - entries * 0.001
        benchmark = rows.forward_return.to_numpy().copy()
        benchmark[0] -= 0.001
        self.assertAlmostEqual(report["strategy"]["net_return"], np.prod(1 + net) - 1)
        self.assertAlmostEqual(
            report["benchmark"]["net_return"], np.prod(1 + benchmark) - 1
        )
        self.assertAlmostEqual(
            report["return_difference"], np.prod(1 + net) - np.prod(1 + benchmark)
        )
        self.assertEqual(report["episode_count"], 3)
        self.assertEqual(report["signal_closed_episode_count"], 2)
        self.assertEqual(report["boundary_marked_episode_count"], 1)
        self.assertEqual(
            [item["holding_sessions"] for item in report["episodes"]], [2, 2, 1]
        )
        self.assertEqual(report["episodes"][-1]["end_reason"], "holdout_boundary_mark")
        self.assertEqual(
            pd.Timestamp(report["episodes"][-1]["mark_time"]),
            pd.Timestamp(rows.label_end.iloc[-1]),
        )
        self.assertAlmostEqual(ledger.cost_allowance.sum(), 0.003)
        self.assertAlmostEqual(
            sum(item["pnl_contribution"] for item in report["episodes"]),
            report["strategy"]["net_return"],
        )
        self.assertTrue(report["continuous_buy_and_hold_comparable"])

    def test_cross_month_position_does_not_restart_or_pay_extra_cost(self):
        rows = rows_fixture(signals=np.ones(8))
        report, ledger = audit.analyze(rows, score(rows, 10.0, "daily"))
        self.assertEqual(report["episode_count"], 1)
        self.assertEqual(len(report["monthly"]), 2)
        self.assertEqual(report["monthly"][1]["episodes_started"], 0)
        self.assertEqual(report["monthly"][1]["cost_allowance_sum"], 0)
        self.assertAlmostEqual(ledger.cost_allowance.sum(), 0.001)
        for grouping in ("monthly", "chronological_blocks"):
            for prefix in ("strategy", "benchmark"):
                self.assertAlmostEqual(
                    sum(item[f"{prefix}_contribution"] for item in report[grouping]),
                    report[prefix]["net_return"],
                )
                self.assertAlmostEqual(
                    np.prod(
                        [1 + item[prefix]["net_return"] for item in report[grouping]]
                    )
                    - 1,
                    report[prefix]["net_return"],
                )

    def test_concentration_and_remove_best_episode_reconcile(self):
        rows = rows_fixture()
        report, ledger = audit.analyze(rows, score(rows, 10.0, "daily"))
        c = report["concentration"]
        contributions = [item["pnl_contribution"] for item in report["episodes"]]
        self.assertAlmostEqual(
            c["largest_episode_share_of_positive_pnl"],
            max(contributions) / sum(contributions),
        )
        best = max(report["episodes"], key=lambda item: item["pnl_contribution"])
        remaining = ledger.strategy_return.where(
            ledger.episode_id.ne(best["episode_id"]), 0
        )
        self.assertAlmostEqual(
            c["without_best_episode_net_return"], np.prod(1 + remaining) - 1
        )
        self.assertLessEqual(c["largest_day_share_of_positive_pnl"], 1)

    def test_no_positions_or_all_losses_have_defined_concentration(self):
        for signal in (np.zeros(8), np.ones(8)):
            rows = rows_fixture(signals=signal)
            rows["forward_return"] = -0.01
            report, _ = audit.analyze(rows, score(rows, 10.0, "daily"))
            self.assertIsNone(
                report["concentration"]["largest_episode_share_of_positive_pnl"]
            )
            json.dumps(report, allow_nan=False)
            if not signal.any():
                self.assertEqual(report["episode_count"], 0)
                self.assertEqual(report["strategy"]["net_return"], 0)

    def test_gaps_are_flagged_and_malformed_intervals_refused(self):
        rows = rows_fixture().drop(index=2).reset_index(drop=True)
        report, _ = audit.analyze(rows, score(rows, 10.0, "daily"))
        self.assertFalse(report["continuous_buy_and_hold_comparable"])
        self.assertEqual(len(report["interval_gaps"]), 1)
        for edit in ("overlap", "duplicate", "return", "threshold", "fold"):
            bad = rows_fixture()
            if edit == "overlap":
                bad.loc[0, "label_end"] = bad.timestamp.iloc[2]
            elif edit == "duplicate":
                bad.loc[1, "timestamp"] = bad.timestamp.iloc[0]
            elif edit == "return":
                bad.loc[0, "forward_return"] = -1
            elif edit == "threshold":
                bad.loc[0, "threshold"] = 1.01
            else:
                bad.loc[0, "fold"] = 2
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                audit.daily_ledger(bad)

    def test_cli_is_offline_read_only_and_writes_reviewable_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "campaign"
            campaign_fixture(root)
            before = {path: digest(path) for path in root.rglob("*") if path.is_file()}
            output = Path(directory) / "audit"
            with patch.object(
                socket.socket, "connect", side_effect=AssertionError("No network")
            ), contextlib.redirect_stdout(io.StringIO()) as capture:
                self.assertEqual(
                    audit.main(
                        ["--campaign-dir", str(root), "--output-dir", str(output)]
                    ),
                    0,
                )
            self.assertIn("[DAILY AUDIT REPORT]", capture.getvalue())
            self.assertEqual(
                before,
                {path: digest(path) for path in root.rglob("*") if path.is_file()},
            )
            reports = list(output.glob("*/audit.json"))
            self.assertEqual(len(reports), 1)
            result = json.loads(reports[0].read_text())
            self.assertFalse(result["production_promotion"])
            self.assertFalse(result["policy_changed"])
            self.assertTrue(result["saved_metrics_reconciled"])
            self.assertEqual(len(list(reports[0].parent.iterdir())), 4)
            self.assertIn(
                "strategy_net_return", pd.read_csv(reports[0].parent / "subperiods.csv")
            )

    def test_hash_and_metric_mismatch_refuse_output(self):
        for target in ("candidate", "panel", "metrics"):
            with self.subTest(
                target=target
            ), tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "campaign"
                campaign_fixture(root)
                if target == "candidate":
                    with (root / "frozen/ABBV__daily.joblib").open("ab") as stream:
                        stream.write(b"tamper")
                elif target == "panel":
                    with (root / "confirmation_ABBV__daily.joblib").open(
                        "ab"
                    ) as stream:
                        stream.write(b"tamper")
                else:
                    path = root / "confirmation_ABBV__daily.json"
                    data = json.loads(path.read_text())
                    data["metrics"]["net_return"] += 0.01
                    path.write_text(json.dumps(data))
                output = Path(directory) / "audit"
                with self.assertRaises(ValueError):
                    audit.run(root, output)
                self.assertFalse(output.exists())

    def test_out_of_window_learning_and_campaign_output_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "campaign"
            campaign_fixture(root)
            with self.assertRaisesRegex(ValueError, "outside"):
                audit.run(root, root / "audit")
            candidate_path = root / "frozen/ABBV__daily.joblib"
            artifact = joblib.load(candidate_path)
            artifact["threshold_selection_data_through"] = "2026-01-15T00:00Z"
            joblib.dump(artifact, candidate_path)
            path = root / "campaign.json"
            data = json.loads(path.read_text())
            data["candidates"]["ABBV__daily"]["candidate_sha256"] = digest(
                candidate_path
            )
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                audit.load_campaign(root, "ABBV")


if __name__ == "__main__":
    unittest.main()
