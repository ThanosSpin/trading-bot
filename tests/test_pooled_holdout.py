"""Frozen shortlist, single-period rules, cross-symbol purging and safe resume."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from tests import test_pooled_models
from train_model.pooled_model_evaluation import (
    MODEL_PARAMS,
    calendar_plan,
    make_windows,
    regime_thresholds,
)
from train_model.pooled_research_data import BROAD_SYMBOLS, EVALUATION_SYMBOLS
from train_model import test_pooled_holdout as holdout


def files(directory):
    root = Path(directory)
    bundle = dict(
        dataset_contract_version=4,
        panels={
            "daily": test_pooled_models.fixture("daily"),
            "intraday": test_pooled_models.fixture(),
        },
        features={"daily": ["signal", "noise"], "intraday": ["signal", "noise"]},
        training_symbols=list(BROAD_SYMBOLS),
        evaluation_symbols=list(EVALUATION_SYMBOLS),
        cost_bps=10.0,
        request={"start": "2023-01-03T00:00Z", "end": "2024-06-01T00:00Z"},
        coverage={"fixture": "frozen"},
    )
    plans = {}
    for mode in ("daily", "intraday_mr", "intraday_mom"):
        plans[mode] = calendar_plan(
            bundle["panels"]["daily" if mode == "daily" else "intraday"], n_splits=3
        )
    candidates = {}
    for key, symbol, scope in holdout.SHORTLIST:
        mode, cohort, family = key.split("__")
        panel = bundle["panels"]["daily" if mode == "daily" else "intraday"]
        plan = plans[mode]
        row = panel.loc[
            panel.symbol.eq(symbol) & panel.timestamp.eq(plan["folds"][0]["test_start"])
        ].iloc[0]
        source = dict(
            mode=mode,
            family=family,
            training_symbols=list(
                BROAD_SYMBOLS if cohort == "broader" else EVALUATION_SYMBOLS
            ),
            model_params=MODEL_PARAMS,
            regime_thresholds={} if mode == "daily" else regime_thresholds(panel, plan),
            per_symbol={
                symbol: dict(
                    assessment={
                        "accepted": True,
                        "scopes": {scope: {"accepted": True}},
                    },
                    evaluation=dict(
                        predictions=[
                            dict(
                                timestamp=str(row.timestamp),
                                actual=int(row.actual),
                                forward_return=float(row.forward_return),
                            )
                        ]
                    ),
                )
            },
        )
        path = root / f"{key}.json"
        path.write_text(json.dumps(source, default=str))
        candidates[key] = str(path)
    benchmark = dict(
        dataset_contract_version=4,
        cost_bps=10.0,
        cohorts={"five": list(EVALUATION_SYMBOLS), "broader": list(BROAD_SYMBOLS)},
        plans=plans,
        candidates=candidates,
        history_request=bundle["request"],
        coverage=bundle["coverage"],
        final_holdout="reserved_unscored",
        calibration_population="fixed_five",
        threshold_selection="per_symbol_fixed_five",
    )
    panel_path, report_path = root / "panel.joblib", root / "benchmark.json"
    joblib.dump(bundle, panel_path)
    report_path.write_text(json.dumps(benchmark, default=str))
    return bundle, json.loads(report_path.read_text()), panel_path, report_path


class PooledHoldoutTests(unittest.TestCase):
    def test_exact_frozen_shortlist_and_numerical_four_candidate_run(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, benchmark, panel_path, report_path = files(directory)
            before = holdout.digest(panel_path)
            with contextlib.redirect_stdout(io.StringIO()):
                status = holdout.run(panel_path, report_path)
            self.assertEqual(status, 0)
            output = Path(directory) / "reserved_holdout"
            report = json.loads((output / "holdout.json").read_text())
            self.assertEqual(len(report["results"]), 4)
            self.assertEqual(before, holdout.digest(panel_path))
            self.assertFalse(report["production_promotion"])
            self.assertEqual(report["periods"], 1)
            self.assertEqual(report["frozen"]["cost_bps"], 10.0)
            for key, symbol, scope in holdout.SHORTLIST:
                path = output / f"{key}__{symbol}__{scope}.json"
                result = json.loads(path.read_text())
                predictions = pd.DataFrame(result["predictions"])
                self.assertEqual(set(predictions.symbol), {symbol})
                self.assertEqual(set(predictions.session), {scope})
                edge = pd.Timestamp(result["window"]["test_start"])
                self.assertTrue(
                    pd.to_datetime(predictions.timestamp, utc=True).ge(edge).all()
                )
                self.assertLess(
                    pd.Timestamp(result["fit_label_end_max"]),
                    pd.Timestamp(result["window"]["calibration_start"]),
                )
                self.assertLess(
                    pd.Timestamp(result["calibration_label_end_max"]),
                    pd.Timestamp(result["window"]["threshold_start"]),
                )
                self.assertLess(pd.Timestamp(result["threshold_label_end_max"]), edge)
                self.assertTrue(np.isfinite(predictions.probability).all())
                self.assertEqual(
                    result["calibration_symbols"], sorted(EVALUATION_SYMBOLS)
                )
                self.assertTrue(result["threshold_fixed_during_holdout"])
                self.assertEqual(result["model_params"], MODEL_PARAMS)
                self.assertEqual(result["kind"], "single_reserved_holdout")
                self.assertEqual(result["deployment"], "research_only")
                self.assertIn(
                    "always_long_on_evaluation_rows", result["reference_baselines"]
                )
            with patch.object(
                holdout,
                "evaluate_holdout",
                side_effect=AssertionError("Refitted successful candidate"),
            ):
                with self.assertRaisesRegex(ValueError, "already recorded"):
                    holdout.run(panel_path, report_path)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        holdout.run(panel_path, report_path, resume=True), 0
                    )
            changed = copy.deepcopy(bundle)
            changed["panels"]["daily"]["noise"] += 0.1
            joblib.dump(changed, panel_path)
            with self.assertRaisesRegex(ValueError, "changed"):
                holdout.run(panel_path, report_path, resume=True)

    def test_holdout_label_changes_cannot_affect_fit_calibration_or_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, benchmark, _, report_path = files(directory)
            item = holdout.preflight(bundle, benchmark, report_path)[0]
            original = holdout.evaluate_holdout(item)
            altered = dict(item)
            altered["panel"] = item["panel"].copy()
            future = altered["panel"].timestamp.ge(item["plan"]["holdout_start"])
            altered["panel"].loc[future, "actual"] = (
                1 - altered["panel"].loc[future, "actual"]
            )
            altered["panel"].loc[future, "forward_return"] *= -1
            changed = holdout.evaluate_holdout(altered)
            self.assertEqual(
                original["threshold_selection"], changed["threshold_selection"]
            )
            np.testing.assert_array_equal(
                [r["probability"] for r in original["predictions"]],
                [r["probability"] for r in changed["predictions"]],
            )
            self.assertEqual(
                original["fitted_estimator_settings"],
                changed["fitted_estimator_settings"],
            )

    def test_every_symbol_is_purged_at_each_final_boundary(self):
        panel = test_pooled_models.fixture()
        plan = calendar_plan(panel, n_splits=3)
        window = holdout.holdout_window(panel, plan)
        fit, cal, threshold, test = make_windows(panel, window, BROAD_SYMBOLS)
        self.assertEqual(set(fit.symbol), set(BROAD_SYMBOLS))
        for rows, edge in (
            (fit, window["calibration_start"]),
            (cal, window["threshold_start"]),
            (threshold, window["test_start"]),
        ):
            self.assertTrue(rows.label_end.lt(edge).all())
            self.assertTrue(rows.timestamp.lt(plan["holdout_start"]).all())
        self.assertTrue(test.timestamp.ge(plan["holdout_start"]).all())

    def test_no_fake_three_folds_and_no_lower_trade_limits(self):
        rows = pd.DataFrame(
            dict(timestamp=pd.date_range("2026-08-25T14:30Z", periods=120, freq="D"))
        )
        metrics = dict(
            trade_count=20,
            net_return=0.1,
            profit_factor=2,
            max_drawdown=-0.1,
            brier_score=0.2,
            baseline_brier_score=0.25,
        )
        decision = holdout.assess_holdout(metrics, rows, "daily", "daily")
        self.assertTrue(decision["accepted"])
        self.assertFalse(decision["production_promotion"])
        metrics["trade_count"] = 19
        decision = holdout.assess_holdout(metrics, rows, "daily", "daily")
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["status"], "insufficient_evidence")
        metrics["trade_count"] = 10
        self.assertTrue(
            holdout.assess_holdout(metrics, rows, "intraday_mom", "regular")["accepted"]
        )
        metrics["trade_count"] = 9
        self.assertEqual(
            holdout.assess_holdout(metrics, rows, "intraday_mom", "regular")["status"],
            "insufficient_evidence",
        )
        metrics["trade_count"] = 10
        metrics["net_return"] = -0.01
        failed = holdout.assess_holdout(metrics, rows, "intraday_mom", "regular")
        self.assertEqual(failed["status"], "failed")

    def test_mismatched_history_calendar_cost_and_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, benchmark, _, report_path = files(directory)
            for name in ("history", "cost", "calendar"):
                altered = copy.deepcopy(benchmark)
                if name == "history":
                    altered["history_request"]["end"] = "2027-01-01"
                elif name == "cost":
                    altered["cost_bps"] = 5
                else:
                    altered["plans"]["daily"]["holdout_start"] = "2026-01-01T00:00Z"
                with self.subTest(name=name), self.assertRaises(ValueError):
                    holdout.preflight(bundle, altered, report_path)
            key = holdout.SHORTLIST[0][0]
            path = Path(benchmark["candidates"][key])
            data = json.loads(path.read_text())
            data["model_params"]["n_estimators"] = 100
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "settings differ"):
                holdout.preflight(bundle, benchmark, report_path)

    def test_resume_retries_only_incomplete_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, panel_path, report_path = files(directory)
            original = holdout.evaluate_holdout

            def interrupted(item):
                if item["symbol"] == "AAPL":
                    raise RuntimeError("simulated interrupted fit")
                return original(item)

            with patch.object(holdout, "evaluate_holdout", side_effect=interrupted):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(holdout.run(panel_path, report_path), 1)
            with patch.object(holdout, "evaluate_holdout", wraps=original) as evaluate:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        holdout.run(panel_path, report_path, resume=True), 0
                    )
                evaluate.assert_called_once()
                self.assertEqual(evaluate.call_args.args[0]["symbol"], "AAPL")


if __name__ == "__main__":
    unittest.main()
