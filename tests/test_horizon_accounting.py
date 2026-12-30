"""Independent target accounting and calibration-only threshold abstention."""

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from predictive_model.model_evaluation import (
    ABSTAIN_THRESHOLD,
    EVALUATION_VERSION,
    cost_aware_metrics,
    evaluate_walk_forward,
    optimize_cost_aware_threshold,
    _session_candidate,
)
from train_model.analyze_intraday_losses import analyze_evaluation


class HorizonAccountingTests(unittest.TestCase):
    @staticmethod
    def inputs():
        index = pd.date_range("2026-03-02T14:30Z", periods=300, freq="h")
        target = pd.Series((np.arange(300) // 4) % 2, index=index)
        return dict(
            X=pd.DataFrame(
                {"signal": target, "noise": np.sin(np.arange(300))}, index=index
            ),
            y=target,
            forward_returns=pd.Series(np.where(target, 0.01, -0.01), index=index),
            model_params={
                "n_estimators": 5,
                "max_depth": 2,
                "n_jobs": 1,
                "eval_metric": "logloss",
                "random_state": 42,
            },
            mode="intraday_mom",
            n_splits=3,
            holding_period_bars=4,
        )

    def test_consecutive_forecasts_each_pay_round_trip_cost(self):
        result = cost_aware_metrics(
            np.ones(3),
            np.ones(3),
            np.array([0.01, -0.02, 0.005]),
            0.5,
            cost_bps=10,
            trade_accounting="independent_horizons",
        )
        net = np.array([0.009, -0.021, 0.004])
        self.assertEqual(result["trade_count"], 3)
        self.assertAlmostEqual(result["net_return"], np.prod(1 + net) - 1)
        self.assertAlmostEqual(result["profit_factor"], 0.013 / 0.021)
        self.assertAlmostEqual(result["win_rate"], 2 / 3)
        self.assertAlmostEqual(result["average_net_trade_return"], net.mean())

    def test_sparse_or_cross_session_forecasts_are_never_merged(self):
        for groups in ([1, 1, 1], [1, 2, 3]):
            result = cost_aware_metrics(
                np.ones(3),
                np.ones(3),
                np.full(3, 0.002),
                0.5,
                group_ids=groups,
                trade_accounting="independent_horizons",
            )
            self.assertEqual(result["trade_count"], 3)
            self.assertAlmostEqual(result["net_return"], 1.001**3 - 1)

    def test_initial_loss_counts_toward_drawdown(self):
        result = cost_aware_metrics(
            np.array([0]),
            np.array([1.0]),
            np.array([-0.02]),
            0.5,
            trade_accounting="independent_horizons",
        )
        self.assertAlmostEqual(result["max_drawdown"], -0.021)

    def test_costs_only_apply_to_selected_horizons(self):
        result = cost_aware_metrics(
            np.ones(3),
            np.array([0.8, 0.2, 0.9]),
            np.full(3, 0.002),
            0.5,
            trade_accounting="independent_horizons",
        )
        self.assertEqual(result["trade_count"], 2)
        self.assertEqual(result["bars_in_market"], 2)
        self.assertAlmostEqual(result["net_return"], 1.001**2 - 1)

    def test_unsupported_optimizer_abstains_instead_of_selecting_failed_attempt(self):
        result = optimize_cost_aware_threshold(
            np.ones(20),
            np.ones(20),
            np.full(20, -0.01),
            minimum_trades=5,
            trade_accounting="independent_horizons",
        )
        self.assertFalse(result["eligible"])
        self.assertTrue(result["abstained"])
        self.assertEqual(result["best_threshold"], ABSTAIN_THRESHOLD)
        self.assertLessEqual(result["best_attempted_threshold"], 0.65)
        self.assertEqual(result["selected_metrics"]["trade_count"], 0)
        self.assertEqual(result["selected_metrics"]["net_return"], 0)
        self.assertGreater(len(result["grid"]), 1)

    def test_all_unsupported_folds_preserve_probability_scoring_and_abstain(self):
        inputs = self.inputs()
        inputs["forward_returns"][:] = -0.01
        evaluation = evaluate_walk_forward(**inputs)
        self.assertEqual(evaluation["version"], EVALUATION_VERSION)
        self.assertEqual(evaluation["trade_accounting"], "independent_horizons")
        self.assertTrue(all(fold["abstained"] for fold in evaluation["folds"]))
        self.assertTrue(
            all(not row["trade_enabled"] for row in evaluation["predictions"])
        )
        self.assertEqual(evaluation["aggregate"]["trade_count"], 0)
        self.assertEqual(evaluation["aggregate"]["net_return"], 0)
        self.assertIsNotNone(evaluation["aggregate"]["brier_score"])
        expected_brier = np.mean(
            [
                (row["calibration_probability"] - row["actual"]) ** 2
                for row in evaluation["predictions"]
            ]
        )
        self.assertAlmostEqual(evaluation["aggregate"]["brier_score"], expected_brier)
        self.assertEqual(evaluation["decision_threshold"], ABSTAIN_THRESHOLD)
        report, _, trades = analyze_evaluation(evaluation)
        self.assertEqual(report["abstained_forecasts"], len(evaluation["predictions"]))
        self.assertTrue(trades.empty)
        self.assertTrue(
            all(row["trade_count"] == 0 for row in report["counterfactuals"])
        )

    def test_only_supported_fold_thresholds_contribute_to_artifact_median(self):
        optimizations = [
            dict(best_threshold=1.01, best_score=0, eligible=False),
            dict(best_threshold=0.55, best_score=0.1, eligible=True),
            dict(best_threshold=0.65, best_score=0.2, eligible=True),
        ]
        with patch(
            "predictive_model.model_evaluation.optimize_cost_aware_threshold",
            side_effect=optimizations,
        ):
            evaluation = evaluate_walk_forward(**self.inputs())
        self.assertAlmostEqual(evaluation["decision_threshold"], 0.60)
        self.assertEqual(
            evaluation["threshold_optimization"]["supported_fold_count"], 2
        )
        first = [row for row in evaluation["predictions"] if row["fold"] == 1]
        self.assertTrue(first)
        self.assertTrue(
            all(row["threshold"] == 1.01 and not row["trade_enabled"] for row in first)
        )
        self.assertEqual(evaluation["folds"][0]["metrics"]["trade_count"], 0)
        self.assertEqual(
            evaluation["aggregate"]["trade_count"],
            sum(
                row["probability"] >= row["threshold"]
                for row in evaluation["predictions"]
            ),
        )
        report, _, trades = analyze_evaluation(evaluation)
        self.assertTrue(report["reconciled_with_saved_aggregate"])
        self.assertTrue((trades["horizons"] == 1).all())
        self.assertEqual(
            report["accounting_checks"]["trades_spanning_forecast_gaps"], 0
        )
        # Session scoring uses the identical independent-horizon contract.
        for scope in ("regular", "premarket", "after_hours"):
            scoped, _, _ = _session_candidate(
                {"mode": "intraday_mom", "walk_forward_evaluation": evaluation}, scope
            )
            if scoped:
                score = scoped["walk_forward_evaluation"]["aggregate"]
                self.assertEqual(score["trade_count"], score["bars_in_market"])
                self.assertEqual(score["trade_accounting"], "independent_horizons")
