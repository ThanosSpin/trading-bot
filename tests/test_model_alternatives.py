from importlib import util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_model_alternatives import stress_existing_signals, write_report
from predictive_model.policy_validation import (
    FAMILIES, RIDGE_ALPHA, _estimator, evaluate_policies, fit_policy, policy_predictions,
)


class ModelAlternativesTests(unittest.TestCase):
    @staticmethod
    def problem():
        index = pd.date_range("2024-01-01", periods=400, freq="B")
        signal = np.sin(np.arange(400) * .71)
        X = pd.DataFrame({"signal": signal, "other": np.cos(np.arange(400) * .31)}, index=index)
        # Neutral returns must remain in the regression's fit/calibration data.
        returns = pd.Series(.01 * signal, index=index)
        actual = (returns > .002).astype(int)
        direction = pd.Series(np.where(returns.abs() > .002, (returns > 0).astype(int), np.nan), index=index)
        movement = (returns.abs() > .002).astype(int)
        ends = pd.Series(index, index=index).shift(-1)
        ends.iloc[-1] = index[-1] + pd.offsets.BDay(1)
        return X, actual, direction, movement, returns, ends

    def test_return_forecast_is_not_mislabeled_as_probability(self):
        X, actual, direction, movement, returns, ends = self.problem()
        policy = fit_policy(X, actual, direction, movement, returns, ends,
                            mode="daily", model_params={}, family="ridge_return")
        _, _, probability, score = policy_predictions(policy, X)
        np.testing.assert_allclose(score, policy["model"].predict_return(X))
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())
        self.assertTrue((score < 0).any())
        self.assertEqual(policy["score_kind"], "expected_return")
        self.assertGreaterEqual(policy["decision_threshold"], .001)
        self.assertLessEqual(policy["decision_threshold"], .003)
        self.assertEqual(policy["base_model"].named_steps["ridge"].alpha, RIDGE_ALPHA)
        # Train scaler counts every fit row, including small/neutral returns.
        self.assertEqual(policy["base_model"].named_steps["standardscaler"].n_samples_seen_,
                         policy["split_metadata"]["train_samples"])

    def test_tuning_returns_cannot_change_regression_or_calibration(self):
        X, actual, direction, movement, returns, ends = self.problem()
        first = fit_policy(X, actual, direction, movement, returns, ends,
                           mode="daily", model_params={}, family="ridge_return")
        mutated = returns.copy()
        mutated.iloc[-50:] = np.linspace(-1., 1., 50)
        second = fit_policy(X, actual, direction, movement, mutated, ends,
                            mode="daily", model_params={}, family="ridge_return")
        np.testing.assert_allclose(policy_predictions(first, X)[2], policy_predictions(second, X)[2])
        np.testing.assert_allclose(policy_predictions(first, X)[3], policy_predictions(second, X)[3])

    def test_return_model_reports_mean_forecast_baseline_on_each_fold(self):
        X, actual, direction, movement, returns, ends = self.problem()
        evaluation = evaluate_policies(X, actual, returns, ends, model_params={}, mode="daily",
            training_target=direction, movement_target=movement, n_splits=3,
            families=("ridge_return",))["ridge_return"]
        self.assertGreater(evaluation["aggregate"]["return_mse_skill_score"], 0.)
        self.assertIn("expected_return", evaluation["predictions"][0])
        self.assertIn("baseline_return", evaluation["predictions"][0])
        for fold in evaluation["folds"]:
            self.assertLess(pd.Timestamp(fold["fit_label_end"]), pd.Timestamp(fold["calibration_start"]))
            self.assertLess(pd.Timestamp(fold["calibration_label_end"]), pd.Timestamp(fold["policy_start"]))

    def test_cost_stress_preserves_signals_and_trade_count(self):
        records = [{"timestamp": f"2026-01-0{i+1}", "label_end": f"2026-01-0{i+2}",
                    "actual": 1, "calibration_probability": .7, "forward_return": .01,
                    "decision_score": .003, "threshold": .001} for i in range(5)]
        stressed = stress_existing_signals(records)
        self.assertEqual(stressed["10.0"]["trade_count"], stressed["30.0"]["trade_count"])
        self.assertGreater(stressed["10.0"]["net_return"], stressed["30.0"]["net_return"])

    def test_unavailable_candidate_is_reported_without_fabricated_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = {"SPY": {"catboost": {"status": "dependency_unavailable", "reason": "not installed"}}}
            write_report(root, {}, results)
            report = (root / "README.md").read_text()
            self.assertIn("dependency_unavailable", report)
            self.assertIn("not a fresh holdout", report)

    def test_production_defaults_exclude_optional_research_dependencies(self):
        self.assertNotIn("catboost", FAMILIES)
        self.assertNotIn("ridge_return", FAMILIES)
        with self.assertRaisesRegex(ValueError, "Unknown classifier family"):
            _estimator("misspelled_model", {}, pd.Series([0, 1]))

    @unittest.skipUnless(util.find_spec("catboost") is not None, "Optional CatBoost dependency is unavailable")
    def test_catboost_real_fit_and_chronological_calibration(self):
        X, actual, direction, movement, returns, ends = self.problem()
        policy = fit_policy(X, actual, direction, movement, returns, ends,
                            mode="daily", model_params={}, max_features=1, family="catboost")
        _, _, probability, _ = policy_predictions(policy, X)
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())
        self.assertTrue(policy["base_model"].get_param("has_time"))


if __name__ == "__main__":
    unittest.main()
