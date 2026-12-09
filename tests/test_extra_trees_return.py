import json
import unittest

import numpy as np

from evaluate_model_alternatives import evaluate_one_family
from predictive_model.policy_validation import (
    EXTRA_TREES_PARAMS, FAMILIES, fit_policy, policy_predictions,
)
from tests import test_model_alternatives


class ExtraTreesReturnTests(unittest.TestCase):
    def test_forecast_uses_all_returns_and_preserves_return_units(self):
        X, actual, direction, movement, returns, ends = test_model_alternatives.ModelAlternativesTests.problem()
        policy = fit_policy(X, actual, direction, movement, returns, ends,
                            mode="daily", model_params={}, max_features=1,
                            family="extra_trees_return")
        _, _, probability, score = policy_predictions(policy, X)
        np.testing.assert_allclose(score, policy["model"].predict_return(X))
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())
        self.assertTrue((score < 0).any())
        self.assertEqual(policy["score_kind"], "expected_return")
        self.assertGreaterEqual(policy["decision_threshold"], .001)
        self.assertLessEqual(policy["decision_threshold"], .003)
        self.assertIsNone(policy["movement_model"])
        self.assertEqual(policy["features"], list(X.columns))
        tree = policy["base_model"].named_steps["extratreesregressor"]
        self.assertEqual(tree.get_params()["max_depth"], EXTRA_TREES_PARAMS["max_depth"])
        self.assertEqual(tree.get_params()["min_samples_leaf"], 20)
        self.assertEqual(tree.estimators_[0].tree_.n_node_samples[0],
                         policy["split_metadata"]["train_samples"])

    def test_tuning_changes_cannot_refit_forecaster_or_probability_mapping(self):
        X, actual, direction, movement, returns, ends = test_model_alternatives.ModelAlternativesTests.problem()
        X.iloc[3:8, 1] = np.nan
        options = dict(mode="daily", model_params={}, family="extra_trees_return")
        first = fit_policy(X, actual, direction, movement, returns, ends, **options)
        modified_returns = returns.copy()
        modified_returns.iloc[-50:] = np.linspace(-1., 1., 50)
        second = fit_policy(X, actual, direction, movement, modified_returns, ends, **options)
        np.testing.assert_allclose(policy_predictions(first, X)[2], policy_predictions(second, X)[2])
        np.testing.assert_allclose(policy_predictions(first, X)[3], policy_predictions(second, X)[3])

    def test_real_walk_forward_and_cost_stress_are_serializable(self):
        X, actual, direction, movement, returns, ends = test_model_alternatives.ModelAlternativesTests.problem()
        problem = dict(X=X, actual=actual, direction=direction, movement=movement,
                       returns=returns, label_end=ends, horizon_bars=1)
        result, oof, historical = evaluate_one_family(problem, "extra_trees_return", "daily")
        self.assertEqual(result["threshold_units"], "fractional_return")
        self.assertIn("return_mse_skill_score", result["walk_forward"])
        self.assertIn("expected_return", oof[0])
        self.assertIn("baseline_return", historical[0])
        self.assertFalse(result["deployment_eligible"])
        stress = result["walk_forward_cost_stress"]
        self.assertEqual(stress["10.0"]["trade_count"], stress["30.0"]["trade_count"])
        self.assertGreaterEqual(stress["10.0"]["net_return"], stress["30.0"]["net_return"])
        json.dumps(result, allow_nan=False)
        self.assertNotIn("extra_trees_return", FAMILIES)


if __name__ == "__main__":
    unittest.main()
