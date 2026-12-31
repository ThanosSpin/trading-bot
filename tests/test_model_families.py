"""Numerical checks for optional daily and intraday challengers."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

from predictive_model.model_evaluation import _fit_estimator, evaluate_walk_forward
from tests import test_horizon_accounting
from train_model.compare_model_families import FAMILIES, compare, load_dataset


class ModelFamilyTests(unittest.TestCase):
    def test_all_families_share_labels_folds_and_finite_calibrated_probabilities(self):
        for mode in ("daily", "intraday_mr", "intraday_mom"):
            inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
            inputs["mode"] = mode
            inputs["max_features"] = 1
            expected = None
            for family in FAMILIES:
                with self.subTest(mode=mode, family=family):
                    result = evaluate_walk_forward(**inputs, estimator_family=family)
                    rows = result["predictions"]
                    keys = [(r["timestamp"], r["fold"], r["actual"]) for r in rows]
                    self.assertTrue(keys)
                    if expected is None:
                        expected = keys
                    self.assertEqual(keys, expected)
                    p = np.array([r["probability"] for r in rows])
                    self.assertTrue(np.isfinite(p).all())
                    self.assertTrue(((p >= 0) & (p <= 1)).all())
                    self.assertEqual(result["cost_bps"], 10.0)

    def test_imputation_and_scaling_fit_training_rows_only(self):
        inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
        X = inputs["X"].copy()
        X.iloc[0, 0] = np.nan
        for family in ("ridge", "random_forest"):
            with self.subTest(family=family):
                fit = _fit_estimator(
                    family,
                    inputs["model_params"],
                    X.iloc[:100],
                    inputs["y"].iloc[:100],
                    X.iloc[100:150] + 1000,
                    inputs["y"].iloc[100:150],
                )
                np.testing.assert_allclose(
                    fit.named_steps["imputer"].statistics_,
                    X.iloc[:100].median().to_numpy(),
                )

    def test_dataset_contracts_keep_symbol_and_mode(self):
        inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
        inputs["mode"] = "daily"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.joblib"
            for version in (2, 3):
                saved = dict(symbol="AAPL", dataset_contract_version=version)
                saved.update(inputs if version == 2 else {"evaluation_inputs": inputs})
                joblib.dump(saved, path)
                symbol, loaded = load_dataset(path)
                self.assertEqual(symbol, "AAPL")
                self.assertEqual(loaded["mode"], "daily")

    def test_daily_report_evaluates_real_calibrated_challenger(self):
        inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
        inputs["mode"] = "daily"
        results = compare(inputs, ["ridge"])
        self.assertNotIn("error", results["ridge"])
        self.assertIn("accepted", results["ridge"]["assessment"])
        self.assertEqual(results["ridge"]["evaluation"]["mode"], "daily")

    def test_failure_is_reported_without_substitution_or_install(self):
        with patch(
            "train_model.compare_model_families.evaluate_walk_forward",
            side_effect=ImportError("dependency missing"),
        ) as evaluate:
            result = compare(
                test_horizon_accounting.HorizonAccountingTests.inputs(), ["catboost"]
            )
        self.assertIn("ImportError", result["catboost"]["error"])
        evaluate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
