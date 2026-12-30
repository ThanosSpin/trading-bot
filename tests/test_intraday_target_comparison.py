import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from predictive_model.model_evaluation import evaluate_walk_forward
from train_model.compare_intraday_targets import (
    CALIBRATION_PROFILES,
    COMPACT_FEATURES,
    VARIANTS,
    expected_dates,
    load_dataset,
    main,
    run_comparison,
    target_audit,
    variant_inputs,
)


def inputs_fixture():
    index = pd.date_range("2026-03-02T14:30Z", periods=600, freq="h")
    returns = pd.Series(
        np.tile([0.004, -0.004, 0.0015, 0.0005, -0.0005, -0.0015], 100), index=index
    )
    move = returns.abs().gt(0.002)
    y = returns.gt(0.002).astype(int)
    training = y.astype(float).where(move)
    return dict(
        X=pd.DataFrame(
            {
                name: np.sin(np.arange(600) / (i + 1))
                for i, name in enumerate(COMPACT_FEATURES)
            },
            index=index,
        ),
        y=y,
        training_target=training,
        movement_target=move.astype(int),
        forward_returns=returns,
        mode="intraday_mom",
        holding_period_bars=4,
        n_splits=3,
        gap_bars=4,
        cost_bps=10.0,
        max_features=12,
        model_params={
            "n_estimators": 5,
            "max_depth": 2,
            "n_jobs": 1,
            "eval_metric": "logloss",
            "random_state": 42,
        },
    )


class IntradayTargetComparisonTests(unittest.TestCase):
    def test_target_audit_identifies_profitable_neutral_rows(self):
        report = target_audit(inputs_fixture())
        all_rows = report["coverage"]["all"]
        self.assertEqual(all_rows["rows"], 600)
        self.assertEqual(all_rows["economic_positive_labels"], 200)
        self.assertEqual(all_rows["old_positive_labels"], 100)
        self.assertEqual(all_rows["economic_profitable_but_old_negative"], 100)
        self.assertEqual(
            all_rows["profitable_rows_excluded_from_direction_training"], 100
        )
        self.assertEqual(all_rows["old_positive_outside_movement_event"], 0)
        self.assertEqual(
            all_rows["conditional_labels_disagree_with_saved_evaluation"], 0
        )

    def test_economic_variants_estimate_identical_event_with_valid_factorization(self):
        inputs = inputs_fixture()
        original = inputs["training_target"].copy()
        single = variant_inputs(inputs, "economic_single_stage")
        two = variant_inputs(inputs, "economic_two_stage")
        pd.testing.assert_series_equal(single["y"], two["y"])
        self.assertTrue(single["training_target"].notna().all())
        self.assertTrue(single["movement_target"].eq(1).all())
        self.assertTrue(
            two["training_target"].notna().equals(two["movement_target"].astype(bool))
        )
        self.assertFalse(
            (two["y"].astype(bool) & ~two["movement_target"].astype(bool)).any()
        )
        pd.testing.assert_series_equal(inputs["training_target"], original)

    def test_boundary_cost_and_zero_return_have_unambiguous_labels(self):
        inputs = inputs_fixture()
        inputs["forward_returns"].iloc[:4] = [0.001, -0.001, 0.0, 0.001000001]
        result = variant_inputs(inputs, "economic_two_stage")
        self.assertEqual(result["y"].iloc[:4].tolist(), [0, 0, 0, 1])
        self.assertEqual(result["movement_target"].iloc[:4].tolist(), [0, 0, 0, 1])

    def test_research_weights_are_fixed_without_mutating_saved_parameters(self):
        inputs = inputs_fixture()
        inputs["model_params"]["scale_pos_weight"] = 2.0
        for variant in VARIANTS:
            result = variant_inputs(inputs, variant)
            self.assertNotIn("scale_pos_weight", result["model_params"])
            self.assertEqual(result["model_params"]["n_jobs"], 1)
        self.assertEqual(inputs["model_params"]["scale_pos_weight"], 2.0)

    def test_calibration_profiles_preserve_dates_and_increase_actual_windows(self):
        inputs = variant_inputs(inputs_fixture(), "economic_single_stage")
        expected = expected_dates(inputs)
        evaluations = []
        for name, (fraction, minimum) in CALIBRATION_PROFILES.items():
            evaluations.append(
                evaluate_walk_forward(
                    **inputs,
                    estimator_family="logistic",
                    calibration_fraction=fraction,
                    calibration_min_rows=minimum
                )
            )
        for evaluation in evaluations:
            self.assertEqual(
                [(row["timestamp"], row["fold"]) for row in evaluation["predictions"]],
                expected,
            )
        for left, right in zip(evaluations, evaluations[1:]):
            for smaller, larger in zip(left["folds"], right["folds"]):
                self.assertGreater(
                    larger["calibration_rows_all"], smaller["calibration_rows_all"]
                )
                self.assertGreater(
                    larger["threshold_calibration_samples"],
                    smaller["threshold_calibration_samples"],
                )
                self.assertLess(larger["fit_rows"], smaller["fit_rows"])
                self.assertEqual(larger["train_end"], smaller["train_end"])
                self.assertEqual(larger["test_start"], smaller["test_start"])

    def test_two_stage_and_single_stage_have_identical_economic_labels_and_baselines(
        self,
    ):
        inputs = inputs_fixture()
        evaluations = [
            evaluate_walk_forward(
                **variant_inputs(inputs, variant),
                estimator_family="logistic",
                calibration_fraction=0.3,
                calibration_min_rows=60
            )
            for variant in ("economic_single_stage", "economic_two_stage")
        ]
        for key in ("timestamp", "actual", "baseline_probability", "fold"):
            self.assertEqual(
                [row[key] for row in evaluations[0]["predictions"]],
                [row[key] for row in evaluations[1]["predictions"]],
            )

    def test_infeasible_window_fails_without_silently_reducing_calibration(self):
        with self.assertRaisesRegex(ValueError, "insufficient fit"):
            evaluate_walk_forward(**inputs_fixture(), calibration_fraction=0.99)
        for fraction in (0.0, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                evaluate_walk_forward(**inputs_fixture(), calibration_fraction=fraction)

    def test_loader_rejects_misaligned_labels(self):
        inputs = inputs_fixture()
        inputs["y"] = inputs["y"].iloc[::-1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.joblib"
            joblib.dump(dict(inputs, symbol="ABBV", dataset_contract_version=2), path)
            with self.assertRaisesRegex(ValueError, "align exactly"):
                load_dataset(path)

    def test_full_research_matrix_is_offline_and_does_not_change_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            dataset = directory / "source.joblib"
            joblib.dump(
                dict(
                    inputs_fixture(),
                    symbol="ABBV",
                    dataset_contract_version=2,
                    regime_config={},
                ),
                dataset,
            )
            original = dataset.read_bytes()
            output = directory / "reports"
            with patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Network forbidden"),
            ), patch.object(
                sys,
                "argv",
                ["comparison", "--dataset", str(dataset), "--output-dir", str(output)],
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(dataset.read_bytes(), original)
            report = json.loads(next(output.glob("*.json")).read_text())
            self.assertEqual(len(report["candidates"]), 18)
            self.assertTrue(
                all(
                    "evaluation" in candidate
                    for candidate in report["candidates"].values()
                )
            )
            self.assertEqual(report["deployment"], "research_only")
            self.assertFalse(list(directory.rglob("*.pkl")))
