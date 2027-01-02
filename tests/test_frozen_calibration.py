"""Frozen calibration preserves fitted weights and disjoint time windows."""

import copy
import io
import unittest
import warnings
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator

from predictive_model.model_evaluation import _fit_estimator
from tests import test_horizon_accounting
from train_model.compare_model_families import FAMILIES


class FrozenCalibrationTests(unittest.TestCase):
    def assert_frozen_matches_previous(self, estimator, X_cal, y_cal, X_test, method):
        # This deprecated branch is a numerical reference only, never production.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            previous = CalibratedClassifierCV(
                copy.deepcopy(estimator), method=method, cv="prefit", n_jobs=1
            ).fit(X_cal, y_cal)
        before = (
            estimator.predict_proba(X_test).copy()
            if hasattr(estimator, "predict_proba")
            else estimator.decision_function(X_test).copy()
        )
        # FrozenEstimator must prevent every attempt to refit the classifier,
        # including preprocessing pipelines, when fitting the calibrator.
        with patch.object(
            type(estimator),
            "fit",
            side_effect=AssertionError("Base estimator was refitted"),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                calibrated = CalibratedClassifierCV(
                    FrozenEstimator(estimator), method=method, ensemble=False, n_jobs=1
                ).fit(X_cal, y_cal)
            self.assertFalse(any("prefit" in str(item.message) for item in caught))
        after = (
            estimator.predict_proba(X_test)
            if hasattr(estimator, "predict_proba")
            else estimator.decision_function(X_test)
        )
        np.testing.assert_array_equal(before, after)
        self.assertIs(
            calibrated.calibrated_classifiers_[0].estimator.estimator, estimator
        )
        np.testing.assert_allclose(
            previous.predict_proba(X_test),
            calibrated.predict_proba(X_test),
            rtol=1e-10,
            atol=1e-12,
        )
        stream = io.BytesIO()
        joblib.dump(calibrated, stream)
        stream.seek(0)
        np.testing.assert_array_equal(
            calibrated.predict_proba(X_test), joblib.load(stream).predict_proba(X_test)
        )

    def test_sigmoid_all_four_families_preserve_weights_and_calibration_results(self):
        inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
        X, y = inputs["X"], inputs["y"]
        X_fit, y_fit = X.iloc[:160], y.iloc[:160]
        X_cal, y_cal = X.iloc[180:220], y.iloc[180:220]
        X_test = X.iloc[250:]
        self.assertLess(X_fit.index.max(), X_cal.index.min())
        self.assertLess(X_cal.index.max(), X_test.index.min())
        for family in FAMILIES:
            with self.subTest(family=family):
                base = _fit_estimator(
                    family, inputs["model_params"], X_fit, y_fit, X_cal, y_cal
                )
                self.assert_frozen_matches_previous(
                    base, X_cal, y_cal, X_test, "sigmoid"
                )

    def test_multiclass_isotonic_preserves_weights_and_calibration_results(self):
        inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
        X = inputs["X"]
        labels = np.arange(len(X)) % 3
        base = RandomForestClassifier(n_estimators=8, random_state=42, n_jobs=1).fit(
            X.iloc[:160], labels[:160]
        )
        self.assert_frozen_matches_previous(
            base, X.iloc[180:220], labels[180:220], X.iloc[250:], "isotonic"
        )


if __name__ == "__main__":
    unittest.main()
