import unittest
import numpy as np
import pandas as pd
from predictive_model.model_evaluation import (
    EVALUATION_VERSION, evaluate_walk_forward, promotion_decision, walk_forward_splits,
)


class CandidateComparisonTests(unittest.TestCase):
    def test_regular_can_pass_while_extended_sessions_fail(self):
        records = []
        for day in pd.bdate_range("2026-03-02", periods=12):
            for i in range(12):
                actual = i % 2
                time = day.tz_localize("America/New_York") + pd.Timedelta(hours=10, minutes=5*i)
                records.append({"timestamp": time.isoformat(), "actual": actual,
                                "probability": 0.9 if actual else 0.1,
                                "calibration_probability": 0.9 if actual else 0.1,
                                "baseline_probability": 0.5,
                                "forward_return": 0.01 if actual else -0.01,
                                "threshold": 0.55, "fold": 1 + len(records)//48})
        artifact = {"mode": "intraday_mom", "extended_hours_trained": True,
                    "walk_forward_evaluation": {"version": EVALUATION_VERSION,
                    "n_splits": 3, "gap_bars": 4, "predictions": records}}
        result = promotion_decision(artifact, None)
        self.assertTrue(result["accepted"], result)
        self.assertTrue(result["scopes"]["regular"]["accepted"])
        self.assertFalse(result["scopes"]["premarket"]["accepted"])
        self.assertFalse(result["scopes"]["after_hours"]["accepted"])
        # A supported incumbent must still be compared, not bypassed.
        duplicate = promotion_decision(artifact, artifact)
        self.assertFalse(duplicate["accepted"], duplicate)

    def test_algorithms_score_identical_dates_and_labels(self):
        index = pd.date_range("2025-01-01", periods=240, freq="h", tz="UTC")
        values = (np.arange(240) // 4) % 2
        X = pd.DataFrame({"signal": values, "noise": np.sin(np.arange(240))}, index=index)
        y = pd.Series(values, index=index)
        inputs = dict(X=X, y=y, forward_returns=pd.Series(np.where(values, .01, -.01), index=index),
                      model_params={"n_estimators": 5, "max_depth": 2, "n_jobs": 1,
                                    "eval_metric": "logloss", "random_state": 42},
                      mode="intraday_mom", n_splits=3, holding_period_bars=4)
        evaluations = [evaluate_walk_forward(**inputs, estimator_family=family)
                       for family in ("xgboost", "logistic")]
        keys = [[(r["timestamp"], r["fold"], r["actual"])
                 for r in result["predictions"]] for result in evaluations]
        self.assertEqual(keys[0], keys[1])
        expected = sum(fold["test_end"] - fold["test_start"]
                       for fold in walk_forward_splits(240, n_splits=3, gap_bars=4))
        self.assertEqual(len(keys[0]), expected)
        self.assertEqual(evaluations[0]["sampling_method"], "timestamp_nonoverlap")
        self.assertEqual(evaluations[1]["gap_bars"], 4)
        self.assertTrue(np.isfinite(evaluations[1]["aggregate"]["brier_score"]))


if __name__ == "__main__":
    unittest.main()
