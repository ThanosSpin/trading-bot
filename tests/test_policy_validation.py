import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from predictive_model.features import add_spy_regime_features
from predictive_model.model_evaluation import promotion_decision
from predictive_model.model_monitor import log_prediction
from predictive_model.model_xgb import _build_thresholded_binary_target, _time_ordered_train_cal_test_split
from predictive_model.policy_validation import (
    fit_policy, independent_trade_metrics, policy_predictions, purge_before, score_policy,
)


class PolicyValidationTests(unittest.TestCase):
    def test_scoring_can_enter_between_fixed_stride_timestamps(self):
        class FeatureProbability:
            def predict_proba(self, X):
                return np.column_stack([1 - X.probability, X.probability])
        index = pd.date_range("2026-01-01", periods=8, freq="15min")
        X = pd.DataFrame({"probability": [.1, .9, .9, .1, .1, .1, .1, .1]}, index=index)
        ends = pd.Series(index + pd.Timedelta(hours=1), index=index)
        policy = {"features": ["probability"], "model": FeatureProbability(), "movement_model": None,
                  "movement_threshold": 0., "decision_threshold": .5, "regime_config": None}
        metrics, records = score_policy(policy, X, pd.Series(1, index=index),
                                        pd.Series(.01, index=index), ends, "daily")
        self.assertEqual(metrics["trade_count"], 1)
        self.assertEqual(len(records), 8)

    def test_purge_uses_original_end_after_rows_are_filtered(self):
        index = pd.date_range("2026-01-01", periods=150, freq="h")
        X = pd.DataFrame({"signal": np.arange(150)}, index=index)
        ends = pd.Series(index + pd.Timedelta(hours=10), index=index)
        X = X.iloc[::2]
        boundary = X.index[25]
        prior = purge_before(X.iloc[:25], ends, boundary)
        self.assertTrue((ends.reindex(prior.index) < boundary).all())
        self.assertLess(len(prior), 25)

    def test_final_split_purges_both_boundaries(self):
        index = pd.date_range("2026-01-01", periods=200, freq="15min")
        X = pd.DataFrame({"signal": np.arange(200)}, index=index)
        ends = pd.Series(index + pd.Timedelta(hours=1), index=index)
        y = pd.Series(np.arange(200) % 2, index=index)
        fit, _, cal, _, test, _ = _time_ordered_train_cal_test_split(X, y, label_end=ends)
        self.assertLess(ends.reindex(fit.index).max(), cal.index.min())
        self.assertLess(ends.reindex(cal.index).max(), test.index.min())

    def test_target_matches_meaningful_up_event_and_rejects_missing_bars(self):
        index = pd.date_range("2026-10-01 09:30", periods=10, freq="15min", tz="America/New_York")
        frame = pd.DataFrame({"Close": [100, 100, 100, 100, 100.1, 100.3, 100, 99, 99, 100]}, index=index)
        result = _build_thresholded_binary_target(frame, "intraday_mom", True)
        self.assertEqual(result.evaluation_target.iloc[0], 0)
        self.assertEqual(result.evaluation_target.iloc[1], 1)
        self.assertEqual(result.label_end.iloc[0], index[4])
        missing_bar = _build_thresholded_binary_target(frame.drop(index[2]), "intraday_mom", True)
        self.assertTrue(pd.isna(missing_bar.forward_return.iloc[0]))

    def test_future_volatility_does_not_change_past_features(self):
        index = pd.date_range("2025-01-01", periods=100, freq="B")
        benchmark = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(np.sin(np.arange(100)) * .01))}, index=index)
        short = add_spy_regime_features(benchmark.iloc[:60], benchmark.iloc[:60], mode="daily")
        future = benchmark.copy()
        future.iloc[60:, 0] *= np.exp(np.arange(40) / 5)
        full = add_spy_regime_features(future, future, mode="daily")
        np.testing.assert_allclose(short.spy_vol_regime, full.spy_vol_regime.iloc[:60])

    def test_fixed_horizon_positions_do_not_overlap_and_pay_each_round_trip(self):
        index = pd.date_range("2026-01-01", periods=8, freq="15min")
        ends = pd.Series(index + pd.Timedelta(hours=1), index=index)
        result = independent_trade_metrics(np.ones(8), np.full(8, .8), np.full(8, .01),
                                           np.ones(8), index, ends, cost_bps=10)
        self.assertEqual(result["trade_count"], 2)
        self.assertAlmostEqual(result["net_return"], 1.009 ** 2 - 1)
        loss = independent_trade_metrics([0], [.2], [-.02], [True], index[:1], ends, cost_bps=0)
        self.assertAlmostEqual(loss["max_drawdown"], -.02)

    def test_policy_tuning_labels_do_not_change_fitted_models(self):
        index = pd.date_range("2025-01-01", periods=300, freq="D")
        X = pd.DataFrame({"signal": np.sin(np.arange(300)), "other": np.cos(np.arange(300))}, index=index)
        y = pd.Series((X.signal > 0).astype(int), index=index)
        returns = pd.Series(np.where(y, .01, -.01), index=index)
        ends = pd.Series(index + pd.Timedelta(days=1), index=index)
        options = dict(mode="daily", model_params={"n_estimators": 8, "max_depth": 2, "n_jobs": 1}, max_features=1)
        first = fit_policy(X, y, y, None, returns, ends, **options)
        changed = y.copy()
        changed.iloc[-40:] = 1 - changed.iloc[-40:]
        second = fit_policy(X, changed, changed, None, returns, ends, **options)
        np.testing.assert_allclose(policy_predictions(first, X)[2], policy_predictions(second, X)[2])
        self.assertEqual(first["features"], second["features"])
        split = first["split_metadata"]
        self.assertLess(pd.Timestamp(split["fit_label_end"]), pd.Timestamp(split["calibration_start"]))
        self.assertLess(pd.Timestamp(split["calibration_label_end"]), pd.Timestamp(split["policy_start"]))

    def test_monitor_logs_joint_probability_and_preserves_strategy_score(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"PREDICTION_LOGS_DIR": directory}):
            log_prediction("TEST", "daily", .8, 100., {"target_event": "forward_return_above_min_move",
                "calibration_probability": .24, "min_move": .002, "policy_version": 7})
            row = pd.read_csv(Path(directory) / "predictions_TEST.csv").iloc[0]
            self.assertEqual(row.predicted_prob, .24)
            self.assertEqual(row.strategy_score, .8)

    def test_archived_evaluation_cannot_pass_new_promotion_contract(self):
        decision = promotion_decision({"mode": "daily", "walk_forward_evaluation": {"version": 6}}, None)
        self.assertFalse(decision["accepted"])
        self.assertTrue(any("target event" in reason for reason in decision["reasons"]))

    def test_single_class_calibration_is_rejected(self):
        index = pd.date_range("2025-01-01", periods=200, freq="D")
        X = pd.DataFrame({"signal": np.arange(200) % 2}, index=index)
        y = pd.Series(np.arange(200) % 2, index=index)
        y.iloc[140:170] = 0
        ends = pd.Series(index + pd.Timedelta(days=1), index=index)
        with self.assertRaisesRegex(ValueError, "Insufficient calibration evidence"):
            fit_policy(X, y, y, None, pd.Series(.01, index=index), ends,
                       mode="daily", model_params={"n_estimators": 2, "n_jobs": 1})


if __name__ == "__main__":
    unittest.main()
