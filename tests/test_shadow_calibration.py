import copy
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import monthly_model_retrain as monthly
from predictive_model.policy_validation import fit_policy, policy_predictions, policy_window_boundaries


class ShadowCalibrationTests(unittest.TestCase):
    @staticmethod
    def intraday_frame(days=24):
        dates = pd.bdate_range("2026-10-01", periods=days)
        index = pd.DatetimeIndex([date + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(minutes=15 * bar)
                                  for date in dates for bar in range(26)]).tz_localize("America/New_York")
        signal = np.arange(len(index)) % 2
        X = pd.DataFrame({"signal": signal, "other": np.sin(np.arange(len(index)))}, index=index)
        y = pd.Series(signal, index=index)
        returns = pd.Series(np.where(signal, .005, -.005), index=index)
        ends = pd.Series(index + pd.Timedelta(minutes=15), index=index)
        return X, y, returns, ends

    def test_sample_diagnostics_are_retained_and_printed_before_failure(self):
        from contextlib import redirect_stdout
        X, y, returns, ends = self.intraday_frame()
        output = io.StringIO()
        with redirect_stdout(output):
            policy = fit_policy(X, y, y, None, returns, ends, mode="intraday",
                                family="constant", model_params={}, min_calibration_sessions=5)
        counts = policy["split_metadata"]["sample_diagnostics"]
        self.assertEqual(counts["after_routing"]["fit"], policy["split_metadata"]["train_samples"])
        self.assertEqual(sum(counts["direction_classes"]["calibration"].values()),
                         policy["split_metadata"]["calibration_samples"])
        self.assertIn("[POLICY SAMPLES]", output.getvalue())
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(ValueError, "Insufficient calibration evidence"):
            fit_policy(X, y * 0, y * 0, None, returns, ends, mode="intraday",
                       model_params={}, min_calibration_sessions=5)
        self.assertIn("direction_classes", output.getvalue())

    def test_expansion_reserves_whole_dates_without_using_future_outcomes(self):
        X, _, _, _ = self.intraday_frame()
        cal, tune = policy_window_boundaries(X, "intraday", 5)
        default_cal, _ = policy_window_boundaries(X, "intraday")
        self.assertLess(cal, default_cal)
        self.assertEqual(X.index[cal].strftime("%H:%M"), "09:30")
        self.assertEqual(X.index[tune].strftime("%H:%M"), "09:30")
        self.assertGreaterEqual(len(set(X.index[cal:tune].date)), 5)
        self.assertGreaterEqual(len(set(X.index[:cal].date)), 5)
        utc = X.copy()
        utc.index = utc.index.tz_convert("UTC")
        self.assertEqual(policy_window_boundaries(utc, "intraday", 5), (cal, tune))

    def test_default_split_is_unchanged(self):
        X, _, _, _ = self.intraday_frame()
        n = len(X)
        self.assertEqual(policy_window_boundaries(X, "intraday"),
                         (n - 2 * max(20, int(.15 * n)), n - max(20, int(.15 * n))))

    def test_too_little_past_history_is_rejected(self):
        X, _, _, _ = self.intraday_frame(days=8)
        with self.assertRaisesRegex(ValueError, "Insufficient preceding sessions"):
            policy_window_boundaries(X, "intraday", 5)

    def test_expanded_windows_remain_purged_and_tuning_cannot_refit(self):
        X, y, returns, ends = self.intraday_frame()
        options = dict(mode="intraday", model_params={"n_estimators": 8, "max_depth": 2, "n_jobs": 1},
                       min_calibration_sessions=5)
        first = fit_policy(X, y, y, None, returns, ends, **options)
        _, tuning_start = policy_window_boundaries(X, "intraday", 5)
        changed_y, changed_returns = y.copy(), returns.copy()
        changed_y.iloc[tuning_start:] = 1 - changed_y.iloc[tuning_start:]
        changed_returns.iloc[tuning_start:] *= -100
        second = fit_policy(X, changed_y, changed_y, None, changed_returns, ends, **options)
        np.testing.assert_allclose(policy_predictions(first, X)[2], policy_predictions(second, X)[2])
        split = first["split_metadata"]
        self.assertGreaterEqual(split["calibration_session_count"], 5)
        self.assertLess(pd.Timestamp(split["fit_label_end"]), pd.Timestamp(split["calibration_start"]))
        self.assertLess(pd.Timestamp(split["calibration_label_end"]), pd.Timestamp(split["policy_start"]))

    def test_class_requirement_is_retained_and_identifies_movement_gate(self):
        X, y, returns, ends = self.intraday_frame()
        movement = y.copy()
        cal, tune = policy_window_boundaries(X, "intraday", 5)
        movement.iloc[cal:tune] = 1
        with self.assertRaisesRegex(ValueError, "Insufficient calibration evidence.*movement_gate"):
            fit_policy(X, y, y, movement, returns, ends, mode="intraday",
                       model_params={"n_estimators": 2, "n_jobs": 1}, min_calibration_sessions=5)

    def test_reserved_dates_do_not_require_regime_activity_on_every_date(self):
        X, y, returns, ends = self.intraday_frame()
        cal, _ = policy_window_boundaries(X, "intraday", 5)
        excluded_date = X.index[cal].date()

        def routed(frame, config, mode):
            return pd.Series(frame.index.date != excluded_date, index=frame.index)

        with patch("predictive_model.policy_validation._regime_mask", side_effect=routed):
            policy = fit_policy(X, y, y, None, returns, ends, mode="intraday",
                                model_params={"n_estimators": 2, "n_jobs": 1}, min_calibration_sessions=5)
        split = policy["split_metadata"]
        self.assertEqual(split["calibration_window_session_count"], 5)
        self.assertEqual(split["calibration_session_count"], 4)
        self.assertGreaterEqual(min(split["direction_calibration_classes"].values()), 5)

    def test_experiments_cannot_run_without_shadow(self):
        for flags in (["--daily-single-stage"], ["--intraday-calibration-sessions", "5"],
                      ["--offline-data-dir", "/tmp/snapshots"]):
            with self.subTest(flags=flags), patch("sys.argv", ["monthly_model_retrain.py", *flags]), \
                 patch.object(monthly, "_train_to_stage") as train, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    monthly.main()
                self.assertEqual(error.exception.code, 2)
                train.assert_not_called()

    def test_daily_override_does_not_remove_intraday_gate(self):
        artifact = {"features": ["x"], "metrics": {}, "trained_at": "2026-10-01T00:00:00"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(monthly, "MODEL_DIR", Path(tmp)), \
             patch.object(monthly, "MODES", ("daily", "intraday_mom")), \
             patch.object(monthly, "USE_TWO_STAGE", True), \
             patch.object(monthly, "_fetch_training_data", return_value=pd.DataFrame({"x": [1]})), \
             patch.object(monthly, "train_model", side_effect=lambda *a, **k: copy.deepcopy(artifact)) as train, \
             patch.object(monthly, "validate_artifact"), \
             patch.object(monthly, "promotion_decision", return_value={"accepted": False, "reasons": ["not promoted"]}):
            monthly._train_to_stage(["SPY"], Path(tmp), daily_single_stage=True, intraday_calibration_sessions=5)
        self.assertFalse(train.call_args_list[0].kwargs["use_two_stage"])
        self.assertNotIn("min_calibration_sessions", train.call_args_list[0].kwargs)
        self.assertTrue(train.call_args_list[1].kwargs["use_two_stage"])
        self.assertEqual(train.call_args_list[1].kwargs["min_calibration_sessions"], 5)

    def test_offline_snapshot_loader_never_fetches_network_data(self):
        X, _, _, _ = self.intraday_frame()
        with tempfile.TemporaryDirectory() as tmp, patch.object(monthly, "fetch_historical_data") as daily, \
             patch.object(monthly, "fetch_intraday_history") as intraday:
            path = Path(tmp) / "SPY_60d_15m.parquet"
            X.to_parquet(path)
            data = monthly._fetch_training_data("SPY", "intraday", Path(tmp))
            self.assertEqual(len(data), len(X))
            self.assertEqual(len(data.attrs["training_snapshot"]["sha256"]), 64)
            daily.assert_not_called()
            intraday.assert_not_called()


if __name__ == "__main__":
    unittest.main()
