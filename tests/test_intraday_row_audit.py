import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from train_model.audit_intraday_rows import audit_rows


class IntradayRowAuditTests(unittest.TestCase):
    @staticmethod
    def bars():
        days = pd.bdate_range("2026-03-02", periods=35)
        indexes = [pd.date_range(day + pd.Timedelta(hours=4), periods=64, freq="15min",
                                 tz="America/New_York") for day in days]
        index = indexes[0].append(indexes[1:]).tz_convert("UTC")
        rng = np.random.default_rng(42)
        close = 200 * np.exp(np.cumsum(rng.normal(0, .003, len(index))))
        return pd.DataFrame({"Open": close*.999, "High": close*1.004,
                             "Low": close*.996, "Close": close,
                             "Volume": rng.integers(100, 100000, len(index))}, index=index)

    def test_audit_accounts_for_filters_and_plans_same_nonoverlap_sampling(self):
        bars = self.bars()
        with patch("xgboost.XGBClassifier.fit", side_effect=AssertionError("Audit fitted a model")):
            with contextlib.redirect_stdout(io.StringIO()):
                result = audit_rows(bars, bars.copy())
        self.assertNotIn("blocking_error", result)
        stages = {row["stage"]: row for row in result["stages"]}
        eligible = stages["eligible_after_threshold_prefix"]["rows"]
        selected = stages["regime_selected"]["rows"]
        self.assertEqual(eligible - selected, result["regime_rejected_rows"])
        self.assertEqual(selected - stages["direction_labeled_rows"]["rows"],
                         result["target_counts"]["neutral_direction_rows_removed"] +
                         result["target_counts"]["invalid_forward_return_rows"])
        direction_total = sum(stages[name]["rows"] for name in (
            "direction_train", "direction_calibration", "direction_final_holdout"))
        self.assertEqual(direction_total, stages["direction_labeled_rows"]["rows"])
        folds = result["walk_forward"]["folds"]
        self.assertEqual(result["walk_forward"]["total_scored_rows"],
                         sum((fold["test_before_nonoverlap"]["rows"]+3)//4 for fold in folds))
        self.assertGreater(len(result["feature_cleanup"]), 0)

    def test_removed_bars_do_not_extend_elapsed_time_horizon(self):
        bars = self.bars()
        # Removing one out of every twelve bars keeps valid data but makes
        # four-row horizons longer than 60 minutes in the actual pipeline.
        bars = bars.iloc[np.arange(len(bars)) % 12 != 0]
        with contextlib.redirect_stdout(io.StringIO()):
            result = audit_rows(bars, bars.copy())
        self.assertEqual(result["horizon_duration"]["longer_than_nominal"], 0)
        self.assertEqual(result["horizon_duration"]["median_minutes"], 60)
        self.assertGreater(result["horizon_duration"]["legacy_row_shift_longer_than_nominal"], 0)
        self.assertEqual(result["target_counts"]["label_definition_disagreements"], 0)
        self.assertFalse(result["regime_threshold_timing"]["fit_reaches_calibration"])
        self.assertFalse(result["regime_threshold_timing"]["fit_reaches_first_oof_test"])


if __name__ == "__main__":
    unittest.main()
