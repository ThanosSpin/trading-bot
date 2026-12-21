import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from predictive_model.model_xgb import (
    _artifact_age_days,
    _artifact_has_validated_extended_scope,
)
from train_model.revalidate_intraday_champions import (
    apply_data_freshness_gate,
    evaluate_scope,
    _saved_regime_thresholds,
)
from train_model.retrain_stale_intraday import champion_revalidation_due


class ChampionRevalidationTests(unittest.TestCase):
    def test_old_champion_is_revalidated_before_hard_expiry_and_retried_weekly(self):
        now = datetime(2026, 12, 20, tzinfo=timezone.utc)
        artifact = {"trained_at": "2026-10-01T00:00:00+00:00"}

        due, _ = champion_revalidation_due(artifact, now)
        self.assertTrue(due)

        artifact["champion_revalidation"] = {
            "checked_at": (now - pd.Timedelta(days=2)).isoformat()
        }
        due, reason = champion_revalidation_due(artifact, now)
        self.assertFalse(due)
        self.assertIn("last check", reason)

        artifact["champion_revalidation"]["checked_at"] = (
            now - pd.Timedelta(days=8)
        ).isoformat()
        due, _ = champion_revalidation_due(artifact, now)
        self.assertTrue(due)

    def test_legacy_extended_regime_uses_same_fallback_as_live_router(self):
        config = {"momentum_threshold": 0.01, "volatility_threshold": 0.02}

        self.assertEqual(_saved_regime_thresholds(config, extended=True), (0.01, 0.02))

    def test_extended_regime_uses_saved_extended_thresholds_when_present(self):
        config = {
            "momentum_threshold": 0.01,
            "volatility_threshold": 0.02,
            "extended_momentum_threshold": 0.03,
            "extended_volatility_threshold": 0.04,
        }

        self.assertEqual(_saved_regime_thresholds(config, extended=True), (0.03, 0.04))

    def test_passing_scope_refreshes_only_that_scope_age(self):
        recent = datetime.now(timezone.utc).isoformat()
        artifact = {
            "trained_at": "2026-01-01T00:00:00+00:00",
            "champion_revalidation": {
                "version": 1,
                "scopes": {
                    "regular": {
                        "accepted": True,
                        "validation_data_through": recent,
                    }
                },
            },
        }

        self.assertLess(_artifact_age_days(artifact, "regular"), 1.0)
        self.assertGreater(_artifact_age_days(artifact, "after_hours"), 300.0)

    def test_extended_scope_requires_training_or_passing_revalidation(self):
        artifact = {
            "extended_hours_trained": False,
            "champion_revalidation": {
                "version": 1,
                "scopes": {
                    "premarket": {
                        "accepted": True,
                        "validation_data_through": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    },
                    "after_hours": {
                        "accepted": False,
                        "validation_data_through": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    },
                },
            },
        }

        self.assertTrue(_artifact_has_validated_extended_scope(artifact, "premarket"))
        self.assertFalse(_artifact_has_validated_extended_scope(artifact, "after_hours"))

    def test_scope_acceptance_requires_multiple_sessions_and_positive_net_result(self):
        labels = np.tile([0, 1], 60)
        probabilities = np.where(labels == 1, 0.9, 0.1)
        returns = np.where(labels == 1, 0.01, -0.01)
        dates = np.repeat(
            [f"2026-11-{day:02d}" for day in range(1, 13)], 10
        )

        result = evaluate_scope(
            labels,
            probabilities,
            returns,
            dates,
            threshold=0.55,
            cost_bps=10.0,
        )

        self.assertTrue(result["accepted"], result["reasons"])
        self.assertEqual(result["samples"], 120)
        self.assertEqual(result["sessions"], 12)

    def test_scope_rejects_insufficient_recent_sample_even_with_good_scores(self):
        labels = np.tile([0, 1], 20)
        probabilities = np.where(labels == 1, 0.9, 0.1)
        returns = np.where(labels == 1, 0.01, -0.01)
        dates = np.repeat([f"2026-11-{day:02d}" for day in range(1, 5)], 10)

        result = evaluate_scope(
            labels,
            probabilities,
            returns,
            dates,
            threshold=0.55,
            cost_bps=10.0,
        )

        self.assertFalse(result["accepted"])
        self.assertTrue(any("samples" in reason or "sessions" in reason for reason in result["reasons"]))

    def test_scope_rejects_old_validation_data(self):
        result = {"accepted": True, "reasons": []}
        old = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=8)

        result = apply_data_freshness_gate(result, old)

        self.assertFalse(result["accepted"])
        self.assertTrue(any("older than" in reason for reason in result["reasons"]))


if __name__ == "__main__":
    unittest.main()
