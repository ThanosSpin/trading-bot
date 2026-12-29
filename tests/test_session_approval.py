import unittest
from predictive_model.session_approval import session_inference_eligibility


class SessionInferenceTests(unittest.TestCase):
    def test_partial_approval_blocks_other_sessions(self):
        artifact = {"promotion_evaluation": {
            "session_approval_version": 1,
            "scopes": {"regular": {"accepted": True},
                       "premarket": {"accepted": False}},
        }}
        self.assertTrue(session_inference_eligibility(artifact, "regular")[0])
        self.assertFalse(session_inference_eligibility(artifact, "premarket")[0])
        self.assertFalse(session_inference_eligibility(artifact, "after_hours")[0])

    def test_legacy_policy_is_preserved(self):
        self.assertTrue(session_inference_eligibility({}, "regular")[0])


class PerformanceSuspensionTests(unittest.TestCase):
    @staticmethod
    def scope(accepted=False, samples=120):
        from datetime import datetime, timezone
        return {"accepted": accepted, "samples": samples, "sessions": 12,
                "brier_score": .29 if not accepted else .20, "baseline_brier": .25,
                "roc_auc": .55, "trading": {"net_return": -.02 if not accepted else .02,
                    "profit_factor": .5 if not accepted else 1.5, "max_drawdown": -.05},
                "validation_data_through": datetime.now(timezone.utc).isoformat(),
                "data_age_days": 1,
                "reasons": [] if accepted else ["cost-aware net return is not positive"]}

    def test_supported_failure_suspends_only_affected_session(self):
        artifact = {"champion_revalidation": {"version": 1, "scopes": {
            "regular": self.scope(), "premarket": self.scope(True)}}}
        self.assertFalse(session_inference_eligibility(artifact, "regular")[0])
        self.assertTrue(session_inference_eligibility(artifact, "premarket")[0])

    def test_91_samples_do_not_trigger_automatic_suspension(self):
        from predictive_model.session_approval import validation_status
        scope = self.scope(samples=91)
        self.assertEqual(validation_status(scope), "insufficient_evidence")
        artifact = {"champion_revalidation": {"version": 1, "scopes": {"regular": scope}}}
        self.assertTrue(session_inference_eligibility(artifact, "regular")[0])

    def test_insufficient_evidence_preserves_suspension_until_pass(self):
        from predictive_model.session_approval import merge_validation_scope
        failed = merge_validation_scope({}, self.scope())
        insufficient = merge_validation_scope(failed, self.scope(samples=91))
        self.assertTrue(insufficient["performance_suspended"])
        passed = merge_validation_scope(insufficient, self.scope(True))
        self.assertFalse(passed["performance_suspended"])
        artifact = {"champion_revalidation": {"version": 1, "scopes": {"regular": passed}}}
        self.assertTrue(session_inference_eligibility(artifact, "regular")[0])

    def test_data_staleness_alone_does_not_suspend(self):
        from predictive_model.session_approval import validation_status
        scope = self.scope()
        scope.update(data_age_days=10, reasons=["latest validation data is older than 7 days"])
        self.assertEqual(validation_status(scope), "insufficient_evidence")

    def test_pass_can_enable_previously_unapproved_session(self):
        artifact = {"promotion_evaluation": {"session_approval_version": 1, "scopes": {
                    "regular": {"accepted": False}}},
                    "champion_revalidation": {"version": 1, "scopes": {
                    "regular": self.scope(True)}}}
        self.assertTrue(session_inference_eligibility(artifact, "regular")[0])


if __name__ == "__main__":
    unittest.main()
