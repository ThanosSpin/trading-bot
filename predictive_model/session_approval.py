"""Inference permissions persisted with a session-approved model artifact."""


def session_inference_eligibility(artifact, session):
    allowed_sessions = (artifact or {}).get("allowed_sessions")
    if allowed_sessions is not None and session not in allowed_sessions:
        return False, "session explicitly disabled for this artifact"
    support = (0, 0) if (artifact or {}).get("feature_contract") == "pooled_compact_daily_v1" else (100, 8)
    validation = (artifact or {}).get("champion_revalidation") or {}
    if validation.get("version") == 1:
        scope = (validation.get("scopes") or {}).get(session) or {}
        if scope.get("performance_suspended") is True:
            return False, "suspended after supported session validation failure"
        if scope.get("accepted") is False and validation_status(scope, *support) == "failed":
            return False, "suspended after supported session validation failure"
    approval = (artifact or {}).get("promotion_evaluation") or {}
    if approval.get("session_approval_version") != 1:
        return True, "legacy artifact uses existing age and validation policy"
    if validation.get("version") == 1:
        recent_scope = (validation.get("scopes") or {}).get(session) or {}
        if recent_scope.get("accepted") is True and validation_status(recent_scope, *support) == "passed":
            from datetime import datetime, timezone, timedelta
            try:
                timestamp = datetime.fromisoformat(
                    str(recent_scope["validation_data_through"]).replace("Z", "+00:00")
                )
                if timestamp.tzinfo is not None and timestamp <= datetime.now(timezone.utc) + timedelta(minutes=15):
                    return True, "session passed later revalidation"
            except (KeyError, ValueError, TypeError):
                pass
    scope = (approval.get("scopes") or {}).get(session)
    if not isinstance(scope, dict) or not scope.get("accepted"):
        return False, "session has not passed promotion"
    return True, "session passed promotion"


def validation_status(scope, minimum_samples=100, minimum_sessions=8):
    """Distinguish a supported performance failure from insufficient evidence."""
    if (scope.get("samples", 0) < minimum_samples
            or scope.get("sessions", 0) < minimum_sessions):
        return "insufficient_evidence"
    # Data staleness and unavailable metrics cannot establish performance failure.
    brier = scope.get("brier_score")
    baseline = scope.get("baseline_brier")
    auc = scope.get("roc_auc")
    trading = scope.get("trading") or {}
    required = (brier, baseline, auc, trading.get("net_return"),
                trading.get("profit_factor"), trading.get("max_drawdown"))
    import math
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in required):
        return "insufficient_evidence"
    age = scope.get("data_age_days")
    if age is not None and (not math.isfinite(age) or age < -0.01 or age > 7):
        return "insufficient_evidence"
    if scope.get("accepted") is True:
        return "passed"
    failure_reasons = (
        "Brier score", "ROC AUC", "cost-aware net return",
        "cost-aware profit factor", "cost-aware drawdown",
    )
    performance_failed = any(
        any(marker in str(reason) for marker in failure_reasons)
        for reason in scope.get("reasons", [])
    )
    return "failed" if performance_failed and scope.get("accepted") is False else "insufficient_evidence"


def merge_validation_scope(previous, current, minimum_samples=100, minimum_sessions=8):
    """A new pass clears suspension. Insufficient evidence preserves it."""
    status = validation_status(current, minimum_samples, minimum_sessions)
    was_suspended = (previous or {}).get("performance_suspended") is True
    if not was_suspended:
        was_suspended = validation_status(previous or {}, minimum_samples,
                                          minimum_sessions) == "failed"
    suspended = status == "failed" or (status == "insufficient_evidence" and was_suspended)
    return dict(current, validation_status=status, performance_suspended=suspended)


def compatible_promotion_decision(candidate, champion):
    """Do not silently replace a new feature contract with a legacy pipeline."""
    contract = (champion or {}).get('feature_contract')
    if contract and (candidate or {}).get('feature_contract') != contract:
        return {'accepted': False, 'kind': 'incompatible_feature_contract',
                'reasons': ['champion uses a different feature contract; compatible explicit promotion required'],
                'candidate': (candidate.get('walk_forward_evaluation') or {}).get('aggregate', {}),
                'champion': None, 'overlap_samples': 0}
    from predictive_model.model_evaluation import promotion_decision
    return promotion_decision(candidate, champion)
