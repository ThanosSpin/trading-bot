"""Revalidate frozen pooled predictors on new SIP/sector rows; never fit weights."""

import copy
import json
from pathlib import Path
import joblib
import pandas as pd
from predictive_model.session_approval import merge_validation_scope
from train_model.monthly_pooled_core import (
    predictions,
    validation_scope,
    CONTRACT,
    DAILY_CONTRACT,
)
from train_model.pooled_model_evaluation import score
from train_model.test_pooled_holdout import assess_holdout, digest, write_json


def hydrate_baseline(artifact, bootstrap_benchmark=None):
    artifact = copy.deepcopy(artifact)
    if artifact.get("baseline_probability") is not None and (
        artifact.get("threshold_selection_data_through") is not None
        or bootstrap_benchmark is None
        or not artifact.get("pooled_promotion")
    ):
        return artifact
    expected = (artifact.get("pooled_promotion") or {}).get("holdout_sha256")
    if not expected or bootstrap_benchmark is None:
        raise ValueError(
            "Frozen training-prevalence baseline unavailable; supply original --bootstrap-benchmark"
        )
    root = Path(bootstrap_benchmark).parent / "reserved_holdout"
    for path in root.glob("*.json"):
        if digest(path) != expected:
            continue
        report = json.loads(path.read_text())
        values = {float(row["baseline_probability"]) for row in report["predictions"]}
        if len(values) != 1 or report["symbol"] != artifact["symbol"]:
            raise ValueError("Original holdout baseline/identity is inconsistent")
        baseline = values.pop()
        if (
            artifact.get("baseline_probability") is not None
            and artifact["baseline_probability"] != baseline
        ):
            raise ValueError("Stored baseline differs from verified holdout")
        artifact["baseline_probability"] = baseline
        if report.get("threshold_label_end_max"):
            artifact["threshold_selection_data_through"] = report[
                "threshold_label_end_max"
            ]
        artifact["baseline_source_sha256"] = expected
        return artifact
    raise ValueError("Original verified holdout baseline record was not found")


def revalidate(artifact, panel, end):
    artifact = copy.deepcopy(artifact)
    mode = artifact["mode"]
    if artifact.get("feature_contract") not in (CONTRACT, DAILY_CONTRACT):
        raise ValueError("Not a pooled SIP/sector artifact")
    previous = ((artifact.get("champion_revalidation") or {}).get("scopes") or {}).get(
        "regular"
    ) or {}
    start = pd.Timestamp(
        artifact.get("pooled_revalidation_supported_through")
        or previous.get("validation_data_through")
        or artifact.get("validated_through")
        or artifact["trained_at"]
    )
    rows = predictions(artifact, panel, start, end)
    result = dict(
        symbol=artifact["symbol"],
        mode=mode,
        start=str(start),
        end=str(end),
        accepted=False,
        status="insufficient_evidence",
        reasons=["No new independently labeled observations"],
    )
    if rows.empty:
        return artifact, result
    metrics = score(rows, 10.0, mode)
    assessment = assess_holdout(
        metrics, rows, mode, "daily" if mode == "daily" else "regular"
    )
    result.update(
        assessment, metrics=metrics, validation_data_through=str(rows.label_end.max())
    )
    artifact["pooled_revalidation_attempt"] = result
    validation = copy.deepcopy(
        artifact.get("champion_revalidation") or {"version": 1, "scopes": {}}
    )
    validation["checked_at"] = str(end)
    if assessment["evidence_sufficient"]:
        scope = validation_scope(artifact, rows, metrics, end)
        scope["accepted"] = assessment["accepted"]
        scope["reasons"] = assessment["reasons"]
        scope["performance_suspended"] = not assessment["accepted"]
        scope["validation_status"] = "passed" if assessment["accepted"] else "failed"
        validation.setdefault("scopes", {})["regular"] = scope
        artifact["pooled_revalidation_supported_through"] = str(rows.label_end.max())
        if assessment["accepted"]:
            artifact["validated_through"] = str(rows.label_end.max())
    # Insufficient evidence leaves the old passing/suspended scope and its data
    # date intact. checked_at alone is never a freshness renewal.
    artifact["champion_revalidation"] = validation
    return artifact, result
