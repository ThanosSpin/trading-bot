"""Monthly pooled selection, frozen holdout testing and SIP/sector revalidation."""

import argparse
import copy
import fcntl
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from predictive_model.pooled_runtime import CONTRACT, DAILY_CONTRACT
from train_model.compare_model_families import FAMILIES
from train_model.pooled_cache import refresh, save_pickle
from train_model.pooled_model_evaluation import evaluate_pooled, regime_thresholds
from train_model.pooled_research_data import BROAD_SYMBOLS, EVALUATION_SYMBOLS
from train_model.monthly_pooled_core import (
    POLICY,
    development_plan,
    selection_rank,
    fit_group,
    freeze_symbol,
    predictor_id,
    comparison,
    activate_confirmation,
    development_evaluation,
    validation_policy,
)
from train_model.revalidate_pooled import hydrate_baseline, revalidate
from train_model.promote_pooled_holdout import install
from train_model.test_pooled_holdout import digest, write_json

MODES = ("daily", "intraday_mr", "intraday_mom")


def pipeline_signature():
    """Freeze the scoring/feature implementation as well as model weights."""
    from importlib.metadata import version

    root = Path(__file__).resolve().parents[1]
    sources = (
        "train_model/monthly_pooled.py",
        "train_model/monthly_pooled_core.py",
        "train_model/pooled_model_evaluation.py",
        "train_model/pooled_research_data.py",
        "train_model/research_universe.py",
        "train_model/test_pooled_holdout.py",
        "predictive_model/model_evaluation.py",
        "predictive_model/pooled_calendar.py",
        "predictive_model/pooled_assessment.py",
    )
    return {
        "sources": {name: digest(root / name) for name in sources},
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "catboost",
                "pandas-market-calendars",
            )
        },
    }


def active_path(root, symbol, mode):
    return Path(root) / f"{symbol}_{mode}_xgb.pkl"


def metadata_save(path, updated, expected, end):
    root = path.parent
    with (root / "pooled_promotion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if digest(path) != expected:
            raise ValueError(
                "Active artifact changed during revalidation; leaving current file"
            )
        backup = (
            root
            / "revalidation_backups"
            / f'pooled_{end.strftime("%Y%m%dT%H%M%SZ")}_{pd.Timestamp.now().value}'
        )
        backup.mkdir(parents=True, exist_ok=False)
        shutil.copy2(path, backup / path.name)
        temporary = path.with_suffix(".pooled_validation.tmp")
        joblib.dump(updated, temporary)
        temporary.replace(path)


def revalidate_active(bundle, model_dir, end, bootstrap_benchmark=None, apply=False):
    reports = []
    for symbol in EVALUATION_SYMBOLS:
        for mode in MODES:
            path = active_path(model_dir, symbol, mode)
            if not path.exists():
                continue
            artifact = joblib.load(path)
            if artifact.get("feature_contract") not in (CONTRACT, DAILY_CONTRACT):
                continue
            before = digest(path)
            try:
                hydrated = hydrate_baseline(artifact, bootstrap_benchmark)
                panel = bundle["panels"]["daily" if mode == "daily" else "intraday"]
                updated, result = revalidate(hydrated, panel, end)
                if apply:
                    metadata_save(path, updated, before, end)
                result["metadata_saved"] = apply
            except Exception as exc:
                result = dict(
                    symbol=symbol,
                    mode=mode,
                    error=f"{type(exc).__name__}: {exc}",
                    accepted=False,
                )
            reports.append(result)
            print(
                f"[MONTHLY POOLED REVALIDATION] {symbol}/{mode}: {result}", flush=True
            )
    return reports


def make_campaign(
    bundle,
    root,
    model_dir,
    end,
    families,
    bootstrap_benchmark,
    now,
    validation_mode="future",
):
    manifest_path = root / "campaign.json"
    manifest = dict(
        version=1,
        cutoff=str(end),
        created_at=str(now),
        policy=validation_policy(validation_mode),
        model_dir=str(Path(model_dir).resolve()),
        families=list(families),
        modes=list(MODES),
        panel_sha256=digest(root / "panel.joblib"),
        package_versions={},
        pipeline_signature=pipeline_signature(),
        candidates={},
    )
    from importlib.metadata import version

    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "catboost"):
        manifest["package_versions"][name] = version(name)
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        for field in (
            "cutoff",
            "model_dir",
            "policy",
            "families",
            "modes",
            "panel_sha256",
            "package_versions",
            "pipeline_signature",
        ):
            if saved[field] != manifest[field]:
                raise ValueError(f"Campaign is frozen; {field} changed")
        manifest = saved
        if manifest.get("selection_completed"):
            return manifest
    elif validation_mode == "future" and now > end + pd.Timedelta(days=2):
        raise ValueError(
            "Cannot create a backdated monthly campaign; use current month at its start"
        )
    else:
        write_json(manifest_path, manifest)
    evaluation_errors = []
    evaluations = root / "development"
    evaluations.mkdir(exist_ok=True)
    frozen = root / "frozen"
    frozen.mkdir(exist_ok=True)
    for mode in MODES:
        raw_mode = "daily" if mode == "daily" else "intraday"
        panel = bundle["panels"][raw_mode]
        panel = panel.loc[
            panel.timestamp.ge(end - pd.Timedelta(days=730)) & panel.label_end.lt(end)
        ]
        features = bundle["features"][raw_mode]
        if validation_mode == "historical":
            from train_model.pooled_model_evaluation import calendar_plan

            plan = calendar_plan(panel)
        else:
            plan = development_plan(panel, end)
        training_end = plan["holdout_start"] if validation_mode == "historical" else end
        choices = {symbol: [] for symbol in EVALUATION_SYMBOLS}
        mode_failed = False
        for cohort, symbols in (
            ("five", EVALUATION_SYMBOLS),
            ("broader", BROAD_SYMBOLS),
        ):
            for family in families:
                key = f"{mode}__{cohort}__{family}"
                path = evaluations / f"{key}.json"
                result = json.loads(path.read_text()) if path.exists() else {}
                if not result or "error" in result:
                    try:
                        result = development_evaluation(
                            panel, features, mode, symbols, family, plan
                        )
                    except Exception as exc:
                        result = {"error": f"{type(exc).__name__}: {exc}"}
                    write_json(path, result)
                if "error" in result:
                    evaluation_errors.append(key)
                    mode_failed = True
                    print(
                        f"[MONTHLY POOLED DEVELOPMENT ERROR] {key}: {result['error']}",
                        flush=True,
                    )
                    continue
                for symbol, item in result["per_symbol"].items():
                    assessment = item["assessment"]
                    allowed = (
                        assessment["accepted"]
                        if mode == "daily"
                        else assessment["scopes"]["regular"]["accepted"]
                    )
                    if allowed:
                        choices[symbol].append(
                            (selection_rank(item, mode), key, result)
                        )
                print(f"[MONTHLY POOLED DEVELOPMENT] {key}: evaluated", flush=True)
        if mode_failed:
            continue  # Do not freeze a winner from a partially failed family search.
        groups = {}
        for symbol, candidates in choices.items():
            target = f"{symbol}__{mode}"
            if target in manifest["candidates"]:
                continue
            if not candidates:
                manifest["candidates"][target] = {"status": "no_eligible_challenger"}
                write_json(manifest_path, manifest)
                continue
            rank, key, source = max(candidates, key=lambda value: (value[0], value[1]))
            try:
                if key not in groups:
                    groups[key] = fit_group(
                        panel, features, mode, source, plan, training_end
                    )
                artifact = freeze_symbol(
                    groups[key], features, mode, source, symbol, training_end
                )
                artifact["monthly_selection"]["policy"] = validation_policy(
                    validation_mode
                )
                artifact["monthly_selection"]["campaign_cutoff"] = str(end)
                if validation_mode == "historical":
                    artifact["monthly_selection"]["confirmation_end"] = str(end)
                candidate_path = frozen / f"{target}.joblib"
                save_pickle(candidate_path, artifact)
                incumbent = active_path(model_dir, symbol, mode)
                champion_path = None
                champion_id = None
                if incumbent.exists():
                    champion = joblib.load(incumbent)
                    if champion.get("feature_contract") in (CONTRACT, DAILY_CONTRACT):
                        champion = hydrate_baseline(champion, bootstrap_benchmark)
                    champion_path = frozen / f"{target}__incumbent.joblib"
                    save_pickle(champion_path, champion)
                    champion_id = predictor_id(champion)
                manifest["candidates"][target] = dict(
                    status="pending",
                    selected=key,
                    rank=list(rank),
                    candidate=str(candidate_path.resolve()),
                    candidate_sha256=digest(candidate_path),
                    incumbent=str(champion_path.resolve()) if champion_path else None,
                    incumbent_sha256=digest(champion_path) if champion_path else None,
                    incumbent_predictor_id=champion_id,
                    confirmation_start=artifact["monthly_selection"][
                        "confirmation_start"
                    ],
                    confirmation_end=artifact["monthly_selection"]["confirmation_end"],
                )
                print(
                    f"[MONTHLY POOLED SELECTED] {target}: {key}; confirmation_end={artifact['monthly_selection']['confirmation_end']}",
                    flush=True,
                )
            except Exception as exc:
                manifest["candidates"][target] = {
                    "status": "final_fit_rejected",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                print(f"[MONTHLY POOLED KEPT] {target}: {exc}", flush=True)
            write_json(manifest_path, manifest)
    manifest["selection_completed"] = not evaluation_errors
    manifest["development_errors"] = evaluation_errors
    write_json(manifest_path, manifest)
    return manifest


def confirm_campaigns(
    bundle, campaigns_dir, model_dir, end, apply=False, bootstrap_benchmark=None
):
    results = []
    for manifest_path in sorted(Path(campaigns_dir).glob("*/campaign.json")):
        manifest = json.loads(manifest_path.read_text())
        if manifest["model_dir"] != str(Path(model_dir).resolve()):
            raise ValueError("Campaign belongs to a different model directory")
        if manifest["policy"] != validation_policy(
            manifest["policy"]["validation_mode"]
        ):
            raise ValueError("Frozen campaign policy differs; manual review required")
        for target, entry in manifest["candidates"].items():
            if (
                entry["status"] != "pending"
                or pd.Timestamp(entry["confirmation_end"]) > end
            ):
                continue
            if manifest.get("pipeline_signature") != pipeline_signature():
                raise ValueError(
                    "Frozen campaign implementation changed; manual review required"
                )
            candidate_path = Path(entry["candidate"])
            if digest(candidate_path) != entry["candidate_sha256"]:
                raise ValueError("Frozen candidate changed")
            artifact = joblib.load(candidate_path)
            champ = None
            if entry["incumbent"]:
                if digest(entry["incumbent"]) != entry["incumbent_sha256"]:
                    raise ValueError("Frozen incumbent changed")
                champ = joblib.load(entry["incumbent"])
            mode = artifact["mode"]
            panel = bundle["panels"]["daily" if mode == "daily" else "intraday"]
            result_path = manifest_path.parent / f"confirmation_{target}.json"
            confirmation_panel = manifest_path.parent / f"confirmation_{target}.joblib"
            if confirmation_panel.exists():
                if entry.get("confirmation_panel_sha256") != digest(confirmation_panel):
                    raise ValueError("Frozen confirmation observations changed")
                panel = joblib.load(confirmation_panel)
            else:
                panel = panel.loc[
                    panel.symbol.eq(artifact["symbol"])
                    & panel.timestamp.ge(pd.Timestamp(entry["confirmation_start"]))
                    & panel.label_end.lt(pd.Timestamp(entry["confirmation_end"]))
                ].copy()
                save_pickle(confirmation_panel, panel)
                entry["confirmation_panel_sha256"] = digest(confirmation_panel)
                write_json(manifest_path, manifest)
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            if not result or "error" in result:
                try:
                    result = comparison(
                        artifact,
                        champ,
                        panel,
                        pd.Timestamp(entry["confirmation_start"]),
                        pd.Timestamp(entry["confirmation_end"]),
                    )
                except Exception as exc:
                    result = {
                        "accepted": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "reasons": [str(exc)],
                    }
                write_json(result_path, result)
            result = copy.deepcopy(result)
            result.update(
                target=target,
                campaign=manifest["cutoff"],
                installed=False,
                evidence_type=manifest["policy"]["evidence_type"],
                independent_new_confirmation=manifest["policy"]["validation_mode"]
                == "future",
            )
            current = active_path(model_dir, artifact["symbol"], mode)
            current_sha = digest(current) if current.exists() else None
            current_id = None
            if current.exists():
                current_artifact = joblib.load(current)
                if current_artifact.get("feature_contract") in (
                    CONTRACT,
                    DAILY_CONTRACT,
                ):
                    current_artifact = hydrate_baseline(
                        current_artifact, bootstrap_benchmark
                    )
                current_id = predictor_id(current_artifact)
            if current_id != entry["incumbent_predictor_id"]:
                result["accepted"] = False
                result["reasons"] = [
                    "Active incumbent changed since the campaign froze; keep current model"
                ]
            if result["accepted"]:
                through = pd.Timestamp(result["validation_data_through"])
                if (end - through).total_seconds() / 86400 > 7:
                    result["accepted"] = False
                    result["reasons"] = [
                        "Confirmation evidence is older than seven days; keep current model"
                    ]
            if result["accepted"] and apply:
                active, example = activate_confirmation(artifact, panel, result, end)
                install(
                    [(active, example)],
                    model_dir,
                    end,
                    expected_active_files={current.name: current_sha},
                )
                result["installed"] = True
                entry["status"] = "promoted"
            elif not result["accepted"] and "error" not in result:
                entry["status"] = "confirmation_rejected"
            else:
                entry["status"] = (
                    "pending"  # A later apply may use this fixed result, never refit it.
                )
            results.append(result)
            write_json(manifest_path, manifest)
            print(f"[MONTHLY POOLED CONFIRMATION] {target}: {result}", flush=True)
    return results


def run(
    cache_dir,
    campaigns_dir,
    model_dir,
    end,
    seed_raw_dir=None,
    bootstrap_benchmark=None,
    families=FAMILIES,
    apply=False,
    revalidate_only=False,
    now=None,
    validation_mode="future",
):
    end = pd.Timestamp(end)
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if (
        end.tzinfo is None
        or end > now
        or (not revalidate_only and (end.day != 1 or end != end.normalize()))
    ):
        raise ValueError(
            "Selection cutoff must be a nonfuture UTC first-of-month midnight"
        )
    cache_dir, campaigns_dir, model_dir = map(
        Path, (cache_dir, campaigns_dir, model_dir)
    )
    campaigns_dir.mkdir(parents=True, exist_ok=True)
    if not families or set(families) - set(FAMILIES):
        raise ValueError("Unknown/empty pooled family list")
    if (
        not revalidate_only
        and validation_mode == "future"
        and not (campaigns_dir / end.strftime("%Y%m") / "campaign.json").exists()
        and now > end + pd.Timedelta(days=2)
    ):
        raise ValueError(
            "New campaign must begin within two days of its monthly cutoff"
        )
    with (campaigns_dir / "monthly.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings_path = campaigns_dir / "settings.json"
        if settings_path.exists():
            settings = json.loads(settings_path.read_text())
            bootstrap_benchmark = bootstrap_benchmark or settings.get(
                "bootstrap_benchmark"
            )
        elif bootstrap_benchmark:
            write_json(
                settings_path,
                dict(bootstrap_benchmark=str(Path(bootstrap_benchmark).resolve())),
            )
        campaign = campaigns_dir / end.strftime("%Y%m")
        snapshot = campaign / "panel.joblib"
        if snapshot.exists() and not revalidate_only:
            bundle = joblib.load(snapshot)
        else:
            bundle = refresh(cache_dir, end, seed_raw_dir=seed_raw_dir)
            if not revalidate_only:
                campaign.mkdir(exist_ok=True)
                save_pickle(snapshot, bundle)
        report = dict(
            as_of=str(end),
            policy=validation_policy(validation_mode),
            revalidation=revalidate_active(
                bundle, model_dir, end, bootstrap_benchmark, apply
            ),
        )
        if not revalidate_only:
            report["confirmation"] = confirm_campaigns(
                bundle, campaigns_dir, model_dir, end, apply, bootstrap_benchmark
            )
            report["selection"] = make_campaign(
                bundle,
                campaign,
                model_dir,
                end,
                tuple(families),
                bootstrap_benchmark,
                now,
                validation_mode,
            )
            if validation_mode == "historical":
                report["confirmation"].extend(
                    confirm_campaigns(
                        bundle,
                        campaigns_dir,
                        model_dir,
                        end,
                        apply,
                        bootstrap_benchmark,
                    )
                )
        report_path = campaigns_dir / f'monthly_{end.strftime("%Y%m%dT%H%M%SZ")}.json'
        write_json(report_path, report)
        print(f"[MONTHLY POOLED REPORT] {report_path.resolve()}", flush=True)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--campaigns-dir", type=Path)
    parser.add_argument("--seed-raw-dir", type=Path)
    parser.add_argument("--bootstrap-benchmark", type=Path)
    parser.add_argument("--as-of")
    parser.add_argument(
        "--families", nargs="+", choices=FAMILIES, default=list(FAMILIES)
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--revalidate-only", action="store_true")
    parser.add_argument(
        "--validation-mode", choices=["future", "historical"], default="historical"
    )
    args = parser.parse_args(argv)
    from config import MODEL_DIR

    root = Path(MODEL_DIR).parent
    now = pd.Timestamp(datetime.now(timezone.utc))
    end = (
        pd.Timestamp(args.as_of)
        if args.as_of
        else (
            now.normalize() if args.revalidate_only else now.normalize().replace(day=1)
        )
    )
    report = run(
        args.cache_dir or root / "data_cache/pooled_monthly",
        args.campaigns_dir
        or root / "logs/monthly_pooled" / Path(MODEL_DIR).name / args.validation_mode,
        MODEL_DIR,
        end,
        args.seed_raw_dir,
        args.bootstrap_benchmark,
        args.families,
        args.apply,
        args.revalidate_only,
        now,
        args.validation_mode,
    )
    errors = any(item.get("error") for item in report.get("revalidation", []))
    errors = errors or any(item.get("error") for item in report.get("confirmation", []))
    errors = errors or bool(report.get("selection", {}).get("development_errors"))
    return int(errors)


if __name__ == "__main__":
    raise SystemExit(main())
