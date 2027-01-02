"""Incremental parity, frozen campaigns, future confirmation and revalidation."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import joblib
import numpy as np
import pandas as pd

from predictive_model import pooled_calendar as fast
from predictive_model import time_features as original
from predictive_model.target_contract import intraday_forward_returns
from predictive_model.pooled_runtime import CONTRACT, DAILY_CONTRACT
from train_model import pooled_cache as cache
from train_model import monthly_pooled as monthly
from train_model.monthly_pooled_core import (
    POLICY,
    predictor_id,
    development_plan,
    development_evaluation,
    comparison,
    activate_confirmation,
)
from train_model.revalidate_pooled import revalidate, hydrate_baseline
from train_model.pooled_model_evaluation import evaluate_pooled, score
from train_model.pooled_research_data import (
    BROAD_SYMBOLS,
    EVALUATION_SYMBOLS,
    prepare_symbol,
)
from train_model.test_pooled_holdout import digest, write_json
from tests import test_intraday_row_audit, test_pooled_models


class ConstantModel:
    def __init__(self, probability=0.5):
        self.probability = probability

    def predict_proba(self, X):
        p = np.full(len(X), self.probability)
        return np.column_stack([1 - p, p])


def simple_artifact(symbol="ABBV", mode="intraday_mom", prob=0.5):
    return dict(
        model=ConstantModel(prob),
        features=["signal", "noise"],
        symbol=symbol,
        mode=mode,
        feature_contract=DAILY_CONTRACT if mode == "daily" else CONTRACT,
        decision_threshold=0.55,
        baseline_probability=0.5,
        threshold_optimization={"eligible": True},
        target_horizon="next_trading_session" if mode == "daily" else "60min",
        target_min_move=0.001,
        pooled_regime_thresholds=(
            {} if mode == "daily" else {"regular": {"momentum": 0, "volatility": 0}}
        ),
        validated_through="2025-12-31T21:00:00Z",
        trained_at="2025-01-01T00:00Z",
        threshold_selection_data_through="2025-12-31T21:00:00Z",
        allowed_sessions=["regular"],
        promotion_evaluation={
            "session_approval_version": 1,
            "scopes": {"regular": {"accepted": True}},
        },
    )


def panel_fixture(mode, start="2024-01-02", days=500):
    dates = pd.bdate_range(start, periods=days, tz="America/New_York")
    if mode == "daily":
        times = dates + pd.Timedelta(hours=16)
        endpoints = times + pd.offsets.BDay(1)
    else:
        times = pd.DatetimeIndex(
            [day + pd.Timedelta(hours=hour) for day in dates for hour in range(10, 16)]
        )
        endpoints = times + pd.Timedelta(minutes=60)
    frames = []
    for i, symbol in enumerate(BROAD_SYMBOLS):
        target = ((np.arange(len(times)) // 4 + i) % 2).astype(int)
        frames.append(
            pd.DataFrame(
                dict(
                    timestamp=times,
                    symbol=symbol,
                    signal=target.astype(float),
                    noise=np.sin(np.arange(len(times))),
                    actual=target,
                    forward_return=np.where(target, 0.01, -0.01),
                    label_end=endpoints,
                    session="daily" if mode == "daily" else "regular",
                    regime_momentum=(np.arange(len(times)) % 10) / 10,
                    regime_volatility=(np.arange(len(times)) % 7) / 10,
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


class CalendarCacheTests(unittest.TestCase):
    def test_bulk_calendar_matches_holidays_early_closes_and_DST(self):
        indexes = [
            pd.date_range(
                day + " 03:00", day + " 20:30", freq="15min", tz="America/New_York"
            )
            for day in (
                "2025-07-03",
                "2025-07-04",
                "2025-11-03",
                "2025-11-27",
                "2025-11-28",
                "2026-03-09",
            )
        ]
        index = indexes[0].append(indexes[1:]).tz_convert("UTC")
        pd.testing.assert_series_equal(
            fast.intraday_session_types(index), original.intraday_session_types(index)
        )
        pd.testing.assert_series_equal(
            fast.intraday_session_keys(index), original.intraday_session_keys(index)
        )

    def test_year_schedules_are_reused_beyond_128_dates(self):
        fast.year_bounds.cache_clear()
        index = pd.bdate_range("2024-12-31", periods=501, tz="UTC") + pd.Timedelta(
            hours=15
        )
        with patch.object(fast.nyse, "schedule", wraps=fast.nyse.schedule) as schedule:
            fast.intraday_session_types(index)
            first = schedule.call_count
            fast.intraday_session_types(index)
            self.assertLessEqual(first, 3)
            self.assertEqual(schedule.call_count, first)

    def test_forward_labels_match_original_exact_elapsed_time(self):
        bars = test_intraday_row_audit.IntradayRowAuditTests.bars()
        pd.testing.assert_series_equal(
            fast.forward_returns(bars.Close, 60),
            intraday_forward_returns(bars.Close, 60),
        )


class IncrementalCacheTests(unittest.TestCase):
    def raw(self):
        intra = test_intraday_row_audit.IntradayRowAuditTests.bars()
        index = pd.bdate_range("2025-08-01", "2026-04-30", tz="America/New_York")
        close = 100 + np.sin(np.arange(len(index))) + np.arange(len(index)) * 0.01
        daily = pd.DataFrame(
            dict(
                Open=close * 0.999,
                High=close * 1.01,
                Low=close * 0.99,
                Close=close,
                Volume=1000 + np.arange(len(index)),
            ),
            index=index,
        )
        return {"daily": daily, "intraday": intra}

    def test_incremental_features_match_full_rebuild_and_reuse_unchanged(self):
        raw = self.raw()
        first = pd.Timestamp("2026-03-31T00:00Z")
        end = pd.Timestamp("2026-04-18T00:00Z")
        with tempfile.TemporaryDirectory() as directory:
            seed = Path(directory) / "seed"
            seed.mkdir()
            write_json(
                seed / "request.json",
                dict(
                    feed="sip",
                    adjustment="all",
                    modes=["daily", "intraday"],
                    start="2025-08-01T00:00Z",
                    end=str(first),
                ),
            )
            for symbol in ("ABBV", "SPY", "XLV"):
                for mode in ("daily", "intraday"):
                    joblib.dump(
                        raw[mode].loc[raw[mode].index <= first],
                        seed / f"{symbol}_{mode}.joblib",
                    )

            def fetch(symbol, mode, start, stop, feed, api):
                return raw[mode].loc[
                    (raw[mode].index >= start) & (raw[mode].index <= stop)
                ]

            with patch.object(cache, "BROAD_SYMBOLS", ("ABBV", "SPY")), patch.object(
                cache, "fetch_bars", side_effect=fetch
            ) as provider:
                with contextlib.redirect_stdout(io.StringIO()):
                    cache.refresh(Path(directory) / "cache", first, seed, MagicMock())
                    provider.assert_not_called()
                    updated = cache.refresh(
                        Path(directory) / "cache", end, api=MagicMock()
                    )
                self.assertEqual(provider.call_count, 6)
                self.assertTrue(
                    all(
                        call.args[2] >= first - pd.Timedelta(days=7)
                        for call in provider.call_args_list
                    )
                )
                for mode in ("daily", "intraday"):
                    bars = raw[mode].loc[raw[mode].index <= end]
                    full, _ = prepare_symbol("ABBV", mode, bars, bars, bars)
                    full = full.loc[full.label_end <= end].reset_index(drop=True)
                    cached = (
                        updated["panels"][mode]
                        .loc[updated["panels"][mode].symbol.eq("ABBV")]
                        .reset_index(drop=True)
                    )
                    pd.testing.assert_frame_equal(
                        cached, full, check_exact=False, rtol=1e-10, atol=1e-12
                    )
                with patch.object(
                    cache,
                    "prepare_symbol",
                    side_effect=AssertionError("Rebuilt unchanged cache"),
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        cache.refresh(Path(directory) / "cache", end, api=MagicMock())
                self.assertEqual(provider.call_count, 6)

    def test_revision_merge_and_warmup_cover_sparse_clock_slots(self):
        raw = self.raw()["intraday"]
        changed = raw.iloc[-10:].copy()
        changed.iloc[0, 0] += 1
        merged, dirty = cache.merge_raw(raw, changed)
        self.assertEqual(dirty, changed.index[0])
        self.assertEqual(merged.loc[dirty, "Open"], changed.iloc[0].Open)
        dirty = raw.index[-200]
        warm = cache.warmup_start([raw, raw, raw], dirty, "intraday")
        self.assertLess(warm, dirty - pd.Timedelta(days=20))


class MonthlySelectionTests(unittest.TestCase):
    def test_new_development_engine_matches_existing_fold_predictions(self):
        panel = test_pooled_models.fixture()
        end = panel.label_end.max() + pd.Timedelta(days=1)
        plan = development_plan(panel, end, n_splits=3)
        new = development_evaluation(
            panel,
            ["signal", "noise"],
            "intraday_mom",
            EVALUATION_SYMBOLS,
            "ridge",
            plan,
        )
        old = evaluate_pooled(
            panel,
            ["signal", "noise"],
            "intraday_mom",
            EVALUATION_SYMBOLS,
            "ridge",
            plan,
        )
        for symbol in EVALUATION_SYMBOLS:
            a = pd.DataFrame(new["per_symbol"][symbol]["evaluation"]["predictions"])
            b = pd.DataFrame(old["per_symbol"][symbol]["evaluation"]["predictions"])
            pd.testing.assert_frame_equal(a, b[a.columns])
            self.assertEqual(
                new["per_symbol"][symbol]["assessment"]["scopes"]["regular"][
                    "accepted"
                ],
                old["per_symbol"][symbol]["assessment"]["scopes"]["regular"][
                    "accepted"
                ],
            )

    def test_predictor_identity_ignores_validation_metadata_not_weights_or_threshold(
        self,
    ):
        artifact = simple_artifact()
        one = predictor_id(artifact)
        artifact["champion_revalidation"] = {"changed": "metadata"}
        self.assertEqual(one, predictor_id(artifact))
        stream = __import__("io").BytesIO()
        joblib.dump(artifact, stream)
        stream.seek(0)
        self.assertEqual(one, predictor_id(joblib.load(stream)))
        artifact["decision_threshold"] = 0.6
        self.assertNotEqual(one, predictor_id(artifact))

    def test_all_families_predictor_identity_is_stable_across_copy_pickle_and_prediction(
        self,
    ):
        from predictive_model.model_evaluation import _fit_estimator
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.frozen import FrozenEstimator
        from tests import test_horizon_accounting

        inputs = test_horizon_accounting.HorizonAccountingTests.inputs()
        X, y = inputs["X"], inputs["y"]
        for family in ("catboost", "ridge", "xgboost", "random_forest"):
            with self.subTest(family=family):
                base = _fit_estimator(
                    family,
                    inputs["model_params"],
                    X.iloc[:160],
                    y.iloc[:160],
                    X.iloc[180:220],
                    y.iloc[180:220],
                )
                model = CalibratedClassifierCV(
                    FrozenEstimator(base), method="sigmoid", ensemble=False, n_jobs=1
                ).fit(X.iloc[180:220], y.iloc[180:220])
                artifact = simple_artifact()
                artifact["model"] = model
                identity = predictor_id(artifact)
                self.assertEqual(identity, predictor_id(copy.deepcopy(artifact)))
                stream = __import__("io").BytesIO()
                joblib.dump(artifact, stream)
                stream.seek(0)
                loaded = joblib.load(stream)
                self.assertEqual(identity, predictor_id(loaded))
                loaded["model"].predict_proba(X.iloc[250:])
                self.assertEqual(identity, predictor_id(loaded))

    def test_confirmation_is_future_only_and_legacy_comparison_is_blocked(self):
        panel = panel_fixture("intraday", start="2026-01-01", days=25)
        end = pd.Timestamp("2026-02-01T00:00Z")
        selected = panel.loc[panel.timestamp < end].copy()

        # A deterministic classifier that reads the signal is a numeric control.
        class SignalModel:
            def predict_proba(self, X):
                p = np.where(X.signal.to_numpy() > 0, 0.9, 0.1)
                return np.column_stack([1 - p, p])

        new = simple_artifact()
        new["model"] = SignalModel()
        old = simple_artifact()
        result = comparison(new, old, selected, pd.Timestamp("2026-01-01T00:00Z"), end)
        self.assertTrue(result["accepted"], result)
        self.assertGreaterEqual(result["matched_samples"], 40)
        old["feature_contract"] = None
        result = comparison(new, old, selected, pd.Timestamp("2026-01-01T00:00Z"), end)
        self.assertFalse(result["accepted"])
        self.assertIn("Incompatible", result["reasons"][0])

    def test_monthly_campaign_freezes_selection_and_confirms_only_after_fixed_endpoint(
        self,
    ):
        bundle = dict(
            panels={
                "daily": panel_fixture("daily"),
                "intraday": panel_fixture("intraday"),
            },
            features={"daily": ["signal", "noise"], "intraday": ["signal", "noise"]},
        )
        end = pd.Timestamp("2026-01-01T00:00Z")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "campaigns" / "202601"
            root.mkdir(parents=True)
            models = Path(directory) / "models"
            models.mkdir()
            joblib.dump(bundle, root / "panel.joblib")
            incumbent = simple_artifact()
            joblib.dump(incumbent, models / "ABBV_intraday_mom_xgb.pkl")
            before = digest(models / "ABBV_intraday_mom_xgb.pkl")
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = monthly.make_campaign(
                    bundle,
                    root,
                    models,
                    end,
                    ("ridge",),
                    None,
                    end + pd.Timedelta(hours=1),
                )
            self.assertTrue(manifest["selection_completed"])
            self.assertEqual(len(manifest["candidates"]), 15)
            entry = manifest["candidates"]["ABBV__intraday_mom"]
            self.assertEqual(entry["status"], "pending")
            self.assertEqual(
                pd.Timestamp(entry["confirmation_end"]),
                pd.Timestamp("2026-02-01T00:00Z"),
            )
            daily = manifest["candidates"]["PLTR__daily"]
            self.assertEqual(
                pd.Timestamp(daily["confirmation_end"]),
                pd.Timestamp("2026-04-01T00:00Z"),
            )
            self.assertEqual(before, digest(models / "ABBV_intraday_mom_xgb.pkl"))
            with patch.object(
                monthly,
                "development_evaluation",
                side_effect=AssertionError("Repeated frozen model search"),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    monthly.make_campaign(
                        bundle,
                        root,
                        models,
                        end,
                        ("ridge",),
                        None,
                        end + pd.Timedelta(days=1),
                    )
            future = dict(
                panels={
                    "intraday": panel_fixture("intraday", "2026-01-01", days=25),
                    "daily": panel_fixture("daily", "2026-01-01", days=70),
                }
            )
            future["panels"]["intraday"]["regime_momentum"] = 1.0
            future["panels"]["intraday"]["regime_volatility"] = 1.0
            with patch.object(
                monthly, "pipeline_signature", return_value={"changed": True}
            ):
                with self.assertRaisesRegex(ValueError, "implementation changed"):
                    monthly.confirm_campaigns(
                        future,
                        root.parent,
                        models,
                        pd.Timestamp("2026-02-01T00:00Z"),
                        True,
                    )
            self.assertEqual(before, digest(models / "ABBV_intraday_mom_xgb.pkl"))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    monthly.confirm_campaigns(
                        future,
                        root.parent,
                        models,
                        pd.Timestamp("2026-01-31T00:00Z"),
                        True,
                    ),
                    [],
                )
                results = monthly.confirm_campaigns(
                    future, root.parent, models, pd.Timestamp("2026-02-01T00:00Z"), True
                )
            self.assertTrue(any(item["installed"] for item in results), results)
            self.assertTrue(
                next(
                    item for item in results if item["target"] == "ABBV__intraday_mom"
                )["installed"]
            )
            active = joblib.load(models / "ABBV_intraday_mom_xgb.pkl")
            self.assertEqual(active["allowed_sessions"], ["regular"])
            self.assertNotEqual(before, digest(models / "ABBV_intraday_mom_xgb.pkl"))
            frozen = joblib.load(entry["candidate"])
            self.assertEqual(predictor_id(active), predictor_id(frozen))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    monthly.confirm_campaigns(
                        future,
                        root.parent,
                        models,
                        pd.Timestamp("2026-02-01T00:00Z"),
                        True,
                    ),
                    [],
                )
            # Daily three-month confirmation has not completed and no daily active file was installed.
            self.assertFalse((models / "PLTR_daily_xgb.pkl").exists())

    def test_historical_mode_uses_reserved_later_rows_and_can_validate_without_future_wait(
        self,
    ):
        bundle = dict(
            panels={
                "daily": panel_fixture("daily", days=522),
                "intraday": panel_fixture("intraday", days=522),
            },
            features={"daily": ["signal", "noise"], "intraday": ["signal", "noise"]},
        )
        end = pd.Timestamp("2026-01-01T00:00Z")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "campaigns" / "202601"
            root.mkdir(parents=True)
            models = Path(directory) / "models"
            models.mkdir()
            joblib.dump(bundle, root / "panel.joblib")
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = monthly.make_campaign(
                    bundle,
                    root,
                    models,
                    end,
                    ("ridge",),
                    None,
                    end + pd.Timedelta(hours=1),
                    "historical",
                )
            entry = manifest["candidates"]["ABBV__intraday_mom"]
            self.assertEqual(entry["status"], "pending")
            model = joblib.load(entry["candidate"])
            start = pd.Timestamp(entry["confirmation_start"])
            self.assertLess(start, end)
            self.assertEqual(pd.Timestamp(entry["confirmation_end"]), end)
            self.assertLess(
                pd.Timestamp(model["threshold_selection_data_through"]), start
            )
            self.assertLess(pd.Timestamp(model["training_data_through"]), start)
            self.assertEqual(
                manifest["policy"]["evidence_type"], "retrospective_rolling"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                results = monthly.confirm_campaigns(
                    bundle, root.parent, models, end, True
                )
            self.assertTrue(any(item["installed"] for item in results), results)
            self.assertTrue(
                all(not item["independent_new_confirmation"] for item in results)
            )
            self.assertTrue(
                all(
                    item["evidence_type"] == "retrospective_rolling" for item in results
                )
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    monthly.confirm_campaigns(bundle, root.parent, models, end, True),
                    [],
                )

    def test_fixed_confirmation_policy_and_backdated_creation_refused_before_fetch(
        self,
    ):
        self.assertEqual(POLICY["intraday_confirmation_months"], 1)
        self.assertEqual(POLICY["daily_confirmation_months"], 3)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            monthly, "refresh"
        ) as refresh:
            with self.assertRaisesRegex(ValueError, "two days"):
                monthly.run(
                    Path(directory) / "cache",
                    Path(directory) / "campaigns",
                    Path(directory) / "models",
                    pd.Timestamp("2026-01-01T00:00Z"),
                    now=pd.Timestamp("2026-01-10T00:00Z"),
                )
            refresh.assert_not_called()


class DailyPooledRuntimeTests(unittest.TestCase):
    def test_completed_daily_features_regular_permission_and_exact_next_session_close(
        self,
    ):
        from predictive_model.pooled_runtime import (
            predict_pooled_daily,
            daily_outcome_close,
        )
        from train_model.pooled_research_data import DAILY_FEATURES

        bars = IncrementalCacheTests().raw()["daily"]
        now = pd.Timestamp("2026-04-30T12:05", tz="America/New_York")
        artifact = simple_artifact(symbol="SPY", mode="daily", prob=0.6)
        artifact["features"] = list(DAILY_FEATURES)
        artifact["sector_symbol"] = "SPY"
        artifact["model_family"] = "ridge"
        with patch(
            "predictive_model.pooled_runtime.fetch_daily_history", return_value=bars
        ):
            prediction = predict_pooled_daily(
                artifact, "SPY", now=now, api=MagicMock(), cache_dir="/unused"
            )
            self.assertEqual(prediction["final_prob"], 0.6)
            self.assertEqual(
                pd.Timestamp(prediction["feature_available_at"]),
                pd.Timestamp("2026-04-29T16:00", tz="America/New_York"),
            )
            price = daily_outcome_close(
                "SPY",
                pd.Timestamp("2026-04-28T16:00", tz="America/New_York"),
                now,
                MagicMock(),
                "/unused",
            )
            self.assertEqual(
                price,
                float(
                    bars.loc[pd.Timestamp("2026-04-29", tz="America/New_York"), "Close"]
                ),
            )
        with patch("predictive_model.pooled_runtime.fetch_daily_history") as fetch:
            with self.assertRaisesRegex(ValueError, "regular-hours"):
                predict_pooled_daily(
                    artifact,
                    "SPY",
                    now=now.normalize() + pd.Timedelta(hours=18),
                    api=MagicMock(),
                    cache_dir="/unused",
                )
            fetch.assert_not_called()


class PooledRevalidationTests(unittest.TestCase):
    def test_insufficient_evidence_preserves_previous_freshness_and_permissions(self):
        artifact = simple_artifact()
        artifact["champion_revalidation"] = {
            "version": 1,
            "scopes": {
                "regular": {
                    "accepted": True,
                    "validation_data_through": "2025-12-31T21:00:00Z",
                    "performance_suspended": False,
                }
            },
        }
        panel = panel_fixture("intraday", "2026-01-01", days=1)
        updated, result = revalidate(artifact, panel, pd.Timestamp("2026-01-03T00:00Z"))
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(
            updated["champion_revalidation"]["scopes"],
            artifact["champion_revalidation"]["scopes"],
        )
        self.assertEqual(updated["trained_at"], artifact["trained_at"])
        self.assertEqual(predictor_id(updated), predictor_id(artifact))

    def test_supported_failure_suspends_without_changing_weights(self):
        artifact = simple_artifact(prob=0.9)
        panel = panel_fixture("intraday", "2026-01-01", days=25)
        # Trades every row; all losses establish a supported performance failure,
        # retaining both label classes to make calibration metrics available.
        panel["forward_return"] = -0.01
        updated, result = revalidate(artifact, panel, pd.Timestamp("2026-02-10T00:00Z"))
        self.assertEqual(result["status"], "failed")
        self.assertTrue(
            updated["champion_revalidation"]["scopes"]["regular"][
                "performance_suspended"
            ]
        )
        self.assertEqual(predictor_id(updated), predictor_id(artifact))

    def test_baseline_requires_verified_original_holdout(self):
        artifact = simple_artifact()
        artifact.pop("baseline_probability")
        with self.assertRaisesRegex(ValueError, "baseline unavailable"):
            hydrate_baseline(artifact)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "reserved_holdout"
            root.mkdir()
            record = dict(symbol="ABBV", predictions=[{"baseline_probability": 0.27}])
            write_json(root / "result.json", record)
            artifact["pooled_promotion"] = {
                "holdout_sha256": digest(root / "result.json")
            }
            updated = hydrate_baseline(artifact, Path(directory) / "benchmark.json")
            self.assertEqual(updated["baseline_probability"], 0.27)


if __name__ == "__main__":
    unittest.main()
