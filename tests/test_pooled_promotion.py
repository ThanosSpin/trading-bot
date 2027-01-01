"""Frozen model reconstruction, rollback, feature parity and regular-only use."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import joblib
import numpy as np
import pandas as pd

from predictive_model import model_xgb, model_monitor
from predictive_model.pooled_runtime import (
    CONTRACT,
    feature_context,
    fetch_history,
    predict_pooled,
)
from predictive_model.session_approval import session_inference_eligibility
from tests import test_intraday_row_audit, test_pooled_holdout, test_pooled_models
from train_model.pooled_research_data import prepare_symbol
from train_model import promote_pooled_holdout as promotion


def long_fixture(mode="intraday"):
    frames = []
    # Preserve the existing deterministic fixture but give the holdout enough
    # independent sessions/samples/trades to exercise real passing assessments.
    for i in range(5):
        frame = ORIGINAL_FIXTURE(mode)
        shift = (
            pd.Timedelta(days=440 * i)
            if mode == "daily"
            else pd.Timedelta(hours=440 * i)
        )
        frame["timestamp"] += shift
        frame["label_end"] += shift
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


ORIGINAL_FIXTURE = test_pooled_models.fixture


class FrozenPromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        with patch.object(test_pooled_models, "fixture", side_effect=long_fixture):
            bundle, _, cls.panel_path, cls.report_path = test_pooled_holdout.files(
                cls.directory.name
            )
        with contextlib.redirect_stdout(io.StringIO()):
            status = test_pooled_holdout.holdout.run(cls.panel_path, cls.report_path)
        if status:
            raise AssertionError("Numerical holdout fixture failed")
        cls.now = bundle["panels"]["intraday"].label_end.max() + pd.Timedelta(days=1)
        cls.items = promotion.verify_inputs(cls.panel_path, cls.report_path, cls.now)
        cls.built = [promotion.reconstruct(item, cls.now) for item in cls.items]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_exact_reconstruction_schema_dates_and_hard_session_permissions(self):
        self.assertEqual(
            [(a["symbol"], a["mode"]) for a, _ in self.built],
            [("ABBV", "intraday_mom"), ("SPY", "intraday_mr")],
        )
        for artifact, example in self.built:
            self.assertEqual(artifact["feature_contract"], CONTRACT)
            self.assertTrue(session_inference_eligibility(artifact, "regular")[0])
            self.assertLess(artifact["pooled_promotion"]["replay_max_error"], 1e-10)
            self.assertEqual(artifact["target_horizon"], "60min")
            self.assertEqual(artifact["target_min_move"], 0.001)
            self.assertEqual(artifact["model_family"], "catboost")
            self.assertEqual(artifact["target_contract_version"], 3)
            self.assertNotEqual(artifact["trained_at"], self.now.isoformat())
            self.assertEqual(artifact["training_data_through"], artifact["trained_at"])
            from datetime import datetime

            frozen_now = self.now.to_pydatetime()

            class Clock(datetime):
                @classmethod
                def now(cls, tz=None):
                    return frozen_now

            with patch.object(model_xgb, "datetime", Clock):
                self.assertLess(model_xgb._artifact_age_days(artifact, "regular"), 7)
            altered = dict(artifact)
            altered["champion_revalidation"] = {
                "version": 1,
                "scopes": {
                    "premarket": {"accepted": True, "samples": 500, "sessions": 20},
                    "after_hours": {"accepted": True, "samples": 500, "sessions": 20},
                },
            }
            for session in ("premarket", "after_hours"):
                self.assertFalse(session_inference_eligibility(altered, session)[0])
            np.testing.assert_allclose(
                artifact["model"].predict_proba(example).sum(axis=1), 1
            )

    def test_reject_stale_holdout_and_wrong_snapshot(self):
        with self.assertRaisesRegex(ValueError, "seven days"):
            promotion.verify_inputs(
                self.panel_path, self.report_path, self.now + pd.Timedelta(days=8)
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "different.joblib"
            joblib.dump({"wrong": "snapshot"}, path)
            with self.assertRaisesRegex(ValueError, "changed"):
                promotion.verify_inputs(path, self.report_path, self.now)

    def test_install_backup_and_reload_both_named_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for artifact, _ in self.built:
                joblib.dump(
                    {"old": artifact["symbol"]},
                    root / f"{artifact['symbol']}_{artifact['mode']}_xgb.pkl",
                )
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = promotion.install(self.built, root, self.now)
            self.assertEqual(len(manifest["models"]), 2)
            for entry in manifest["models"]:
                self.assertEqual(
                    promotion.digest(entry["previous"]), entry["previous_sha256"]
                )
                self.assertEqual(
                    promotion.digest(entry["target"]), entry["installed_sha256"]
                )
                self.assertEqual(
                    joblib.load(entry["target"])["allowed_sessions"], ["regular"]
                )
                self.assertIn("old", joblib.load(entry["previous"]))

    def test_install_failure_rolls_back_first_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for artifact, _ in self.built:
                path = root / f"{artifact['symbol']}_{artifact['mode']}_xgb.pkl"
                joblib.dump({"old": artifact["symbol"]}, path)
                paths.append(path)
            hashes = [promotion.digest(path) for path in paths]
            original = Path.replace

            def fail_second(path, target):
                if path.name.startswith("SPY_") and ".pooled_stage_" in str(
                    path.parent
                ):
                    raise OSError("simulated second-install failure")
                return original(path, target)

            with patch.object(Path, "replace", new=fail_second), self.assertRaises(
                OSError
            ):
                promotion.install(self.built, root, self.now)
            self.assertEqual(hashes, [promotion.digest(path) for path in paths])


class PooledRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.bars = test_intraday_row_audit.IntradayRowAuditTests.bars()
        day = self.bars.index[-1].tz_convert("America/New_York").normalize()
        self.now = day + pd.Timedelta(hours=12, minutes=5)
        features, columns = prepare_symbol(
            "SPY", "intraday", self.bars, self.bars, self.bars
        )
        self.prepared = features
        self.artifact = dict(
            feature_contract=CONTRACT,
            symbol="SPY",
            mode="intraday_mr",
            features=columns,
            allowed_sessions=["regular"],
            sector_symbol="SPY",
            pooled_regime_thresholds={"regular": {"momentum": 1e9, "volatility": 1e9}},
            threshold_optimization={"eligible": True},
            decision_threshold=0.55,
        )

    def test_live_feature_values_match_research_and_ignore_uncompleted_bars(self):
        context = feature_context(
            self.artifact, self.bars, self.bars, self.bars, self.now
        )
        row = self.prepared.loc[
            self.prepared.timestamp.eq(context["available_at"]),
            self.artifact["features"],
        ]
        np.testing.assert_allclose(
            row.to_numpy(), context["features"].to_numpy(), rtol=0, atol=0
        )
        self.assertLessEqual(context["available_at"], self.now)
        changed = self.bars.copy()
        future = changed.index + pd.Timedelta(minutes=15) > self.now
        changed.loc[future, ["Open", "High", "Low", "Close"]] *= 2
        same = feature_context(self.artifact, changed, changed, changed, self.now)
        pd.testing.assert_frame_equal(context["features"], same["features"])

    def test_wrong_regime_stale_and_missing_reference_fail_closed(self):
        for kind in ("regime", "stale", "reference"):
            artifact = dict(self.artifact)
            asset, reference = self.bars, self.bars
            if kind == "regime":
                artifact["mode"] = "intraday_mom"
            elif kind == "stale":
                asset = asset.loc[asset.index < self.now - pd.Timedelta(hours=2)]
            else:
                reference = reference.iloc[:10]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                feature_context(artifact, asset, reference, reference, self.now)

    def test_legacy_retrain_and_revalidation_cannot_replace_or_relabel_pooled_model(
        self,
    ):
        from predictive_model.session_approval import compatible_promotion_decision
        from train_model.revalidate_intraday_champions import revalidate_artifact

        self.assertFalse(compatible_promotion_decision({}, self.artifact)["accepted"])
        with patch(
            "predictive_model.model_evaluation.promotion_decision",
            return_value={"accepted": True},
        ) as check:
            self.assertTrue(compatible_promotion_decision({}, {})["accepted"])
            check.assert_called_once()
        with self.assertRaisesRegex(ValueError, "matching SIP/sector"):
            revalidate_artifact(
                "SPY", "intraday_mr", self.artifact, self.bars, self.bars
            )

    def test_extended_hours_never_fetches_even_with_later_revalidation(self):
        api = MagicMock()
        after = self.now.normalize() + pd.Timedelta(hours=18)
        with self.assertRaisesRegex(ValueError, "regular-hours"):
            predict_pooled(
                self.artifact, "SPY", now=after, api=api, cache_dir="/unused"
            )
        api.get_bars_iter.assert_not_called()

    def test_sip_history_cache_uses_adjusted_data_and_refreshes_next_slot(self):
        api = MagicMock()

        class Bar:
            def __init__(self, t):
                self.t = t
                self.o = self.h = self.l = self.c = 100
                self.v = 1000

        api.get_bars_iter.side_effect = lambda *a, **kw: iter(
            [Bar(self.now.floor("15min") - pd.Timedelta(minutes=15))]
        )
        with tempfile.TemporaryDirectory() as directory:
            fetch_history("SPY", self.now, directory, api)
            fetch_history("SPY", self.now, directory, api)
            self.assertEqual(api.get_bars_iter.call_count, 1)
            args = api.get_bars_iter.call_args.kwargs
            self.assertEqual(args["feed"], "sip")
            self.assertEqual(args["adjustment"], "all")
            fetch_history("SPY", self.now + pd.Timedelta(minutes=15), directory, api)
            self.assertEqual(api.get_bars_iter.call_count, 2)

    def test_horizon_cannot_cross_regular_close_and_outcome_uses_exact_sip_bar(self):
        from predictive_model.pooled_runtime import outcome_close

        late = self.now.normalize() + pd.Timedelta(hours=15, minutes=20)
        with self.assertRaisesRegex(ValueError, "leave regular"):
            feature_context(self.artifact, self.bars, self.bars, self.bars, late)
        prediction = self.now.floor("15min")
        endpoint = prediction + pd.Timedelta(minutes=60)
        with patch(
            "predictive_model.pooled_runtime.fetch_history", return_value=self.bars
        ):
            price = outcome_close(
                "SPY", prediction, now=endpoint, api=MagicMock(), cache_dir="/unused"
            )
            self.assertEqual(
                price,
                float(self.bars.loc[endpoint - pd.Timedelta(minutes=15), "Close"]),
            )
            missing = self.bars.drop(endpoint - pd.Timedelta(minutes=15))
        with patch(
            "predictive_model.pooled_runtime.fetch_history", return_value=missing
        ):
            self.assertIsNone(
                outcome_close(
                    "SPY",
                    prediction,
                    now=endpoint,
                    api=MagicMock(),
                    cache_dir="/unused",
                )
            )

    def test_actual_signal_path_uses_pooled_probability_when_legacy_history_is_missing(
        self,
    ):
        now = pd.Timestamp.now(tz="UTC")
        model = dict(self.artifact, trained_at=now.isoformat())
        prediction = dict(
            final_prob=0.6,
            decision_threshold=0.55,
            model_type="binary",
            target_horizon="60min",
            feature_close_price=100,
            pooled_context=dict(
                regime="mr",
                bar_time=now.isoformat(),
                bar_age_minutes=15,
                history_rows=1000,
            ),
        )

        def load(symbol, mode):
            return model if mode == "intraday_mr" else None

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    model_xgb, "get_market_session", return_value="market_hours"
                )
            )
            stack.enter_context(patch.object(model_xgb, "load_model", side_effect=load))
            stack.enter_context(
                patch.object(model_xgb, "fetch_vix_level", return_value=15)
            )
            stack.enter_context(
                patch.object(model_xgb, "fetch_historical_data", return_value=None)
            )
            stack.enter_context(
                patch.object(model_xgb, "fetch_intraday_history", return_value=None)
            )
            stack.enter_context(
                patch.object(model_xgb, "fetch_latest_price", return_value=100)
            )
            stack.enter_context(patch.object(model_xgb, "log_prediction"))
            pooled = stack.enter_context(
                patch(
                    "predictive_model.pooled_runtime.predict_pooled",
                    return_value=prediction,
                )
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result = model_xgb.compute_signals("SPY")
            pooled.assert_called_once()
            self.assertEqual(result["intraday_model_used"], "intraday_mr")
            self.assertEqual(result["intraday_prob"], 0.6)
            self.assertEqual(result["final_prob"], 0.6)
            self.assertEqual(result["intraday_regime_source"], CONTRACT)
            self.assertTrue(result["allow_intraday"])

    def test_pooled_outcome_uses_strict_cost_event_without_changing_legacy_labels(self):
        import outcome_tracker

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions_SPY.csv"
            pd.DataFrame(
                [
                    dict(
                        timestamp="2023-01-03T15:00:00Z",
                        symbol="SPY",
                        mode="intraday_mr",
                        predicted_prob=0.6,
                        price=100,
                        target_horizon="60min",
                        target_min_move=0.001,
                        target_contract_version=version,
                    )
                    for version in (3, 2)
                ]
            ).to_csv(path, index=False)
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    patch.object(outcome_tracker, "LOGS_DIR", directory)
                )
                pooled = stack.enter_context(
                    patch(
                        "predictive_model.pooled_runtime.outcome_close",
                        return_value=100.1,
                    )
                )
                legacy = stack.enter_context(
                    patch.object(
                        outcome_tracker,
                        "get_intraday_horizon_close",
                        return_value=100.1,
                    )
                )
                stack.enter_context(
                    patch.object(
                        outcome_tracker, "calculate_return", return_value=0.001
                    )
                )
                stack.enter_context(
                    patch.object(
                        outcome_tracker, "upsert_resolved_outcomes", return_value=0
                    )
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        outcome_tracker.update_outcomes_for_symbol("SPY"), 2
                    )
                pooled.assert_called_once()
                legacy.assert_called_once()
            self.assertEqual(pd.read_csv(path).actual_outcome.tolist(), [0, 1])

    def test_prediction_logging_uses_bar_time_price_and_deduplicates_polling(self):
        context = feature_context(
            self.artifact, self.bars, self.bars, self.bars, self.now
        )
        details = dict(
            feature_contract=CONTRACT,
            feature_available_at=context["available_at"].isoformat(),
            feature_close_price=100,
            model_type="binary",
            target_horizon="60min",
            target_min_move=0.001,
            target_contract_version=3,
        )
        with tempfile.TemporaryDirectory() as directory, patch.object(
            model_monitor, "_prediction_logs_dir", return_value=directory
        ):
            model_monitor.log_prediction("SPY", "intraday_mr", 0.6, 999, details)
            model_monitor.log_prediction("SPY", "intraday_mr", 0.6, 999, details)
            rows = pd.read_csv(Path(directory) / "predictions_SPY.csv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows.price.iloc[0], 100)
            self.assertEqual(
                pd.Timestamp(rows.timestamp.iloc[0]), context["available_at"]
            )


if __name__ == "__main__":
    unittest.main()
