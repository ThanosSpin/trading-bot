"""Cross-symbol leakage, matched evaluation keys, holdout and raw-bar causality."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from train_model.compare_model_families import FAMILIES
from train_model.compare_pooled_models import prediction_keys, run_matrix
from train_model.pooled_model_evaluation import (
    calendar_plan,
    evaluate_pooled,
    make_windows,
    regime_thresholds,
    select_regime,
    validate_panel,
)
from train_model.pooled_research_data import (
    BROAD_SYMBOLS,
    EVALUATION_SYMBOLS,
    SECTORS,
    prepare_symbol,
)


def fixture(mode="intraday"):
    dates = pd.date_range(
        "2023-01-03T14:30Z", periods=440, freq="D" if mode == "daily" else "h"
    )
    frames = []
    for i, symbol in enumerate(BROAD_SYMBOLS):
        target = ((np.arange(len(dates)) // 4 + i) % 2).astype(int)
        frames.append(
            pd.DataFrame(
                dict(
                    timestamp=dates,
                    symbol=symbol,
                    signal=target.astype(float),
                    noise=np.sin(np.arange(len(dates))),
                    actual=target,
                    forward_return=np.where(target, 0.01, -0.01),
                    label_end=(
                        dates + pd.Timedelta(days=1)
                        if mode == "daily"
                        else dates + pd.Timedelta(minutes=60)
                    ),
                    session="daily" if mode == "daily" else "regular",
                    regime_momentum=(np.arange(len(dates)) % 10) / 10,
                    regime_volatility=(np.arange(len(dates)) % 7) / 10,
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


PARAMS = dict(
    n_estimators=5, max_depth=2, n_jobs=1, eval_metric="logloss", random_state=42
)


class PooledModelTests(unittest.TestCase):
    def test_exact_agreed_universe(self):
        self.assertEqual(len(BROAD_SYMBOLS), 40)
        self.assertEqual(len(set(BROAD_SYMBOLS)), 40)
        self.assertEqual(BROAD_SYMBOLS[:5], EVALUATION_SYMBOLS)
        self.assertEqual(set(SECTORS), set(BROAD_SYMBOLS))

    def test_windows_purge_future_endpoints_for_every_symbol(self):
        panel = fixture()
        plan = calendar_plan(panel, n_splits=3)
        for fold in plan["folds"]:
            fit, cal, threshold, test = make_windows(panel, fold, BROAD_SYMBOLS)
            self.assertEqual(set(fit.symbol), set(BROAD_SYMBOLS))
            for rows in (cal, threshold, test):
                self.assertEqual(set(rows.symbol), set(EVALUATION_SYMBOLS))
            for rows, edge in (
                (fit, fold["calibration_start"]),
                (cal, fold["threshold_start"]),
                (threshold, fold["test_start"]),
                (test, fold["test_end"]),
            ):
                self.assertTrue(rows.label_end.lt(edge).all())
            self.assertTrue(test.label_end.lt(plan["holdout_start"]).all())
            # Exact-boundary endpoints are purged, even for an extra symbol.
            poisoned = fit.iloc[[-1]].copy()
            poisoned["label_end"] = fold["calibration_start"]
            altered = panel.copy()
            idx = altered.index[
                (altered.symbol == poisoned.symbol.iloc[0])
                & (altered.timestamp == poisoned.timestamp.iloc[0])
            ][0]
            altered.loc[idx, "label_end"] = poisoned.label_end.iloc[0]
            purged = make_windows(altered, fold, BROAD_SYMBOLS)[0]
            self.assertFalse(
                (
                    (purged.symbol == poisoned.symbol.iloc[0])
                    & (purged.timestamp == poisoned.timestamp.iloc[0])
                ).any()
            )

    def test_future_and_extra_symbols_cannot_change_calendar_or_routing(self):
        panel = fixture()
        plan = calendar_plan(panel, n_splits=3)
        original = regime_thresholds(panel, plan)
        panel.loc[~panel.symbol.isin(EVALUATION_SYMBOLS), "regime_momentum"] = 1e9
        panel.loc[panel.timestamp.ge(plan["routing_end"]), "regime_volatility"] = 1e8
        self.assertEqual(original, regime_thresholds(panel, plan))
        self.assertEqual(plan, calendar_plan(panel, n_splits=3))
        daily = select_regime(panel, "daily", {})
        self.assertEqual(len(panel), len(daily))

    def test_both_pools_and_all_families_predict_identical_five_symbol_rows(self):
        panel = fixture()
        plan = calendar_plan(panel, n_splits=3)
        expected = None
        for cohort in (EVALUATION_SYMBOLS, BROAD_SYMBOLS):
            for family in FAMILIES:
                with self.subTest(cohort=len(cohort), family=family):
                    result = evaluate_pooled(
                        panel,
                        ["signal", "noise"],
                        "intraday_mom",
                        cohort,
                        family,
                        plan,
                        params=PARAMS,
                    )
                    keys = prediction_keys(result)
                    if expected is None:
                        expected = keys
                    self.assertEqual(expected, keys)
                    self.assertEqual(set(result["per_symbol"]), set(EVALUATION_SYMBOLS))
                    self.assertFalse(result["portfolio_simulation"])
                    for item in result["per_symbol"].values():
                        probabilities = [
                            r["probability"] for r in item["evaluation"]["predictions"]
                        ]
                        self.assertTrue(np.isfinite(probabilities).all())
                    for fold in result["folds"]:
                        self.assertEqual(set(fold["fit_symbols"]), set(cohort))
                        self.assertLess(
                            pd.Timestamp(fold["fit_label_end_max"]),
                            fold["calibration_start"],
                        )

    def test_daily_and_mr_numerical_evaluation(self):
        for mode, raw in (("daily", "daily"), ("intraday_mr", "intraday")):
            panel = fixture(raw)
            result = evaluate_pooled(
                panel,
                ["signal", "noise"],
                mode,
                EVALUATION_SYMBOLS,
                "ridge",
                calendar_plan(panel, 3),
                params=PARAMS,
            )
            self.assertEqual(len(result["per_symbol"]), 5)
            self.assertTrue(prediction_keys(result))

    def test_full_24_candidate_matrix_writes_matched_research_reports(self):
        bundle = dict(
            dataset_contract_version=4,
            panels={"daily": fixture("daily"), "intraday": fixture()},
            features={"daily": ["signal", "noise"], "intraday": ["signal", "noise"]},
            training_symbols=BROAD_SYMBOLS,
            evaluation_symbols=EVALUATION_SYMBOLS,
            cost_bps=10.0,
        )

        def quick(*args, **kwargs):
            return evaluate_pooled(*args, **kwargs, params=PARAMS)

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "train_model.compare_pooled_models.evaluate_pooled", side_effect=quick
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    status = run_matrix(
                        bundle,
                        FAMILIES,
                        ["daily", "intraday_mr", "intraday_mom"],
                        Path(directory),
                        3,
                    )
            self.assertEqual(status, 0)
            report = json.loads((Path(directory) / "benchmark.json").read_text())
            self.assertEqual(len(report["candidates"]), 24)
            for path in report["candidates"].values():
                item = json.loads(Path(path).read_text())
                self.assertNotIn("error", item)
                self.assertEqual(set(item["per_symbol"]), set(EVALUATION_SYMBOLS))
            self.assertEqual(report["deployment"], "research_only")

    def test_intraday_features_and_targets_use_completed_exact_horizons(self):
        from tests import test_intraday_row_audit

        bars = test_intraday_row_audit.IntradayRowAuditTests.bars()
        original, features = prepare_symbol("NVDA", "intraday", bars, bars, bars)
        self.assertTrue(len(original) > 100)
        self.assertTrue(
            (original.label_end - original.timestamp).eq(pd.Timedelta(minutes=60)).all()
        )
        close = bars.Close
        starts = pd.DatetimeIndex(original.timestamp) - pd.Timedelta(minutes=15)
        ends = starts + pd.Timedelta(minutes=60)
        np.testing.assert_allclose(
            original.forward_return,
            close.reindex(ends).to_numpy() / close.reindex(starts).to_numpy() - 1,
        )
        changed = bars.copy()
        boundary = changed.index[-100]
        changed.loc[boundary:, "Close"] *= 1.1
        changed.loc[boundary:, "High"] *= 1.1
        newer, _ = prepare_symbol("NVDA", "intraday", changed, bars, bars)
        before = original.timestamp.lt(boundary)
        pd.testing.assert_frame_equal(
            original.loc[before, features],
            newer.loc[newer.timestamp.lt(boundary), features],
        )

    def test_invalid_panel_is_rejected(self):
        panel = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_panel(
                pd.concat([panel, panel.iloc[:1]]), ["signal", "noise"], BROAD_SYMBOLS
            )
        with self.assertRaisesRegex(ValueError, "timezone"):
            altered = panel.copy()
            altered["timestamp"] = altered.timestamp.dt.tz_localize(None)
            validate_panel(altered, ["signal", "noise"], BROAD_SYMBOLS)
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_panel(
                panel.loc[panel.symbol.ne("KO")], ["signal", "noise"], BROAD_SYMBOLS
            )

    def test_matrix_records_errors_and_keeps_default_cost(self):
        panel = fixture("daily")
        bundle = dict(
            dataset_contract_version=4,
            panels={"daily": panel},
            features={"daily": ["signal", "noise"]},
            training_symbols=BROAD_SYMBOLS,
            evaluation_symbols=EVALUATION_SYMBOLS,
            cost_bps=10.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "train_model.compare_pooled_models.evaluate_pooled",
                side_effect=ImportError("missing dependency"),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    status = run_matrix(
                        bundle, ["catboost"], ["daily"], Path(directory), 3
                    )
            self.assertEqual(status, 1)
            report = json.loads((Path(directory) / "benchmark.json").read_text())
            self.assertEqual(report["final_holdout"], "reserved_unscored")
            self.assertEqual(report["cost_bps"], 10.0)
            self.assertEqual(len(report["candidates"]), 2)
            self.assertIn(
                "ImportError",
                json.loads(
                    (Path(directory) / "daily__five__catboost.json").read_text()
                )["error"],
            )

    def test_daily_features_are_causal_and_forecast_is_available_at_close(self):
        index = pd.bdate_range("2023-01-02", periods=110, tz="America/New_York")
        close = 100 + np.arange(len(index)) * 0.2 + np.sin(np.arange(len(index)))
        bars = pd.DataFrame(
            dict(
                Open=close - 0.1,
                High=close + 0.3,
                Low=close - 0.3,
                Close=close,
                Volume=1000 + np.arange(len(index)),
            ),
            index=index,
        )
        original, features = prepare_symbol("NVDA", "daily", bars, bars, bars)
        changed = bars.copy()
        changed.loc[changed.index[-5] :, "Close"] += 10
        changed.loc[changed.index[-5] :, "High"] += 10
        newer, _ = prepare_symbol("NVDA", "daily", changed, bars, bars)
        cutoff = original.timestamp.iloc[-10]
        pd.testing.assert_frame_equal(
            original.loc[original.timestamp.le(cutoff), features],
            newer.loc[newer.timestamp.le(cutoff), features],
        )
        self.assertTrue(
            original.timestamp.dt.tz_convert("America/New_York").dt.hour.eq(16).all()
        )
        self.assertTrue(original.label_end.gt(original.timestamp).all())


if __name__ == "__main__":
    unittest.main()
