import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from predictive_model.model_evaluation import evaluate_walk_forward, walk_forward_splits
from predictive_model.target_contract import intraday_forward_returns
from train_model.research_history import COMPACT_FEATURES
from train_model.research_universe import (
    UNIVERSE_FEATURES,
    build_features,
    rebuild_dataset,
)
from train_model.compare_intraday_universe import main, load_raw_sources


def fixture():
    from tests.test_intraday_row_audit import IntradayRowAuditTests

    bars = IntradayRowAuditTests.bars()
    bars.attrs["data_source"] = "alpaca_sip_15m_extended_hours"
    returns = intraday_forward_returns(bars["Close"], 60).dropna().iloc[::4]
    returns = returns.iloc[: int(len(returns) * 0.8)]
    index = returns.index
    y = returns.gt(0.002).astype(int)
    move = returns.abs().ge(0.002).astype(int)
    inputs = dict(
        X=pd.DataFrame(
            {
                name: np.sin(np.arange(len(index)) / (i + 1))
                for i, name in enumerate(COMPACT_FEATURES)
            },
            index=index,
        ),
        y=y,
        training_target=y.astype(float).where(move.eq(1)),
        movement_target=move,
        forward_returns=returns,
        model_params={
            "n_estimators": 5,
            "max_depth": 2,
            "n_jobs": 1,
            "eval_metric": "logloss",
            "random_state": 42,
        },
        mode="intraday_mom",
        n_splits=3,
        gap_bars=4,
        cost_bps=10.0,
        max_features=12,
        holding_period_bars=4,
    )
    folds = walk_forward_splits(len(index), n_splits=3, gap_bars=4)
    for fold in folds:
        fold.update(
            train_end_timestamp=str(index[fold["train_end"] - 1]),
            test_start_timestamp=str(index[fold["test_start"]]),
            test_end_timestamp=str(index[fold["test_end"] - 1]),
        )
    return bars, inputs, folds


class IntradayUniverseTests(unittest.TestCase):
    def test_features_are_causal_under_appended_and_perturbed_future_bars(self):
        bars, _, _ = fixture()
        cutoff = bars.index[1000]
        prefix = bars.loc[:cutoff]
        short, _ = build_features(prefix, prefix, prefix)
        changed = bars.copy()
        changed.loc[changed.index > cutoff, ["Open", "High", "Low", "Close"]] *= 2
        changed.loc[changed.index > cutoff, "Volume"] *= 5
        full, _ = build_features(changed, changed, changed)
        pd.testing.assert_frame_equal(short, full.loc[short.index])

    def test_sector_features_never_backfill_missing_current_bar(self):
        bars, _, _ = fixture()
        missing = bars.index[1000]
        sector = bars.drop(index=missing)
        features, _ = build_features(bars, bars, sector)
        self.assertTrue(pd.isna(features.loc[missing, "relative_xlv_60m"]))
        self.assertTrue(pd.isna(features.loc[missing, "relative_xlv_session"]))
        self.assertEqual(list(features), list(UNIVERSE_FEATURES))

    def test_all_eligible_rows_are_retained_without_regime_filter(self):
        bars, reference, folds = fixture()
        inputs, coverage = rebuild_dataset(bars, bars, bars, reference, folds)
        cutoff = reference["X"].index.max()
        expected = intraday_forward_returns(
            bars.loc[: cutoff + pd.Timedelta(hours=1), "Close"], 60
        ).dropna()
        expected = expected.loc[expected.index <= cutoff]
        pd.testing.assert_index_equal(inputs["X"].index, expected.index)
        self.assertGreater(len(inputs["X"]), len(reference["X"]) * 3)
        self.assertFalse(coverage["regime_filter_applied"])
        self.assertTrue(inputs["training_target"].notna().all())
        self.assertTrue(inputs["movement_target"].eq(1).all())
        pd.testing.assert_series_equal(
            inputs["y"], inputs["forward_returns"].gt(0.001).astype(int)
        )

    def test_reserved_future_cannot_change_rebuilt_features_or_labels(self):
        bars, reference, folds = fixture()
        original, _ = rebuild_dataset(bars, bars, bars, reference, folds)
        changed = bars.copy()
        future = changed.index > reference["X"].index.max() + pd.Timedelta(hours=1)
        changed.loc[future, ["Open", "High", "Low", "Close"]] *= 100
        changed.loc[future, "Volume"] *= 10
        result, _ = rebuild_dataset(changed, changed, changed, reference, folds)
        pd.testing.assert_frame_equal(original["X"], result["X"])
        pd.testing.assert_series_equal(
            original["forward_returns"], result["forward_returns"]
        )

    def test_probability_calibration_and_threshold_selection_are_disjoint(self):
        bars, reference, folds = fixture()
        inputs, _ = rebuild_dataset(bars, bars, bars, reference, folds)
        inputs["model_params"]["n_estimators"] = 5
        result = evaluate_walk_forward(
            **inputs,
            estimator_family="logistic",
            calibration_fraction=0.3,
            calibration_min_rows=60
        )
        self.assertTrue(result["fixed_calendar_folds"])
        self.assertTrue(result["separate_threshold_selection"])
        for fold in result["folds"]:
            end = pd.Timestamp(fold["probability_calibration_end_timestamp"])
            start = pd.Timestamp(fold["threshold_selection_start_timestamp"])
            self.assertGreaterEqual(start - end, pd.Timedelta(hours=1))
            self.assertGreaterEqual(fold["probability_calibration_rows_all"], 20)
            self.assertGreaterEqual(fold["threshold_calibration_samples"], 1)
        times = pd.to_datetime(
            [row["timestamp"] for row in result["predictions"]], utc=True
        )
        self.assertTrue(
            (pd.Series(times).diff().dropna() >= pd.Timedelta(hours=1)).all()
        )

    def test_invalid_fixed_folds_are_rejected(self):
        bars, reference, folds = fixture()
        inputs, _ = rebuild_dataset(bars, bars, bars, reference, folds)
        inputs["folds_override"][1]["test_start"] = inputs["folds_override"][0][
            "test_start"
        ]
        with self.assertRaisesRegex(ValueError, "fixed research folds"):
            evaluate_walk_forward(**inputs)

    def test_cli_rebuild_and_matrix_are_offline_and_do_not_install_models(self):
        bars, reference, folds = fixture()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "source.joblib"
            raw = directory / "raw.joblib"
            sector = directory / "sector.joblib"
            ref = directory / "reference.json"
            joblib.dump(
                dict(
                    reference,
                    dataset_contract_version=2,
                    symbol="ABBV",
                    regime_config={},
                ),
                source,
            )
            joblib.dump(
                {
                    "symbol": "ABBV",
                    "bars": bars,
                    "benchmark": bars,
                    "history_request": {"source": "alpaca", "feed": "sip"},
                },
                raw,
            )
            joblib.dump(bars, sector)
            ref.write_text(
                json.dumps(
                    {
                        "dataset": str(source),
                        "raw_snapshot": str(raw),
                        "candidates": {"xgboost": {"evaluation": {"folds": folds}}},
                    }
                )
            )
            original = raw.read_bytes()
            output = directory / "output"
            with patch.object(
                socket.socket,
                "connect",
                side_effect=AssertionError("Network forbidden"),
            ), patch.object(
                sys,
                "argv",
                [
                    "comparison",
                    "--reference-report",
                    str(ref),
                    "--sector-snapshot",
                    str(sector),
                    "--output-dir",
                    str(output),
                ],
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(raw.read_bytes(), original)
            report = json.loads(next(output.glob("*.json")).read_text())
            self.assertEqual(len(report["candidates"]), 6)
            self.assertTrue(
                all("evaluation" in row for row in report["candidates"].values())
            )
            self.assertEqual(report["deployment"], "research_only")
            self.assertTrue(Path(report["dataset"]).exists())
            self.assertFalse(list(directory.rglob("*.pkl")))

    def test_sector_fetch_uses_original_feed_and_only_historical_range(self):
        bars, reference, folds = fixture()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "source.joblib"
            raw = directory / "raw.joblib"
            ref = directory / "reference.json"
            joblib.dump(
                dict(
                    reference,
                    dataset_contract_version=2,
                    symbol="ABBV",
                    regime_config={},
                ),
                source,
            )
            joblib.dump(
                {
                    "symbol": "ABBV",
                    "bars": bars,
                    "benchmark": bars,
                    "history_request": {"feed": "sip"},
                },
                raw,
            )
            ref.write_text(
                json.dumps(
                    {
                        "dataset": str(source),
                        "raw_snapshot": str(raw),
                        "candidates": {"xgboost": {"evaluation": {"folds": folds}}},
                    }
                )
            )
            with patch(
                "train_model.compare_intraday_universe.fetch_alpaca_research_history",
                return_value=bars,
            ) as fetch:
                loaded = load_raw_sources(ref)
            self.assertEqual(fetch.call_args.args[0], "XLV")
            self.assertEqual(fetch.call_args.kwargs["feed"], "sip")
            self.assertEqual(
                fetch.call_args.kwargs["end"],
                reference["X"].index.max() + pd.Timedelta(minutes=15),
            )
            self.assertTrue(loaded[-1]["sector_downloaded"])
