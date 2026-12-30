import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from predictive_model.model_evaluation import nonoverlapping_positions
from train_model.research_history import (
    COMPACT_FEATURES,
    fetch_alpaca_research_history,
    load_research_inputs,
)


class SamplingAndHistoryTests(unittest.TestCase):
    def test_sparse_rows_are_kept_when_hour_apart(self):
        index = pd.to_datetime(
            [
                "2026-12-22T15:00Z",
                "2026-12-22T16:00Z",
                "2026-12-22T18:00Z",
                "2026-12-23T15:00Z",
            ]
        )
        self.assertEqual(nonoverlapping_positions(index, 60).tolist(), [0, 1, 2, 3])

    def test_dense_rows_skip_overlapping_horizons(self):
        index = pd.date_range("2026-12-22T15:00Z", periods=12, freq="15min")
        self.assertEqual(nonoverlapping_positions(index, 60).tolist(), [0, 4, 8])

    def test_irregular_sampling_does_not_overlap(self):
        index = pd.to_datetime(
            [
                "2026-12-22T15:00Z",
                "2026-12-22T15:45Z",
                "2026-12-22T16:05Z",
                "2026-12-22T16:50Z",
                "2026-12-22T17:10Z",
            ]
        )
        positions = nonoverlapping_positions(index, 60)
        self.assertTrue(
            (
                index[positions].to_series().diff().dropna() >= pd.Timedelta(hours=1)
            ).all()
        )
        self.assertEqual(positions.tolist(), [0, 2, 4])

    def test_unsorted_index_is_rejected(self):
        with self.assertRaises(ValueError):
            nonoverlapping_positions(
                pd.to_datetime(["2026-12-22T16:00Z", "2026-12-22T15:00Z"]), 60
            )

    def test_compact_schema_is_fixed_and_unique(self):
        self.assertEqual(len(COMPACT_FEATURES), 12)
        self.assertEqual(len(set(COMPACT_FEATURES)), 12)

    def test_long_history_request_does_not_truncate_to_single_page(self):
        class API:
            def get_bars_iter(self, symbol, timeframe, **kwargs):
                self.kwargs = kwargs
                for time in ("2026-01-02T15:00Z", "2026-12-22T15:00Z"):
                    yield SimpleNamespace(t=time, o=10, h=12, l=9, c=11, v=100)

        api = API()
        bars = fetch_alpaca_research_history(
            "ABBV", 365, api=api, end="2026-12-23T15:00Z"
        )
        self.assertEqual(len(bars), 2)
        self.assertGreater((bars.index[-1] - bars.index[0]).days, 300)
        self.assertEqual(api.kwargs["feed"], "sip")
        self.assertNotIn("limit", api.kwargs)
        self.assertEqual(api.kwargs["adjustment"], "all")

    def test_yahoo_cannot_claim_a_year_of_fifteen_minute_data(self):
        with self.assertRaisesRegex(ValueError, "at most 60 days"):
            load_research_inputs(source="yahoo", days=365)

    def test_provider_errors_are_visible(self):
        api = SimpleNamespace(get_bars_iter=lambda *args, **kwargs: iter(()))
        with self.assertRaisesRegex(ValueError, "no sip history"):
            fetch_alpaca_research_history("ABBV", api=api)
