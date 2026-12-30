import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from predictive_model.features import add_advanced_features
from predictive_model.model_xgb import (
    _build_thresholded_binary_target, _filter_intraday_rows_by_mode,
    _intraday_target_eligibility_mask,
)
from predictive_model.target_contract import meaningful_up
from predictive_model.model_monitor import log_prediction
from tests.test_intraday_row_audit import IntradayRowAuditTests


class IntradayPipelineFixTests(unittest.TestCase):
    def test_valid_flat_candle_is_kept_with_zero_shape_ratios(self):
        bars = IntradayRowAuditTests.bars()
        timestamp = bars.index[100]
        for column in ('Open', 'High', 'Low'):
            bars.loc[timestamp, column] = bars.loc[timestamp, 'Close']
        with contextlib.redirect_stdout(io.StringIO()):
            built = add_advanced_features(bars, mode='intraday')
        self.assertIn(timestamp, built.index)
        self.assertTrue(built.loc[timestamp, ['body_ratio', 'upper_wick_ratio', 'lower_wick_ratio']].eq(0).all())

    def test_malformed_zero_range_candle_is_not_repaired(self):
        bars = IntradayRowAuditTests.bars()
        timestamp = bars.index[100]
        bars.loc[timestamp, ['High', 'Low']] = bars.loc[timestamp, 'Close']
        bars.loc[timestamp, 'Open'] = bars.loc[timestamp, 'Close'] + 1
        with contextlib.redirect_stdout(io.StringIO()):
            built = add_advanced_features(bars, mode='intraday')
        self.assertNotIn(timestamp, built.index)

    @staticmethod
    def gapped():
        index = pd.to_datetime(['2026-12-22T15:00:00Z', '2026-12-22T15:15:00Z',
                                '2026-12-22T15:45:00Z', '2026-12-22T16:00:00Z',
                                '2026-12-22T16:15:00Z', '2026-12-22T16:30:00Z'])
        return pd.DataFrame({'Close': [100., 101., 102., 103., 104., 105.]}, index=index)

    def test_gapped_target_uses_exact_sixty_minute_endpoint(self):
        bars = self.gapped()
        target = _build_thresholded_binary_target(bars, 'intraday_mom', use_two_stage=True)
        self.assertAlmostEqual(target.iloc[0]['forward_return'], .03)
        self.assertTrue(_intraday_target_eligibility_mask(bars, 4)[0])

    def test_missing_endpoint_stays_unlabeled(self):
        bars = self.gapped().drop(pd.Timestamp('2026-12-22T16:00:00Z'))
        target = _build_thresholded_binary_target(bars, 'intraday_mom', use_two_stage=True)
        self.assertTrue(pd.isna(target.iloc[0]['forward_return']))
        self.assertFalse(_intraday_target_eligibility_mask(bars, 4)[0])

    def test_raw_endpoint_survives_missing_feature_row(self):
        raw = self.gapped()
        features = raw.drop(pd.Timestamp('2026-12-22T16:00:00Z'))
        target = _build_thresholded_binary_target(features, 'intraday_mom', use_two_stage=True,
                                                    price_history=raw['Close'])
        self.assertAlmostEqual(target.iloc[0]['forward_return'], .03)

    def test_target_cannot_cross_early_close_boundary(self):
        index = pd.to_datetime(['2026-12-24T17:30:00Z', '2026-12-24T18:30:00Z'])
        frame = pd.DataFrame({'Close': [100., 110.]}, index=index)
        target = _build_thresholded_binary_target(frame, 'intraday_mom', use_two_stage=True)
        self.assertTrue(pd.isna(target.iloc[0]['evaluation_target']))

    def test_positive_event_matches_tracker_contract(self):
        frame = pd.DataFrame({'Close': [100., 100., 100., 100., 100.1, 100.3]})
        target = _build_thresholded_binary_target(frame, 'intraday_mom', use_two_stage=True)
        self.assertEqual(target.iloc[0]['evaluation_target'], 0)
        for _, row in target.dropna(subset=['forward_return']).iterrows():
            self.assertEqual(row['evaluation_target'], int(meaningful_up(row['forward_return'], .002)))

    def test_later_prices_cannot_change_thresholds_or_earlier_selection(self):
        bars = IntradayRowAuditTests.bars()
        modified = bars.copy()
        modified.loc[modified.index[-300:], 'Close'] *= np.linspace(1., 2., 300)
        with contextlib.redirect_stdout(io.StringIO()):
            original, config = _filter_intraday_rows_by_mode(bars, 'intraday_mom')
            changed, other = _filter_intraday_rows_by_mode(modified, 'intraday_mom')
        for key in ('fit_end', 'momentum_threshold', 'volatility_threshold',
                    'extended_momentum_threshold', 'extended_volatility_threshold'):
            self.assertEqual(config[key], other[key])
        self.assertGreater(original.index.min(), pd.Timestamp(config['fit_end']))
        cutoff = modified.index[-300]
        self.assertTrue(original.loc[original.index < cutoff].index.equals(
            changed.loc[changed.index < cutoff].index))

    def test_new_probability_log_scores_joint_event_and_retains_strategy_score(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('predictive_model.model_monitor._prediction_logs_dir', return_value=directory):
                log_prediction('ABBV', 'intraday_mom', .8, 200., {
                    'model_type': 'two_stage', 'target_contract_version': 2,
                    'target_min_move': .002, 'target_horizon': '60min', 'bullish_prob': .56})
            row = pd.read_csv(Path(directory)/'predictions_ABBV.csv').iloc[0]
        self.assertAlmostEqual(row['predicted_prob'], .56)
        self.assertAlmostEqual(row['strategy_probability'], .8)
        self.assertEqual(row['target_contract_version'], 2)

    def test_tracker_does_not_replace_missing_horizon_with_much_later_bar(self):
        import outcome_tracker
        frame = pd.DataFrame({'Close': [110.]}, index=pd.to_datetime(['2026-12-22T17:00:00Z']))
        with patch.object(outcome_tracker, 'fetch_intraday_history', return_value=frame):
            value = outcome_tracker.get_intraday_horizon_close(
                'ABBV', pd.Timestamp('2026-12-22T15:00:00Z'), horizon_minutes=60,
                now_utc=pd.Timestamp('2026-12-22T19:00:00Z'))
        self.assertIsNone(value)

    def test_revalidation_scores_calibration_probability_separately_from_signal(self):
        from train_model.revalidate_intraday_champions import evaluate_scope
        y = np.tile([0, 1], 60)
        scores = np.where(y, .8, .2)
        joint = np.where(y, .7, .1)
        result = evaluate_scope(y, scores, np.where(y, .01, -.01),
            np.repeat(np.arange(12), 10), threshold=.55, cost_bps=10,
            calibration_probabilities=joint)
        self.assertAlmostEqual(result['brier_score'], float(np.mean((joint-y)**2)))
        self.assertAlmostEqual(result['trading']['brier_score'], result['brier_score'])
        self.assertGreater(result['trading']['net_return'], 0)


    def test_benchmark_normalization_does_not_use_later_prices(self):
        from predictive_model.features import add_spy_regime_features
        bars = IntradayRowAuditTests.bars()
        changed = bars.copy()
        changed.loc[changed.index[-200:], 'Close'] *= np.linspace(1., 3., 200)
        with contextlib.redirect_stdout(io.StringIO()):
            original = add_spy_regime_features(bars.copy(), benchmark_df=bars)
            updated = add_spy_regime_features(bars.copy(), benchmark_df=changed)
        pd.testing.assert_series_equal(original['spy_vol_regime'].iloc[:-200],
                                       updated['spy_vol_regime'].iloc[:-200])


    def test_regular_training_does_not_require_extended_prefix_history(self):
        from predictive_model.time_features import intraday_session_types
        bars = IntradayRowAuditTests.bars()
        bars = bars.loc[intraday_session_types(bars.index).eq('regular').to_numpy()]
        with contextlib.redirect_stdout(io.StringIO()):
            selected, config = _filter_intraday_rows_by_mode(bars, 'intraday_mom')
        self.assertFalse(config['extended_thresholds_fitted'])
        self.assertGreater(len(selected), 0)
        self.assertTrue(intraday_session_types(selected.index).eq('regular').all())

    def test_frozen_regime_cannot_admit_extended_scope_without_fitted_thresholds(self):
        from train_model.revalidate_intraday_champions import _apply_saved_regime
        from predictive_model.time_features import intraday_session_types
        bars = IntradayRowAuditTests.bars()
        config = {'momentum_threshold': .00001, 'volatility_threshold': .00001,
                  'extended_thresholds_fitted': False}
        eligible = _apply_saved_regime(bars, 'intraday_mom', config)
        extended = intraday_session_types(bars.index).isin(['premarket', 'after_hours'])
        self.assertFalse(eligible.loc[extended].any())



if __name__ == '__main__':
    unittest.main()
