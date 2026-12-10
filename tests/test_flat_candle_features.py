import unittest
import numpy as np
import pandas as pd
from predictive_model.features import add_advanced_features


class FlatCandleTests(unittest.TestCase):
    def test_valid_flat_candle_survives_but_missing_ohlc_does_not(self):
        index = pd.date_range('2026-10-01', periods=180, freq='15min', tz='UTC')
        close = 100 + np.arange(180) * .03 + np.sin(np.arange(180))
        frame = pd.DataFrame({'Open': close - .1, 'High': close + .4,
                              'Low': close - .4, 'Close': close, 'Volume': 100.}, index=index)
        flat = index[-3]
        frame.loc[flat, ['Open', 'High', 'Low', 'Close']] = 105.
        missing = index[-2]
        frame.loc[missing, 'Open'] = np.nan
        result = add_advanced_features(frame, mode='intraday')
        self.assertIn(flat, result.index)
        np.testing.assert_array_equal(result.loc[flat, ['body_ratio', 'upper_wick_ratio', 'lower_wick_ratio']], 0.)
        self.assertNotIn(missing, result.index)
        regular = index[-4]
        self.assertAlmostEqual(result.loc[regular, 'body_ratio'], .125)
