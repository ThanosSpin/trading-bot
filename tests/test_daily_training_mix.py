import unittest
import numpy as np
import pandas as pd
from evaluate_daily_training_mix import training_subset,weights,TECH,HEALTH
from prepare_daily_research_panel import UNIVERSE,TARGETS

class TrainingMixTests(unittest.TestCase):
    def setUp(self):self.frame=pd.DataFrame({'symbol':UNIVERSE})
    def test_target_weight_ratios_and_normalization(self):
        for candidate,multiplier in [('broad_target_weight_2',2),('broad_target_weight_5',5)]:
            w=weights(self.frame,candidate);target=self.frame.symbol.isin(TARGETS)
            self.assertAlmostEqual(w.mean(),1.)
            self.assertAlmostEqual(w[target][0]/w[~target][0],multiplier)
        np.testing.assert_array_equal(weights(self.frame,'broad'),np.ones(len(self.frame)))
    def test_groups_and_narrow_pool(self):
        self.assertEqual(set(training_subset(self.frame,'five').symbol),set(TARGETS))
        for symbol in ['NVDA','AAPL','PLTR']:
            self.assertEqual(set(training_subset(self.frame,'sector',symbol).symbol),set(TECH))
        self.assertEqual(set(training_subset(self.frame,'sector','ABBV').symbol),set(HEALTH))
        self.assertEqual(set(training_subset(self.frame,'sector','SPY').symbol),set(UNIVERSE))
        self.assertEqual(len(self.frame),40)
