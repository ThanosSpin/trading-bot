import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from predictive_model.policy_validation import (
    ConstantProbability, evaluate_policies, score_policy, threshold_entry_signals,
)


class ThresholdQualificationTests(unittest.TestCase):
    @staticmethod
    def policy(eligible=False):
        return {'features':['feature'], 'model':ConstantProbability(.8), 'movement_model':None,
                'movement_threshold':0., 'decision_threshold':.5, 'regime_config':None,
                'baseline_probability':.5, 'split_metadata':{}, 'score_kind':'direction_probability',
                'threshold_optimization':{'eligible':eligible}}

    def test_guard_refuses_missing_or_malformed_qualification(self):
        for eligible in [False, None, np.nan, 'True', 'False', 1, 0]:
            with self.subTest(eligible=eligible):
                self.assertFalse(threshold_entry_signals([.9],.5,threshold_eligible=eligible,
                    require_qualified_threshold=True).any())
        self.assertTrue(threshold_entry_signals([.9],.5,threshold_eligible=True,
            require_qualified_threshold=True).all())
        self.assertTrue(threshold_entry_signals([.9],.5,threshold_eligible=None).all())
        with self.assertRaises(ValueError):
            threshold_entry_signals([.9,.8],.5,threshold_eligible=[True],require_qualified_threshold=True)

    def test_guard_retains_forecasts_and_qualified_entries(self):
        index=pd.date_range('2026-01-01',periods=8,freq='15min')
        X=pd.DataFrame({'feature':1.},index=index)
        truth=pd.Series(np.arange(8)%2,index=index)
        returns=pd.Series(.01,index=index)
        ends=pd.Series(index+pd.Timedelta(hours=1),index=index)
        policy=self.policy(False)
        native, records=score_policy(policy,X,truth,returns,ends,'daily')
        guarded, blocked=score_policy(policy,X,truth,returns,ends,'daily',require_qualified_threshold=True)
        self.assertGreater(native['trade_count'],0)
        self.assertEqual(guarded['trade_count'],0)
        self.assertEqual(native['brier_score'],guarded['brier_score'])
        self.assertEqual([r['decision_score'] for r in records],[r['decision_score'] for r in blocked])
        self.assertFalse(any(r['entry_signal'] for r in blocked))
        policy['threshold_optimization']['eligible']=True
        qualified,_=score_policy(policy,X,truth,returns,ends,'daily',require_qualified_threshold=True)
        self.assertEqual(native,qualified)

    def test_walk_forward_aggregate_does_not_restore_blocked_signals(self):
        index=pd.date_range('2026-01-01',periods=200,freq='15min')
        X=pd.DataFrame({'feature':1.},index=index)
        truth=pd.Series(np.arange(200)%2,index=index)
        returns=pd.Series(.01,index=index)
        ends=pd.Series(index+pd.Timedelta(minutes=15),index=index)
        with patch('predictive_model.policy_validation.fit_policy',return_value=self.policy(False)):
            guarded=evaluate_policies(X,truth,returns,ends,model_params={},mode='daily',n_splits=2,
                                     require_qualified_threshold=True)['xgb']
            native=evaluate_policies(X,truth,returns,ends,model_params={},mode='daily',n_splits=2)['xgb']
        self.assertEqual(guarded['aggregate']['trade_count'],0)
        self.assertFalse(any(r['entry_executed'] for r in guarded['predictions']))
        self.assertTrue(all(f['metrics']['trade_count']==0 for f in guarded['folds']))
        self.assertGreater(native['aggregate']['trade_count'],0)
        self.assertEqual(native['aggregate']['brier_score'],guarded['aggregate']['brier_score'])
