import unittest
import numpy as np
import pandas as pd
from analyze_saved_model_policies import align_predictions, diagnose


class SavedPolicyDiagnosticsTests(unittest.TestCase):
    @staticmethod
    def frame():
        # A premarket entry holds through the first regular-hours observation.
        index=pd.DatetimeIndex(['2026-10-01 09:45','2026-10-01 10:00','2026-10-01 10:15']).tz_localize('America/New_York')
        index=index-pd.Timedelta(hours=0, minutes=30)
        return pd.DataFrame({'actual':[1,1,0],'calibration_probability':[.7,.7,.2],
            'baseline_probability':[.5,.5,.5],'probability':[.7,.7,.7],'threshold':[.5,.5,.5],
            'forward_return':[.01,.02,-.01],'label_end':index+pd.Timedelta(minutes=30),
            'threshold_eligible':[False,True,True]},index=index)

    def test_alignment_rejects_mismatched_labels_returns_and_endpoints(self):
        first=self.frame()
        for column,value in [('actual',0),('forward_return',.5),('label_end',first.index[0]+pd.Timedelta(hours=1))]:
            second=first.copy()
            second.loc[second.index[0],column]=value
            with self.assertRaises(ValueError):
                align_predictions([first,second])
        shorter=first.iloc[1:]
        aligned=align_predictions([first,shorter])
        self.assertEqual(len(aligned[0]),2)
        self.assertTrue(aligned[0].index.equals(aligned[1].index))

    def test_session_occupancy_and_costs_are_computed_globally(self):
        frame=self.frame()
        result=diagnose(frame,'intraday_mom')
        # 09:15 entry blocks 09:30; 09:45 is eligible after its endpoint.
        self.assertEqual(result['cost_sensitivity']['10']['trades'],2)
        self.assertEqual(result['sessions']['premarket']['trades'],1)
        self.assertEqual(result['sessions']['regular']['trades'],1)
        self.assertEqual(result['cost_sensitivity']['10']['entries_from_ineligible_tuning'],1)
        self.assertAlmostEqual(result['cost_sensitivity']['10']['net_return'],(1+.01-.001)*(1-.01-.001)-1)
        # Removing the invalid entry frees capacity for 09:30.
        self.assertEqual(result['eligible_tuning_only_counterfactual']['trades'],1)
        self.assertAlmostEqual(result['eligible_tuning_only_counterfactual']['net_return'],.019)
        self.assertEqual(result['probability']['samples'],3)
