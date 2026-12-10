import unittest
import numpy as np
import pandas as pd
from evaluate_pooled_returns import FEATURES,build_symbol_frame,fit_candidate,split_windows,SYMBOLS
from evaluate_sector_features import EXTRA,sector_indicators,add_sector_features
from tests import test_pooled_returns as fixtures


class SectorFeatureTests(unittest.TestCase):
    def test_features_use_only_completed_past_bars(self):
        raw=fixtures.PooledReturnTests.bars(12)
        base=build_symbol_frame(raw,raw,'AAPL')
        base=base.loc[base.session.eq('regular')]
        changed=raw.copy();changed.iloc[300:,:4]*=2
        first=add_sector_features(base,raw).set_index('timestamp')
        second=add_sector_features(base,changed).set_index('timestamp')
        before=first.index[first.index<raw.index[290]]
        np.testing.assert_allclose(first.loc[before,list(EXTRA)],second.loc[before,list(EXTRA)])
        self.assertTrue(first.sector_relative_return_4.abs().lt(1e-12).all())

    def test_warmup_and_missing_windows_are_not_filled(self):
        raw=fixtures.PooledReturnTests.bars(12)
        indicators=sector_indicators(raw)
        date=indicators.index.tz_convert('America/New_York').date[0]
        first=indicators.loc[indicators.index.tz_convert('America/New_York').date==date]
        self.assertTrue(first.sector_volatility_8.iloc[:8].isna().all())
        self.assertTrue(pd.notna(first.sector_volatility_8.iloc[8]))
        missing=first.index[10]
        sparse=sector_indicators(raw.drop(index=missing))
        self.assertNotIn(missing,sparse.index)
        self.assertTrue(pd.isna(sparse.loc[first.index[11],'sector_return_4']))
        self.assertTrue(pd.isna(sparse.loc[first.index[11],'sector_volatility_8']))

    def test_pairs_preserve_targets_and_original_features(self):
        raw=fixtures.PooledReturnTests.bars(12)
        base=build_symbol_frame(raw,raw,'AAPL')
        augmented=add_sector_features(base,raw)
        aligned=base.set_index('timestamp').loc[augmented.timestamp]
        np.testing.assert_array_equal(aligned.target.to_numpy(),augmented.target.to_numpy())
        np.testing.assert_array_equal(aligned.label_end.to_numpy(),augmented.label_end.to_numpy())
        np.testing.assert_allclose(aligned[list(FEATURES)].to_numpy(),augmented[list(FEATURES)].to_numpy())
        self.assertTrue(augmented.session.eq('regular').all())

    def test_feature_choice_and_qualification_ignore_test_outcomes(self):
        raw=fixtures.PooledReturnTests.bars(30)
        data=pd.concat([add_sector_features(build_symbol_frame(raw,raw,s),raw) for s in SYMBOLS],ignore_index=True)
        fit,tune,test=split_windows(data,sorted(data.market_date.unique())[-5:])
        first,q1=fit_candidate(fit,tune,test,'pooled_ridge',features=(*FEATURES,*EXTRA))
        changed=test.copy();changed['target']=1.
        second,q2=fit_candidate(fit,tune,changed,'pooled_ridge',features=(*FEATURES,*EXTRA))
        np.testing.assert_allclose(first.prediction,second.prediction)
        self.assertEqual(q1,q2)
        default,_=fit_candidate(fit,tune,test,'pooled_ridge')
        explicit,_=fit_candidate(fit,tune,test,'pooled_ridge',features=FEATURES)
        np.testing.assert_allclose(default.prediction,explicit.prediction)
