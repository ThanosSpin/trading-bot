import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from evaluate_pooled_returns import (FEATURES,SYMBOLS,build_symbol_frame,split_windows,
                                     fit_candidate,trade_stats)


class PooledReturnTests(unittest.TestCase):
    @staticmethod
    def bars(days=8):
        dates=pd.bdate_range('2026-07-01',periods=days)
        index=pd.DatetimeIndex([d+pd.Timedelta(hours=4)+pd.Timedelta(minutes=15*j)
                               for d in dates for j in range(64)]).tz_localize('America/New_York').tz_convert('UTC')
        c=100+.01*np.arange(len(index))+np.sin(np.arange(len(index))*.3)
        return pd.DataFrame({'Open':c-.1,'High':c+.2,'Low':c-.2,'Close':c,'Volume':100+np.arange(len(index))%20},index=index)

    def test_features_do_not_change_when_future_bars_change(self):
        raw=self.bars();changed=raw.copy()
        changed.iloc[200:,:4]*=1.5;changed.iloc[200:,4]*=5
        first=build_symbol_frame(raw,raw,'AAPL').set_index('timestamp')
        second=build_symbol_frame(changed,changed,'AAPL').set_index('timestamp')
        before=first.index[first.index<raw.index[190]]
        np.testing.assert_allclose(first.loc[before,list(FEATURES)],second.loc[before,list(FEATURES)])

    def test_label_requires_contiguous_same_session_and_availability_is_bar_close(self):
        raw=self.bars();frame=build_symbol_frame(raw,raw,'AAPL')
        self.assertTrue(((frame.label_end-frame.timestamp)==pd.Timedelta(hours=1)).all())
        for _,r in frame.head(10).iterrows():
            bar=r.timestamp-pd.Timedelta(minutes=15)
            self.assertAlmostEqual(r.target,raw.loc[bar+pd.Timedelta(hours=1),'Close']/raw.loc[bar,'Close']-1)
        missing=raw.index[100]
        sparse=raw.drop(index=missing)
        result=build_symbol_frame(sparse,sparse,'AAPL')
        self.assertNotIn(raw.index[98]+pd.Timedelta(minutes=15),set(result.timestamp))
        # Zero returns survive: no neutral-row filtering in regression.
        flat=raw.copy();flat.loc[:,['Open','High','Low','Close']]=100.
        flat_result=build_symbol_frame(flat,flat,'AAPL')
        self.assertGreater(len(flat_result),100)
        self.assertTrue(flat_result.target.eq(0).all())

    def test_calendar_boundaries_apply_to_all_symbols_and_purge_outcomes(self):
        raw=self.bars(30)
        data=pd.concat([build_symbol_frame(raw,raw,s) for s in SYMBOLS],ignore_index=True)
        dates=sorted(data.market_date.unique())
        fit,tune,test=split_windows(data,np.array(dates[-5:]))
        self.assertTrue(set(fit.market_date).isdisjoint(tune.market_date))
        self.assertTrue(set(tune.market_date).isdisjoint(test.market_date))
        self.assertLess(fit.label_end.max(),tune.timestamp.min())
        self.assertLess(tune.label_end.max(),test.timestamp.min())
        for part in [fit,tune,test]:self.assertEqual(set(part.symbol),set(SYMBOLS))
        # An abnormal long label must be purged even if its feature date is earlier.
        row=fit.index[0];changed=data.copy();changed.loc[row,'label_end']=test.timestamp.min()
        fit2,_,_=split_windows(changed,dates[-5:])
        self.assertNotIn(row,fit2.index)

    def test_test_outcomes_cannot_change_predictions_or_qualification(self):
        raw=self.bars(30)
        data=pd.concat([build_symbol_frame(raw,raw,s) for s in SYMBOLS],ignore_index=True)
        fit,tune,test=split_windows(data,sorted(data.market_date.unique())[-5:])
        first,q1=fit_candidate(fit,tune,test,'pooled_ridge')
        changed=test.copy();changed['target']=1.
        second,q2=fit_candidate(fit,tune,changed,'pooled_ridge')
        np.testing.assert_allclose(first.prediction,second.prediction)
        self.assertEqual(q1,q2)
        # A non-profitable tuning window makes this fixed rule abstain.
        class PositiveForecast:
            def fit(self,X,y):return self
            def predict(self,X):return np.full(len(X),.01)
        bad=tune.copy();bad['target']=-.01
        with patch('evaluate_pooled_returns.new_estimator',return_value=PositiveForecast()):
            scored,q=fit_candidate(fit,bad,test,'pooled_ridge')
        self.assertFalse(scored.qualified.any())
        self.assertEqual(trade_stats(scored.loc[scored.symbol.eq('AAPL')],'prediction')['trades'],0)
