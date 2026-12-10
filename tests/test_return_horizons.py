import unittest
import numpy as np
import pandas as pd
from evaluate_pooled_returns import FEATURES,SYMBOLS
from evaluate_return_horizons import (HORIZONS,common_horizon_frame,horizon_view,
    split_common_windows,next_regular_closes,session_attribution)
from predictive_model.time_features import nyse
from tests import test_pooled_returns as fixtures


class ReturnHorizonTests(unittest.TestCase):
    def test_exact_horizons_and_next_scheduled_close(self):
        raw=fixtures.PooledReturnTests.bars(20)
        schedule=nyse.schedule(start_date='2026-07-01',end_date='2026-08-15')
        frame=common_horizon_frame(raw,raw,'AAPL',schedule)
        self.assertTrue(((frame.end_30min-frame.timestamp)==pd.Timedelta(minutes=30)).all())
        self.assertTrue(((frame.end_120min-frame.timestamp)==pd.Timedelta(minutes=120)).all())
        for h in HORIZONS:
            viewed=horizon_view(frame,h)
            self.assertTrue((viewed.label_end>viewed.timestamp).all())
            np.testing.assert_array_equal(viewed[list(FEATURES)].to_numpy(),horizon_view(frame,'30min')[list(FEATURES)].to_numpy())
        for _,r in frame.head(10).iterrows():
            entrybar=r.timestamp-pd.Timedelta(minutes=15)
            exitbar=r.end_next_session-pd.Timedelta(minutes=15)
            self.assertAlmostEqual(r.target_next_session,raw.loc[exitbar,'Close']/raw.loc[entrybar,'Close']-1)
            self.assertGreater(r.end_next_session.tz_convert('America/New_York').date(),r.timestamp.tz_convert('America/New_York').date())

    def test_holiday_early_close_and_missing_exact_exit_bar(self):
        schedule=nyse.schedule(start_date='2026-11-25',end_date='2026-11-30')
        index=pd.date_range('2026-11-25', '2026-12-01',freq='15min',tz='America/New_York',inclusive='left').tz_convert('UTC')
        raw=pd.DataFrame({'Close':100.},index=index)
        mapping=next_regular_closes(raw,schedule)
        expected=pd.Timestamp('2026-11-27 13:00',tz='America/New_York').tz_convert('UTC')
        self.assertEqual(mapping['2026-11-25'][1],expected)
        missing=raw.drop(index=expected-pd.Timedelta(minutes=15))
        self.assertNotIn('2026-11-25',next_regular_closes(missing,schedule))

    def test_shared_splits_purge_next_session_endpoints_for_every_horizon(self):
        raw=fixtures.PooledReturnTests.bars(35)
        schedule=nyse.schedule(start_date='2026-07-01',end_date='2026-09-01')
        data=pd.concat([common_horizon_frame(raw,raw,s,schedule) for s in SYMBOLS],ignore_index=True)
        dates=sorted(data.market_date.unique())
        fit,tune,test=split_common_windows(data,dates[-8:-2])
        self.assertLess(fit.label_end.max(),tune.timestamp.min())
        self.assertLess(tune.label_end.max(),test.timestamp.min())
        boundary=(pd.Timestamp(dates[-3],tz='America/New_York')+pd.DateOffset(days=1)).tz_convert('UTC')
        self.assertTrue((test.label_end<boundary).all())
        for part in [fit,tune,test]:
            for h in HORIZONS:
                self.assertEqual(horizon_view(part,h).timestamp.tolist(),part.timestamp.tolist())

    def test_overnight_occupancy_is_not_restarted_by_session(self):
        index=pd.DatetimeIndex(['2026-07-01 17:00','2026-07-02 10:00']).tz_localize('America/New_York').tz_convert('UTC')
        frame=pd.DataFrame({'timestamp':index,'label_end':pd.Timestamp('2026-07-02 16:00',tz='America/New_York').tz_convert('UTC'),
            'prediction':[.01,.01],'target':[-.01,.02],'baseline':[0.,0.],
            'qualified':[True,True],'session':['after_hours','regular']})
        results=session_attribution(frame)
        self.assertEqual(results['after_hours']['trades'],1)
        self.assertEqual(results['regular']['trades'],0)
        self.assertAlmostEqual(results['after_hours']['net_return'],-.011)
