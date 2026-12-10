import unittest
import numpy as np
import pandas as pd
from evaluate_daily_broad_training import daily_frame,FEATURES,portfolio
from evaluate_pooled_returns import trade_stats
from predictive_model.time_features import nyse


class DailyBroadTests(unittest.TestCase):
 @staticmethod
 def sample():
  schedule=nyse.schedule(start_date='2016-01-01',end_date='2018-01-31')
  idx=pd.DatetimeIndex([pd.Timestamp(d.date()).tz_localize('America/New_York').tz_convert('UTC') for d in schedule.index])
  c=100+np.arange(len(idx))*.05+np.sin(np.arange(len(idx)))
  raw=pd.DataFrame({'Open':c-.1,'High':c+.2,'Low':c-.2,'Close':c,'Volume':1000+np.arange(len(idx))},index=idx)
  return raw,schedule
 def test_next_open_targets_and_future_feature_isolation(self):
  raw,schedule=self.sample()
  a=daily_frame(raw,raw,'AAPL',schedule,5)
  self.assertTrue((a.entry_timestamp>a.timestamp).all())
  self.assertTrue((a.timestamp.dt.tz_convert('America/New_York').dt.hour==0).all())
  self.assertTrue((a.timestamp.dt.tz_convert('America/New_York').dt.minute==20).all())
  self.assertTrue((a.label_end>a.entry_timestamp).all())
  changed=raw.copy();changed.iloc[300:,:4]*=1.5
  b=daily_frame(changed,changed,'AAPL',schedule,5)
  cutoff=raw.index[290]
  np.testing.assert_allclose(a.loc[a.timestamp<cutoff,list(FEATURES)].to_numpy(),b.loc[b.timestamp<cutoff,list(FEATURES)].to_numpy())
  row=a.iloc[0];entry_day=row.entry_timestamp.tz_convert('America/New_York').date();exit_day=row.label_end.tz_convert('America/New_York').date()
  prices=raw.copy();prices.index=prices.index.tz_convert('America/New_York').date
  self.assertAlmostEqual(row.target,prices.loc[exit_day,'Close']/prices.loc[entry_day,'Open']-1)
 def test_shadow_features_keep_latest_unlabelled_session(self):
  raw,_=self.sample()
  schedule=nyse.schedule(start_date='2016-01-01',end_date='2018-02-15')
  frame=daily_frame(raw,raw,'AAPL',schedule,1,include_unlabelled=True)
  last=frame.iloc[-1]
  self.assertEqual(last.market_date,str(raw.index[-1].tz_convert('America/New_York').date()))
  self.assertTrue(pd.isna(last.target))
  self.assertGreater(last.entry_timestamp,last.timestamp)
 def test_no_target_skipping_missing_asset_sessions(self):
  raw,schedule=self.sample();missing=raw.index[100]
  a=daily_frame(raw,raw,'AAPL',schedule,5)
  b=daily_frame(raw.drop(index=missing),raw,'AAPL',schedule,5)
  affected=a.loc[(a.entry_timestamp<missing+pd.Timedelta(days=1))&(a.label_end>missing)].timestamp
  self.assertTrue(set(affected).isdisjoint(b.timestamp))
 def test_entry_clock_controls_occupancy(self):
  t=pd.to_datetime(['2026-01-05T21:05Z','2026-01-06T21:05Z'])
  f=pd.DataFrame({'timestamp':t,'entry_timestamp':pd.to_datetime(['2026-01-06T14:30Z','2026-01-07T14:30Z']),
   'label_end':pd.to_datetime(['2026-01-07T14:00Z','2026-01-07T21:00Z']),'prediction':.01,'qualified':True,'target':.02})
  self.assertEqual(trade_stats(f,'prediction')['trades'],2)
