import unittest
import pandas as pd
from daily_portfolio_nav import replay_nav

class DailyNavTests(unittest.TestCase):
 def fixture(self):
  idx=pd.date_range('2026-01-05',periods=3,freq='B',tz='America/New_York').tz_convert('UTC')
  bars=pd.DataFrame({'Open':[100.,100.,100.],'Close':[100.,80.,110.]},index=idx)
  feature=pd.Timestamp('2026-01-05T21:05Z');entry=pd.Timestamp('2026-01-06T14:30Z');end=pd.Timestamp('2026-01-07T21:00Z')
  frame=pd.DataFrame({'timestamp':[feature],'entry_timestamp':[entry],'label_end':[end],
    'market_date':['2026-01-05'],'symbol':['SPY'],'prediction':[.01],'qualified':[True],'target':[.1],'return_63':[.1]})
  return frame,{'SPY':bars}
 def test_marks_unrealized_losses_and_reserves_costs(self):
  frame,raw=self.fixture();metrics,curve,events=replay_nav(frame,raw,10,'spy')
  self.assertGreater(metrics['net_return'],.09)
  self.assertLess(metrics['max_drawdown'],-.19)
  self.assertTrue(all(x['cash']>=-1e-10 for x in curve))
  self.assertEqual(len(events),2)
  self.assertAlmostEqual(metrics['net_return'],1.1*(1-.0005)/(1+.0005)-1)
 def test_missing_qualification_abstains_and_half_slot_keeps_cash(self):
  frame,raw=self.fixture();frame['qualified']=False
  metrics,_,events=replay_nav(frame,raw,10,'model')
  self.assertEqual(metrics['entries'],0);self.assertEqual(events,[])
  frame['qualified']=True
  metrics,curve,_=replay_nav(frame,raw,0,'model')
  self.assertAlmostEqual(metrics['net_return'],.05)
  self.assertAlmostEqual(curve[0]['cash'],.5)
