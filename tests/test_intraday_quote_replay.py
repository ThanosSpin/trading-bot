import unittest
import pandas as pd
from replay_intraday_quotes import valid_quote,proxy_return

class IntradayQuoteTests(unittest.TestCase):
 def test_no_future_stale_or_crossed_quotes(self):
  t=pd.Timestamp('2026-12-09T15:00:00Z')
  for stamp,bid,ask in [(t+pd.Timedelta(seconds=1),100,101),(t-pd.Timedelta(seconds=3),100,101),(t,101,100),(t,0,100)]:
   self.assertFalse(valid_quote({'timestamp':str(stamp),'bid_price':bid,'ask_price':ask},t))
  self.assertFalse(valid_quote(None,t))
 def test_buys_ask_and_sells_bid(self):
  t=pd.Timestamp('2026-12-09T15:00:00Z');end=t+pd.Timedelta(hours=1)
  entry={'timestamp':str(t),'bid_price':99.,'ask_price':100.}
  exit={'timestamp':str(end),'bid_price':101.,'ask_price':102.}
  self.assertAlmostEqual(proxy_return(entry,exit,t,end),.01)
