import unittest
import pandas as pd
from audit_research_market_data import expected_grid,inspect_bars,quote_summary,compare_daily


class MarketDataAuditTests(unittest.TestCase):
    def test_calendar_excludes_holiday_and_early_after_hours_close(self):
        grid=expected_grid('2026-11-25','2026-11-27').tz_convert('America/New_York')
        self.assertNotIn(pd.Timestamp('2026-11-26').date(),set(grid.date))
        friday=grid[grid.date==pd.Timestamp('2026-11-27').date()]
        self.assertEqual(friday[-1].strftime('%H:%M'),'16:45')
        self.assertEqual(len(friday),52)

    def test_missing_slots_and_invalid_prices_are_separate(self):
        index=expected_grid('2026-12-09','2026-12-09')
        frame=pd.DataFrame({'Open':100.,'High':101.,'Low':99.,'Close':100.,'Volume':100.},index=index)
        frame=frame.drop(index=index[2]);frame.loc[index[4],'High']=98.
        result,_=inspect_bars(frame)
        self.assertEqual(result['missing_expected_slots'],1)
        self.assertEqual(result['missing_by_session'],{'premarket':1})
        self.assertEqual(result['invalid_ohlc'],1)
        self.assertEqual(result['duplicate_timestamps'],0)

    def test_quotes_exclude_crossed_and_zero_sides_from_spread(self):
        frame=pd.DataFrame({'bid_price':[100.,100.,0.],'ask_price':[100.1,99.,1.]},index=pd.date_range('2026-12-09',periods=3,freq='s',tz='UTC'))
        result=quote_summary(frame,3)
        self.assertTrue(result['possibly_capped'])
        self.assertEqual(result['invalid_or_crossed'],2)
        self.assertAlmostEqual(result['median_spread_bps'],10000*.1/100.05)

    def test_daily_comparison_aligns_dates_not_row_positions(self):
        a=pd.DataFrame({'close':[100.,110.]},index=pd.to_datetime(['2026-12-08T05:00Z','2026-12-09T05:00Z']))
        b=pd.DataFrame({'Close':[110.,101.]},index=pd.to_datetime(['2026-12-09','2026-12-08']))
        result=compare_daily(a,b)
        self.assertAlmostEqual(result.loc[pd.Timestamp('2026-12-08').date(),'difference_bps'],100.)
        self.assertAlmostEqual(result.loc[pd.Timestamp('2026-12-09').date(),'difference_bps'],0.)
