"""Missing volume is optional; measured low volume and other vetoes still apply."""
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import strategy


class _RegularSessionClock(datetime):
    @classmethod
    def now(cls,tz=None):
        value=datetime(2026,12,11,15,0,tzinfo=timezone.utc)
        return value.astimezone(tz) if tz else value.replace(tzinfo=None)


class PyramidMissingVolumeTests(unittest.TestCase):
    def setUp(self):
        for name,value in [('_dt',_RegularSessionClock),('save_session_state',lambda:None)]:
            guard=patch.object(strategy,name,value);guard.start();self.addCleanup(guard.stop)
        strategy.reset_session_state()

    def decision(self,volume=None,*,include_volume=True,probability=.5668222689569299,price=101.,**overrides):
        data={'decision_threshold':.50,'session_return':.01,'intraday_mom':.005,
              'intraday_momentum_confirmed':True,'intraday_momentum_source':'alpaca_iex_bars',
              'intraday_probability_status':'stale_intraday_model_excluded','movement_expected':True}
        if include_volume:data['volume_time_ratio']=volume
        data.update(overrides)
        pm=SimpleNamespace(data={'shares':5.,'cash':10000.,'avg_price':100.,'max_price':max(100.,price)},
                           refresh_live=lambda:None,save=lambda:None)
        with patch.object(strategy,'PortfolioManager',return_value=pm),patch.object(strategy,'fetch_latest_price',return_value=price),patch.object(strategy,'fetch_historical_data',return_value=None),patch.object(strategy,'apply_position_limits',return_value=20),patch.object(strategy.account_cache,'get_account',return_value={'equity':100000.}):
            return strategy.should_trade('NVDA',probability,diagnostics={'NVDA':data})

    def test_unavailable_volume_does_not_veto_otherwise_valid_addition(self):
        for volume in [None,'','unavailable',float('nan'),float('inf'),float('-inf')]:
            with self.subTest(volume=volume):
                result=self.decision(volume)
                self.assertEqual(result['action'],'buy');self.assertGreater(result['qty'],0)
                self.assertIn('volume check skipped',result['explain'])
        self.assertEqual(self.decision(include_volume=False)['action'],'buy')

    def test_measured_low_volume_still_blocks_including_zero(self):
        for volume in [0.,.29,'0.20']:
            with self.subTest(volume=volume):
                result=self.decision(volume)
                self.assertEqual(result['action'],'hold');self.assertEqual(result['qty'],0)
                self.assertIn('pyramid confirmation incomplete',result['explain'])
                self.assertIn('requires >=30.000%',result['explain'])

    def test_exact_threshold_and_higher_volume_pass(self):
        for volume in [.30,.8,1.1]:
            with self.subTest(volume=volume):
                result=self.decision(volume)
                self.assertEqual(result['action'],'buy');self.assertNotIn('volume check skipped',result['explain'])

    def test_missing_volume_does_not_bypass_positive_momentum(self):
        result=self.decision(None,intraday_mom=-.005)
        self.assertEqual(result['action'],'hold');self.assertIn('requires positive intraday momentum',result['explain'])

    def test_missing_volume_does_not_bypass_pyramid_confidence(self):
        result=self.decision(None,probability=.552)
        self.assertEqual(result['action'],'hold');self.assertIn('pyramiding requires prob>=',result['explain'])

    def test_missing_volume_does_not_bypass_movement_gate(self):
        result=self.decision(None,movement_expected=False)
        self.assertEqual(result['action'],'hold');self.assertIn('movement gate expects no meaningful move',result['explain'])

    def test_missing_volume_does_not_bypass_stale_yahoo_price(self):
        result=self.decision(None,intraday_momentum_source='yfinance_1m_prepost',pyramid_yahoo_price_fresh=False)
        self.assertEqual(result['action'],'hold');self.assertIn('90 seconds old',result['explain'])

    def test_missing_volume_does_not_bypass_chasing_limit(self):
        result=self.decision(None,price=106.)
        self.assertEqual(result['action'],'hold');self.assertIn('chasing prevention',result['explain'])
