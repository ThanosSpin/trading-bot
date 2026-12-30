"""Daily-only eligibility changes must preserve sizing and existing risk guards."""

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import strategy
from predictive_model import data_loader

NOW = pd.Timestamp("2026-12-11T15:00:00Z")


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        value = NOW.to_pydatetime()
        return value.astimezone(tz) if tz else value.replace(tzinfo=None)


class DailyOnlyPyramidTests(unittest.TestCase):
    def setUp(self):
        for name, value in [("_dt", Clock), ("save_session_state", lambda: None)]:
            guard = patch.object(strategy, name, value)
            guard.start()
            self.addCleanup(guard.stop)
        strategy.reset_session_state()
        self.addCleanup(strategy.reset_session_state)
        self.fresh = {
            "price": 101.0,
            "timestamp": NOW.isoformat(),
            "age_seconds": 0.0,
            "source": "alpaca_iex_1m",
        }

    def decision(self, probability=0.552, *, overrides=None, shares=5, capped_qty=20):
        diag = {
            "daily_prob": probability,
            "final_prob": probability,
            "intraday_prob": None,
            "intraday_weight_used": 0.0,
            "allow_intraday": False,
            "intraday_probability_status": "stale_intraday_model_excluded",
            "decision_threshold": 0.50,
            "session_return": 0.01,
            "intraday_mom": 0.005,
            "intraday_momentum_fresh": True,
            "intraday_momentum_confirmed": True,
            "intraday_momentum_current_price_time": (
                NOW - pd.Timedelta(minutes=1)
            ).isoformat(),
            "intraday_momentum_reference_time": (
                NOW - pd.Timedelta(minutes=60)
            ).isoformat(),
            "intraday_momentum_reference_price": 100.0,
            "intraday_momentum_source": "alpaca_iex_bars",
            "volume_time_ratio": 0.8,
            "movement_expected": True,
        }
        diag.update(overrides or {})
        pm = SimpleNamespace(
            data={
                "shares": shares,
                "cash": 10000.0,
                "avg_price": 100.0,
                "max_price": 101.0,
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=101.0
        ), patch.object(
            strategy, "fetch_fresh_pyramid_price", return_value=self.fresh
        ) as fetch, patch.object(
            strategy, "fetch_historical_data", return_value=None
        ), patch.object(
            strategy, "apply_position_limits", return_value=capped_qty
        ) as limits, patch.object(
            strategy.account_cache, "get_account", return_value={"equity": 100000.0}
        ):
            decision = strategy.should_trade(
                "NVDA", probability, diagnostics={"NVDA": diag}
            )
            return decision, fetch, limits

    def test_daily_only_clears_entry_floor_without_extra_pyramid_buffer(self):
        decision, fetch, limits = self.decision()
        self.assertEqual(decision["action"], "buy")
        self.assertTrue(decision["pyramid"])
        self.assertIn(
            "Daily-only pyramid eligibility uses BUY>=0.550", decision["explain"]
        )
        self.assertEqual(fetch.call_args.kwargs["max_age_seconds"], 90)
        self.assertTrue(limits.call_args.kwargs["is_pyramid"])
        self.assertEqual(limits.call_args.kwargs["current_position_value"], 505.0)
        # The existing confidence sizing tier still applies. No new multiplier.
        self.assertEqual(decision["qty"], 10)

    def test_same_day_buy_does_not_reintroduce_extra_buffer(self):
        strategy._session_state["buys"].add("NVDA")
        decision, _, _ = self.decision()
        self.assertEqual(decision["action"], "buy")

    def test_same_day_flat_reentry_retains_buffer(self):
        strategy._session_state["buys"].add("NVDA")
        diag = {
            "NVDA": {
                "daily_prob": 0.552,
                "final_prob": 0.552,
                "intraday_prob": None,
                "intraday_weight_used": 0.0,
                "allow_intraday": False,
                "decision_threshold": 0.5,
            }
        }
        allowed, _ = strategy._rebuy_allowed("NVDA", 0.552, diag, is_pyramid=False)
        self.assertFalse(allowed)

    def test_below_buy_floor_is_not_relaxed(self):
        decision, fetch, _ = self.decision(0.549)
        self.assertNotEqual(decision["action"], "buy")
        fetch.assert_not_called()

    def test_available_intraday_probability_keeps_normal_buffer(self):
        decision, fetch, _ = self.decision(
            overrides={
                "intraday_prob": 0.552,
                "allow_intraday": True,
                "intraday_weight_used": 0.5,
            }
        )
        self.assertEqual(decision["action"], "hold")
        self.assertIn("pyramiding requires prob>=0.555", decision["explain"])
        fetch.assert_not_called()

    def test_sizing_matches_blended_path_at_same_probability(self):
        for probability in (0.56, 0.58):
            daily, _, _ = self.decision(probability)
            blended, _, _ = self.decision(
                probability,
                overrides={
                    "intraday_prob": probability,
                    "allow_intraday": True,
                    "intraday_weight_used": 0.5,
                },
            )
            self.assertEqual(daily["qty"], blended["qty"])
            self.assertEqual(daily["action"], "buy")

    def test_no_fresh_price_blocks(self):
        self.fresh = None
        decision, _, _ = self.decision()
        self.assertEqual(decision["action"], "hold")
        self.assertIn("90-second", decision["explain"])

    def test_missing_false_or_invalid_momentum_blocks(self):
        for overrides in (
            {"intraday_momentum_confirmed": False},
            {"intraday_momentum_fresh": False},
            {"intraday_mom": None},
            {"intraday_mom": float("nan")},
            {"intraday_mom": -0.001},
            {"intraday_momentum_current_price_time": None},
            {"intraday_momentum_current_price_time": "2026-12-11T14:00Z"},
            {"intraday_momentum_reference_time": "2026-12-10T14:00Z"},
        ):
            with self.subTest(overrides=overrides):
                decision, _, _ = self.decision(overrides=overrides)
                self.assertEqual(decision["action"], "hold")
                self.assertIn("daily-only pyramid blocked", decision["explain"])

    def test_fresh_price_reversal_blocks_even_with_positive_older_momentum(self):
        self.fresh["price"] = 99.9
        decision, _, _ = self.decision()
        self.assertEqual(decision["action"], "hold")
        self.assertIn("no longer confirms", decision["explain"])

    def test_fresh_price_still_observes_chasing_limit(self):
        self.fresh["price"] = 106.0
        decision, _, _ = self.decision()
        self.assertEqual(decision["action"], "hold")
        self.assertIn("chasing prevention", decision["explain"])

    def test_movement_and_volume_vetoes_remain(self):
        for overrides, reason in [
            ({"movement_expected": False}, "movement gate"),
            ({"volume_time_ratio": 0.1}, "confirmation incomplete"),
        ]:
            decision, _, _ = self.decision(overrides=overrides)
            self.assertEqual(decision["action"], "hold")
            self.assertIn(reason, decision["explain"])

    def test_position_cap_cannot_be_bypassed(self):
        decision, _, limits = self.decision(capped_qty=0)
        self.assertEqual(decision["action"], "hold")
        self.assertEqual(decision["qty"], 0)
        limits.assert_called_once()

    def test_post_stop_lock_and_maximum_additions_remain(self):
        strategy._session_state["pyramid_counts"]["NVDA"] = 3
        decision, _, _ = self.decision()
        self.assertEqual(decision["action"], "hold")
        self.assertIn("maximum", decision["explain"])
        strategy._session_state["pyramid_counts"].clear()
        strategy._session_state["stop_exits"]["NVDA"] = {"timestamp": NOW.isoformat()}
        decision, _, _ = self.decision()
        self.assertEqual(decision["action"], "hold")
        self.assertIn("post-stop", decision["explain"])

    def test_risk_exit_is_evaluated_before_pyramid_confirmation(self):
        sell = {"action": "sell", "qty": 5, "explain": "risk exit"}
        with patch.object(strategy, "_confirmed_loss_exit", return_value=sell):
            decision, fetch, _ = self.decision()
        self.assertEqual(decision, sell)
        fetch.assert_not_called()

    def test_fresh_price_refresh_replaces_old_yahoo_price_flag(self):
        decision, _, _ = self.decision(
            overrides={
                "intraday_momentum_source": "yfinance_1m_prepost",
                "pyramid_yahoo_price_fresh": False,
            }
        )
        self.assertEqual(decision["action"], "buy")

    def test_new_positions_do_not_use_daily_only_pyramid_policy(self):
        decision, fetch, _ = self.decision(0.58, shares=0)
        fetch.assert_not_called()
        self.assertFalse(decision.get("pyramid", False))
        self.assertNotIn("Daily-only pyramid", decision["explain"])

    def test_disabled_policy_and_incomplete_context_keep_buffer(self):
        for overrides in (
            {"daily_prob": None},
            {"allow_intraday": None},
            {"intraday_weight_used": 0.1},
            {"final_prob": 0.6},
        ):
            decision, fetch, _ = self.decision(overrides=overrides)
            self.assertEqual(decision["action"], "hold")
            fetch.assert_not_called()
        with patch.object(strategy, "DAILY_ONLY_PYRAMID_ENABLED", False):
            decision, fetch, _ = self.decision()
            self.assertEqual(decision["action"], "hold")
            fetch.assert_not_called()


class FreshPyramidPriceTests(unittest.TestCase):
    def fetch(self, price=101.0, timestamp=NOW, yahoo=None):
        bar = SimpleNamespace(c=price, t=timestamp)
        api = SimpleNamespace(get_latest_bar=lambda *a, **k: bar)
        with patch.object(
            data_loader, "get_trading_api", return_value=api
        ), patch.object(
            data_loader, "fetch_intraday_price_fallback", return_value=yahoo
        ):
            return data_loader.fetch_fresh_pyramid_price("NVDA", now=NOW)

    def test_fresh_alpaca_price_is_timestamped(self):
        result = self.fetch()
        self.assertEqual(result["source"], "alpaca_iex_1m")
        self.assertEqual(result["price"], 101.0)
        self.assertEqual(result["age_seconds"], 0.0)

    def test_invalid_stale_missing_naive_and_future_prices_are_rejected(self):
        for price, timestamp in [
            (0, NOW),
            (float("nan"), NOW),
            (float("inf"), NOW),
            (101, None),
            (101, NOW.tz_localize(None)),
            (101, NOW - pd.Timedelta(seconds=91)),
            (101, NOW + pd.Timedelta(seconds=6)),
        ]:
            with self.subTest(price=price, timestamp=timestamp):
                self.assertIsNone(self.fetch(price, timestamp))

    def test_fresh_yahoo_fallback_and_stale_rejection(self):
        bars = pd.DataFrame({"Close": [102.0]}, index=[NOW - pd.Timedelta(seconds=60)])
        self.assertEqual(
            self.fetch(timestamp=None, yahoo=bars)["source"], "yfinance_1m_prepost"
        )
        bars.index = [NOW - pd.Timedelta(seconds=91)]
        self.assertIsNone(self.fetch(timestamp=None, yahoo=bars))
