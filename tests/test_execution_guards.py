import unittest
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import strategy
import trader


class _OrderClient:
    def __init__(self, statuses):
        self.statuses = iter(statuses)
        self.last = None

    def get_order(self, _order_id):
        try:
            self.last = next(self.statuses)
        except StopIteration:
            pass
        return self.last


class ExecutionGuardTests(unittest.TestCase):
    def test_find_open_sell_order_detects_manual_order_and_ignores_other_orders(self):
        manual_sell = SimpleNamespace(
            id="manual-sell-1", symbol="NVDA", side="sell", qty="30", filled_qty="0"
        )
        client = SimpleNamespace(
            list_orders=lambda **_kwargs: [
                SimpleNamespace(symbol="NVDA", side="buy", qty="2", filled_qty="0"),
                SimpleNamespace(symbol="AAPL", side="sell", qty="5", filled_qty="0"),
                manual_sell,
            ]
        )

        self.assertIs(trader._find_open_sell_order(client, "nvda"), manual_sell)

    def test_find_open_sell_order_ignores_fully_filled_order(self):
        client = SimpleNamespace(
            list_orders=lambda **_kwargs: [
                SimpleNamespace(symbol="NVDA", side="sell", qty="30", filled_qty="30")
            ]
        )

        self.assertIsNone(trader._find_open_sell_order(client, "NVDA"))

    def test_spy_exit_uses_explicit_threshold_not_artifact_entry_boundary(self):
        with patch.object(strategy, "SPY_EXIT_THRESHOLD", 0.55):
            threshold = strategy._effective_spy_exit_threshold(
                {"SPY": {"decision_threshold": 0.59}}
            )
        self.assertEqual(threshold, 0.55)

    def test_spy_held_position_exits_at_threshold_even_when_not_weak_market(self):
        with patch.object(strategy, "_effective_spy_exit_threshold", return_value=0.55):
            decision = strategy._spy_held_position_exit(0.55, 11, {})
            hold = strategy._spy_held_position_exit(0.56, 11, {})
        self.assertEqual(decision["action"], "sell")
        self.assertEqual(decision["qty"], 11)
        self.assertIsNone(hold)

    def test_momentum_alone_does_not_trigger_chase_block(self):
        blocked, detail = strategy._momentum_entry_is_extended(
            {"intraday_mom": 0.012, "vwap_distance": 0.006}
        )
        self.assertFalse(blocked)
        self.assertIn("momentum=1.20%", detail)

    def test_momentum_and_vwap_extension_trigger_chase_block(self):
        blocked, detail = strategy._momentum_entry_is_extended(
            {"intraday_mom": 0.012, "vwap_distance": 0.016}
        )
        self.assertTrue(blocked)
        self.assertIn("VWAP=1.60%", detail)

    def test_weak_market_allows_only_small_guarded_entry(self):
        decisions = {
            "AAPL": strategy.make_decision(
                "buy", 250, "guarded", relative_momentum=True
            ),
            "ABBV": strategy.make_decision("buy", 250, "ordinary"),
        }
        filtered = strategy._apply_weak_market_buy_filter(
            decisions,
            ["AAPL", "ABBV"],
            equity=100000.0,
            prices={"AAPL": 100.0, "ABBV": 100.0},
        )
        self.assertEqual(filtered["AAPL"]["action"], "buy")
        self.assertEqual(filtered["AAPL"]["qty"], 125)
        self.assertTrue(filtered["AAPL"]["weak_market_guarded_entry"])
        self.assertEqual(filtered["ABBV"]["action"], "hold")

    def test_overbought_rsi_passes_when_trend_is_not_extended(self):
        blocked, detail = strategy._overbought_entry_is_extended(
            74.0,
            {"intraday_mom": 0.004, "vwap_distance": 0.006},
        )
        self.assertFalse(blocked)
        self.assertIn("RSI=74.0", detail)

    def test_overbought_rsi_blocks_extended_entry(self):
        blocked, detail = strategy._overbought_entry_is_extended(
            74.0,
            {"intraday_mom": 0.004, "vwap_distance": 0.016},
        )
        self.assertTrue(blocked)
        self.assertIn("VWAP=1.60%", detail)

    def setUp(self):
        strategy.reset_session_state()

    def test_core_entry_volume_guard_uses_time_normalized_ratio(self):
        blocked, ratio, minimum = strategy._core_entry_volume_block(
            {
                "intraday_regime": "mom",
                "intraday_volume_ratio": 0.05,
                "volume_time_ratio": 1.0,
            }
        )

        self.assertFalse(blocked)
        self.assertEqual(ratio, 1.0)
        self.assertEqual(minimum, 0.80)

    def test_core_entry_volume_guard_blocks_low_session_pace(self):
        blocked, ratio, minimum = strategy._core_entry_volume_block(
            {
                "intraday_regime": "mr",
                "intraday_volume_ratio": 2.0,
                "volume_time_ratio": 0.50,
            }
        )

        self.assertTrue(blocked)
        self.assertEqual(ratio, 0.50)
        self.assertEqual(minimum, 0.80)

    def test_core_entry_volume_guard_fails_open_without_causal_metric(self):
        blocked, ratio, minimum = strategy._core_entry_volume_block(
            {"intraday_volume_ratio": 0.01}
        )

        self.assertFalse(blocked)
        self.assertIsNone(ratio)
        self.assertEqual(minimum, 0.80)

    def test_momentum_breakout_can_fetch_daily_history(self):
        import pandas as pd

        history = pd.DataFrame({"Close": [100.0] * 60})
        diagnostics = {
            "NVDA": {
                "intraday_mom": 0.01,
                "intraday_vol": 0.013,
                "price": 103.0,
            }
        }
        with patch.object(
            strategy, "fetch_historical_data", return_value=history
        ) as fetch:
            force_buy, reason = strategy.check_momentum_breakout(
                "NVDA", diagnostics, {"NVDA": 0.60}
            )

        self.assertTrue(force_buy)
        self.assertIn("MOMENTUM BREAKOUT", reason)
        fetch.assert_called_once_with("NVDA", period="3mo", interval="1d")

    def test_nvda_guarded_momentum_entry_requires_full_confirmation(self):
        diagnostics = {
            "NVDA": {
                "relative_market_available": 1.0,
                "movement_expected": True,
                "intraday_model_used": "intraday_mom",
                "session_return": 0.01,
                "relative_session_return": 0.003,
                "relative_return_4": 0.002,
                "vwap_distance": 0.004,
                "vwap_slope_2": 0.001,
                "volume_time_ratio": 1.1,
                "intraday_mom": 0.008,
            }
        }
        now_ny = datetime(2026, 10, 26, 11, 0, tzinfo=strategy.NY_TZ)

        qualifies, _score, reason = strategy._check_nvda_guarded_momentum_entry(
            "NVDA", diagnostics, {"NVDA": 0.55}, now_ny=now_ny
        )

        self.assertTrue(qualifies)
        self.assertIn("NVDA GUARDED MOMENTUM", reason)
        self.assertIn("initial_exposure=30%", reason)

    def test_nvda_guarded_momentum_entry_rejects_weak_probability(self):
        diagnostics = {
            "NVDA": {
                "relative_market_available": 1.0,
                "movement_expected": True,
                "intraday_model_used": "intraday_mom",
                "session_return": 0.01,
                "relative_session_return": 0.003,
                "relative_return_4": 0.002,
                "vwap_distance": 0.004,
                "vwap_slope_2": 0.001,
                "volume_time_ratio": 1.1,
                "intraday_mom": 0.008,
            }
        }
        now_ny = datetime(2026, 10, 26, 11, 0, tzinfo=strategy.NY_TZ)

        qualifies, _score, reason = strategy._check_nvda_guarded_momentum_entry(
            "NVDA", diagnostics, {"NVDA": 0.549}, now_ny=now_ny
        )

        self.assertFalse(qualifies)
        self.assertIn("final_prob=0.549", reason)

    def test_pyramid_cooldown_and_cap_reset_when_position_closes(self):
        allowed, _ = strategy._pyramid_allowed("ABBV")
        self.assertTrue(allowed)

        strategy.mark_session_buy("ABBV", is_pyramid=True)
        allowed, reason = strategy._pyramid_allowed("ABBV")
        self.assertFalse(allowed)
        self.assertIn("cooldown", reason)

        strategy._session_state["last_pyramid_times"].pop("ABBV")
        strategy.mark_session_buy("ABBV", is_pyramid=True)
        allowed, reason = strategy._pyramid_allowed("ABBV")
        self.assertFalse(allowed)
        self.assertIn("maximum", reason)

        strategy.mark_session_position_closed("ABBV")
        allowed, _ = strategy._pyramid_allowed("ABBV")
        self.assertTrue(allowed)

    def test_probability_weakness_alone_does_not_trigger_combined_weak_market(self):
        symbols = ["NVDA", "AAPL", "ABBV", "PLTR"]
        predictions = {
            "NVDA": 0.648,
            "AAPL": 0.49,
            "ABBV": 0.48,
            "PLTR": 0.47,
        }
        with patch.object(strategy, "WEAK_RATIO_THRESHOLD", 0.50), patch.object(
            strategy, "PRICE_WEAK_RATIO_THRESHOLD", 0.50
        ), patch.object(
            strategy, "fetch_previous_close", return_value=100.0
        ), patch.object(strategy, "fetch_latest_price", return_value=100.0):
            self.assertFalse(strategy._weak_market(symbols, predictions))

    def test_both_weakness_ratios_trigger_combined_weak_market(self):
        symbols = ["NVDA", "AAPL", "ABBV", "PLTR"]
        predictions = {"NVDA": 0.49, "AAPL": 0.49, "ABBV": 0.60, "PLTR": 0.60}
        with patch.object(strategy, "WEAK_RATIO_THRESHOLD", 0.50), patch.object(
            strategy, "PRICE_WEAK_RATIO_THRESHOLD", 0.50
        ), patch.object(
            strategy, "fetch_previous_close", return_value=100.0
        ), patch.object(
            strategy,
            "fetch_latest_price",
            side_effect=lambda symbol: 98.0 if symbol in {"NVDA", "AAPL"} else 100.0,
        ):
            self.assertTrue(strategy._weak_market(symbols, predictions))

    def test_stop_exit_blocks_immediate_reentry(self):
        strategy.mark_session_stop("ABBV", "dollar_stop")
        allowed, reason = strategy._rebuy_allowed("ABBV", 0.99)
        self.assertFalse(allowed)
        self.assertIn("post-stop rebuy blocked", reason)

    def test_loading_legacy_state_resets_at_new_ny_trading_date(self):
        legacy_state = {
            "buys": ["NVDA"],
            "sells": ["NVDA"],
            "buy_times": {},
            "sell_times": {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "session_state_live.json"
            state_path.write_text(json.dumps(legacy_state))
            with patch.object(strategy, "SESSION_STATE_PATH", str(state_path)):
                strategy.load_session_state()
                saved = json.loads(state_path.read_text())

        self.assertNotIn("NVDA", strategy._session_state["buys"])
        self.assertNotIn("NVDA", strategy._session_state["sells"])
        self.assertEqual(
            saved["session_date"],
            strategy._dt.now(strategy.NY_TZ).date().isoformat(),
        )

    def test_prior_ny_day_sell_does_not_mutate_session_state(self):
        now_ny = datetime.now(timezone.utc).astimezone(strategy.NY_TZ)
        prior_day = now_ny - timedelta(days=1)

        changed = strategy.record_broker_sell_fills(
            [
                {
                    "id": "old-order",
                    "symbol": "NVDA",
                    "filled_qty": 10,
                    "filled_at": prior_day.isoformat(),
                }
            ]
        )

        self.assertFalse(changed)
        self.assertNotIn("NVDA", strategy._session_state["sells"])
        self.assertNotIn("NVDA", strategy._session_state["sell_times"])
        self.assertNotIn(
            "old-order", strategy._session_state["processed_sell_order_ids"]
        )

    def test_current_ny_day_sell_is_recorded_only_once(self):
        fill = {
            "id": "current-order",
            "symbol": "NVDA",
            "filled_qty": 10,
            "filled_at": datetime.now(timezone.utc).isoformat(),
        }

        self.assertTrue(strategy.record_broker_sell_fills([fill]))
        first_time = strategy._session_state["sell_times"]["NVDA"]
        self.assertFalse(strategy.record_broker_sell_fills([fill]))

        self.assertIn("NVDA", strategy._session_state["sells"])
        self.assertEqual(strategy._session_state["sell_times"]["NVDA"], first_time)
        self.assertEqual(
            strategy._session_state["processed_sell_order_ids"], {"current-order"}
        )

    def test_direct_sell_without_timestamp_uses_current_session(self):
        self.assertTrue(strategy.mark_session_sell("AAPL"))
        self.assertIn("AAPL", strategy._session_state["sells"])

    def test_recent_sell_query_excludes_prior_ny_date(self):
        now_ny = datetime.now(timezone.utc).astimezone(trader.NY_TZ)
        current_fill = SimpleNamespace(
            id="current",
            symbol="NVDA",
            side="sell",
            filled_qty="2",
            filled_at=now_ny,
        )
        prior_fill = SimpleNamespace(
            id="prior",
            symbol="NVDA",
            side="sell",
            filled_qty="3",
            filled_at=now_ny - timedelta(days=1),
        )
        client = SimpleNamespace(
            list_orders=lambda **_kwargs: [current_fill, prior_fill]
        )

        with patch.object(trader, "_api", return_value=client):
            fills = trader.get_recent_filled_sells(["NVDA"])

        self.assertEqual([fill["id"] for fill in fills], ["current"])

    def test_rotation_uses_guarded_buy_and_requires_flat_target(self):
        decisions = {
            "AAPL": {"action": "hold", "explain": "RSI blocked"},
            "ABBV": {"action": "buy"},
            "NVDA": {"action": "buy"},
        }
        eligible = strategy._eligible_rotation_targets(
            ["AAPL", "ABBV", "NVDA"],
            decisions,
            {"AAPL": 0, "ABBV": 277, "NVDA": 0},
        )
        self.assertEqual(eligible, ["NVDA"])

    def test_secondary_selection_chooses_two_strongest_flat_candidates(self):
        selected = strategy._select_secondary_entry_symbols(
            {"AAPL": 0.64, "ABBV": 0.62, "PLTR": 0.60},
            {"AAPL": 0, "ABBV": 0, "PLTR": 0},
            limit=2,
        )
        self.assertEqual(selected, ["AAPL", "ABBV"])

    def test_held_secondary_does_not_consume_new_entry_slot(self):
        selected = strategy._select_secondary_entry_symbols(
            {"AAPL": 0.70, "ABBV": 0.62, "PLTR": 0.60},
            {"AAPL": 5, "ABBV": 0, "PLTR": 0},
            limit=2,
        )
        self.assertEqual(selected, ["ABBV", "PLTR"])

    def test_nvda_companion_limit_selects_only_strongest_secondary(self):
        selected = strategy._select_secondary_entry_symbols(
            {"AAPL": 0.64, "ABBV": 0.62, "PLTR": 0.60},
            {"AAPL": 0, "ABBV": 0, "PLTR": 0},
            limit=strategy.MAX_NEW_SECONDARY_BUYS_WITH_NVDA,
        )
        self.assertEqual(selected, ["AAPL"])

    def test_secondary_buy_is_suppressed_only_for_unselected_flat_symbol(self):
        self.assertTrue(
            strategy._suppress_unselected_secondary_buy(
                "PLTR", "buy", ["AAPL", "ABBV"], current_shares=0
            )
        )
        self.assertFalse(
            strategy._suppress_unselected_secondary_buy(
                "ABBV", "buy", ["AAPL", "ABBV"], current_shares=0
            )
        )
        self.assertFalse(
            strategy._suppress_unselected_secondary_buy(
                "PLTR", "buy", ["AAPL", "ABBV"], current_shares=4
            )
        )

    def test_artifact_thresholds_blend_with_probability_weight(self):
        info = strategy.combine_artifact_decision_thresholds(
            "NVDA", 0.60, 0.64, 0.50
        )
        self.assertAlmostEqual(info["raw_decision_threshold"], 0.62)
        self.assertAlmostEqual(info["decision_threshold"], 0.62)
        self.assertEqual(info["threshold_source"], "blended")

    def test_artifact_boundary_uses_buffers_and_model_safety_floor(self):
        nvda = strategy.combine_artifact_decision_thresholds(
            "NVDA", 0.50, 0.50, 0.50
        )
        aapl = strategy.combine_artifact_decision_thresholds(
            "AAPL", 0.50, 0.50, 0.50
        )
        self.assertAlmostEqual(nvda["decision_threshold"], 0.50)
        self.assertAlmostEqual(aapl["decision_threshold"], 0.50)
        diagnostics = {
            "NVDA": {**nvda, "cost_aware_threshold": True},
            "AAPL": {**aapl, "cost_aware_threshold": True},
        }
        with patch.object(strategy, "LAST_HOUR_BUY_BUFFER", 0.0), patch.object(
            strategy, "FINAL_15_MIN_BUY_BUFFER", 0.0
        ):
            nvda_buy = strategy._effective_buy_threshold("NVDA", diagnostics)
            aapl_buy = strategy._effective_buy_threshold("AAPL", diagnostics)
        self.assertAlmostEqual(nvda_buy, 0.56)
        self.assertAlmostEqual(
            strategy._effective_sell_threshold("NVDA", diagnostics), 0.52
        )
        self.assertGreaterEqual(
            nvda_buy
            - strategy._effective_sell_threshold("NVDA", diagnostics),
            0.04,
        )
        self.assertAlmostEqual(aapl_buy, 0.62)
        self.assertAlmostEqual(
            strategy._effective_sell_threshold("AAPL", diagnostics), 0.58
        )

    def test_legacy_artifact_keeps_configured_entry_floor(self):
        info = strategy.combine_artifact_decision_thresholds(
            "NVDA", 0.40, 0.45, 0.50
        )
        diagnostics = {"NVDA": {**info, "cost_aware_threshold": False}}
        with patch.object(strategy, "LAST_HOUR_BUY_BUFFER", 0.0), patch.object(
            strategy, "FINAL_15_MIN_BUY_BUFFER", 0.0
        ):
            threshold = strategy._effective_buy_threshold("NVDA", diagnostics)
        self.assertAlmostEqual(threshold, 0.57)

    def test_pyramid_thresholds_have_half_and_full_size_tiers(self):
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.45,
                "cost_aware_threshold": False,
            },
            "AAPL": {
                "decision_threshold": 0.52,
                "cost_aware_threshold": False,
            },
        }
        with patch.object(strategy, "LAST_HOUR_BUY_BUFFER", 0.0), patch.object(
            strategy, "FINAL_15_MIN_BUY_BUFFER", 0.0
        ):
            self.assertAlmostEqual(
                strategy._effective_pyramid_threshold("NVDA", diagnostics), 0.555
            )
            self.assertAlmostEqual(
                strategy._effective_pyramid_threshold("AAPL", diagnostics), 0.605
            )
            self.assertAlmostEqual(
                strategy._effective_full_pyramid_threshold("NVDA", diagnostics), 0.575
            )
            self.assertAlmostEqual(
                strategy._effective_full_pyramid_threshold("AAPL", diagnostics), 0.625
            )

    def test_invalid_artifact_threshold_uses_valid_daily_value(self):
        info = strategy.combine_artifact_decision_thresholds(
            "NVDA", 0.61, float("nan"), float("nan")
        )
        self.assertAlmostEqual(info["decision_threshold"], 0.61)
        self.assertEqual(info["threshold_source"], "daily")

    def test_two_stage_no_movement_suppresses_model_trade(self):
        pm = SimpleNamespace(
            data={"shares": 0, "cash": 10000.0},
            refresh_live=lambda: None,
        )
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "movement_expected": False,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=100.0
        ):
            decision = strategy.should_trade(
                "NVDA", 0.90, diagnostics=diagnostics
            )

        self.assertEqual(decision["action"], "hold")
        self.assertIn("movement gate expects no meaningful move", decision["explain"])

    def test_declining_session_blocks_buy_even_on_high_probability(self):
        pm = SimpleNamespace(
            data={"shares": 0, "cash": 10000.0},
            refresh_live=lambda: None,
        )
        diagnostics = {
            "ABBV": {
                "decision_threshold": 0.45,
                "movement_expected": True,
                "session_return": -0.011,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=260.0
        ):
            decision = strategy.should_trade(
                "ABBV", 0.90, diagnostics=diagnostics
            )

        self.assertEqual(decision["action"], "hold")
        self.assertIn("entry blocked while session return", decision["explain"])

    def _pyramid_decision(self, *, price=101.0, avg_price=100.0,
                          session_return=0.01, intraday_mom=0.005,
                          spy_return=None, probability=0.90):
        pm = SimpleNamespace(
            data={
                "shares": 10,
                "cash": 100000.0,
                "avg_price": avg_price,
                "max_price": max(price, avg_price),
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "session_return": session_return,
                "intraday_mom": intraday_mom,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
                "relative_session_return": 0.004,
                "relative_return_4": 0.002,
                "volume_time_ratio": 1.1,
            }
        }
        spy_history = None
        if spy_return is not None:
            spy_history = strategy.pd.DataFrame(
                {"Close": [100.0] * 7 + [100.0 * (1.0 + spy_return)]}
            )
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=price
        ), patch.object(
            strategy, "fetch_historical_data", return_value=spy_history
        ), patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            return strategy.should_trade("NVDA", probability, diagnostics=diagnostics)

    def test_pyramid_requires_profitable_existing_position(self):
        decision = self._pyramid_decision(price=99.8, avg_price=100.0)
        self.assertEqual(decision["action"], "hold")
        self.assertIn("requires position return at least", decision["explain"])

    def test_pyramid_requires_positive_session_return(self):
        decision = self._pyramid_decision(session_return=0.0)
        self.assertEqual(decision["action"], "hold")
        self.assertIn("requires positive session return", decision["explain"])

    def test_pyramid_requires_positive_intraday_momentum(self):
        decision = self._pyramid_decision(intraday_mom=-0.001)
        self.assertEqual(decision["action"], "hold")
        self.assertIn("requires positive intraday momentum", decision["explain"])

    def test_confirmed_nvda_pyramid_can_scale_toward_eighty_five_percent(self):
        decision = self._pyramid_decision()
        self.assertEqual(decision["action"], "buy")
        self.assertTrue(decision["pyramid"])
        self.assertEqual(decision["qty"], 831)

    def test_spy_decline_halves_pyramid_instead_of_blocking(self):
        decision = self._pyramid_decision(spy_return=-0.0271)
        self.assertEqual(decision["action"], "buy")
        self.assertTrue(decision["pyramid"])
        self.assertEqual(decision["qty"], 415)
        self.assertIn("Size reduced to 50%", decision["explain"])
        self.assertIn("SPY declined -2.71% over 2h", decision["explain"])

    def test_spy_decline_above_trigger_keeps_full_pyramid_size(self):
        decision = self._pyramid_decision(spy_return=-0.009)
        self.assertEqual(decision["action"], "buy")
        self.assertEqual(decision["qty"], 831)
        self.assertNotIn("Size reduced", decision["explain"])

    def test_intermediate_confidence_allows_half_size_pyramid(self):
        decision = self._pyramid_decision(probability=0.56)
        self.assertEqual(decision["action"], "buy")
        self.assertEqual(decision["qty"], 415)
        self.assertIn("Size reduced to 50%", decision["explain"])
        self.assertIn("full-size threshold 0.575", decision["explain"])

    def test_below_minimum_pyramid_buffer_remains_blocked(self):
        decision = self._pyramid_decision(probability=0.554)
        self.assertEqual(decision["action"], "hold")
        self.assertIn("pyramiding requires prob>=0.555", decision["explain"])

    def test_confidence_and_spy_reductions_compound_to_quarter_size(self):
        decision = self._pyramid_decision(
            probability=0.59, spy_return=-0.0271
        )
        self.assertEqual(decision["action"], "buy")
        self.assertEqual(decision["qty"], 207)
        self.assertIn("Size reduced to 25%", decision["explain"])

    def test_pyramid_requires_vwap_relative_strength_and_normalized_volume(self):
        pm = SimpleNamespace(
            data={
                "shares": 10,
                "cash": 100000.0,
                "avg_price": 100.0,
                "max_price": 101.0,
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "session_return": 0.01,
                "intraday_mom": 0.005,
                "vwap_distance": -0.001,
                "vwap_slope_2": 0.001,
                "relative_session_return": 0.004,
                "relative_return_4": 0.002,
                "volume_time_ratio": 1.1,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=101.0
        ), patch.object(strategy, "fetch_historical_data", return_value=None):
            decision = strategy.should_trade("NVDA", 0.90, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "hold")
        self.assertIn("pyramid confirmation incomplete", decision["explain"])

    def test_initial_position_is_capped_at_thirty_percent_equity(self):
        with patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            qty = strategy.apply_position_limits(1000, 100.0, 100000.0, "NVDA")
        self.assertEqual(qty, 300)

    def test_confirmed_rebuy_restarts_at_sixty_percent_equity(self):
        pm = SimpleNamespace(
            data={"shares": 0, "cash": 100000.0, "avg_price": 0.0},
            refresh_live=lambda: None,
        )
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "movement_expected": True,
                "session_return": 0.01,
                "intraday_mom": 0.005,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
                "relative_session_return": 0.004,
                "relative_return_4": 0.002,
                "volume_time_ratio": 1.1,
            }
        }
        strategy._session_state["buys"].add("NVDA")
        strategy._session_state["sells"].add("NVDA")
        strategy._session_state["sell_times"]["NVDA"] = (
            datetime.now(timezone.utc) - timedelta(minutes=31)
        )

        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=100.0
        ), patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            decision = strategy.should_trade("NVDA", 0.90, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "buy")
        self.assertTrue(decision["confirmed_rebuy"])
        self.assertEqual(decision["initial_exposure_pct"], 0.60)
        self.assertEqual(decision["qty"], 600)

    def test_post_stop_rebuy_keeps_standard_thirty_percent_cap(self):
        strategy._session_state["buys"].add("NVDA")
        strategy._session_state["stop_exits"]["NVDA"] = {
            "timestamp": (
                datetime.now(timezone.utc) - timedelta(hours=3)
            ).isoformat(),
            "kind": "dynamic_risk_stop",
        }
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "session_return": 0.01,
                "intraday_mom": 0.005,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
                "relative_session_return": 0.004,
                "relative_return_4": 0.002,
                "volume_time_ratio": 1.1,
            }
        }

        self.assertEqual(
            strategy.confirmed_rebuy_exposure_pct("NVDA", 0.90, diagnostics),
            0.30,
        )

    def test_confirmed_mr_reversal_enters_small_before_momentum_crosses_zero(self):
        pm = SimpleNamespace(
            data={"shares": 0, "cash": 100000.0},
            refresh_live=lambda: None,
        )
        diagnostics = {
            "ABBV": {
                "decision_threshold": 0.55,
                "movement_expected": True,
                "session_return": -0.001,
                "intraday_regime": "mr",
                "intraday_mom": -0.002,
                "relative_strength_accel": 0.0015,
                "relative_return_4": 0.001,
                "vwap_distance": 0.002,
                "vwap_slope_2": 0.001,
                "volume_time_ratio": 0.9,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=100.0
        ), patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            first = strategy.should_trade("ABBV", 0.70, diagnostics=diagnostics)
            second = strategy.should_trade("ABBV", 0.70, diagnostics=diagnostics)

        self.assertEqual(first["action"], "hold")
        self.assertIn("reversal confirmation 1/2", first["explain"])
        self.assertEqual(second["action"], "buy")
        self.assertEqual(second["qty"], 150)
        self.assertTrue(second["mr_reversal"])
        self.assertIn("MR REVERSAL BUY", second["explain"])

    def test_momentum_regime_cannot_use_early_reversal_entry(self):
        pm = SimpleNamespace(
            data={"shares": 0, "cash": 100000.0},
            refresh_live=lambda: None,
        )
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "movement_expected": True,
                "session_return": 0.001,
                "intraday_regime": "mom",
                "intraday_mom": -0.001,
                "relative_strength_accel": 0.002,
                "relative_return_4": 0.002,
                "vwap_distance": 0.002,
                "vwap_slope_2": 0.001,
                "volume_time_ratio": 1.0,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=100.0
        ):
            decision = strategy.should_trade("NVDA", 0.70, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "hold")
        self.assertNotIn("reversal confirmation", decision["explain"])

    def test_explicit_small_initial_exposure_can_be_below_default(self):
        with patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            qty = strategy.apply_position_limits(
                1000,
                100.0,
                100000.0,
                "ABBV",
                initial_exposure_pct=0.125,
            )
        self.assertEqual(qty, 125)

    def test_confirmed_initial_entry_remains_at_thirty_percent(self):
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "session_return": 0.01,
                "intraday_mom": 0.005,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
                "relative_session_return": 0.004,
                "volume_time_ratio": 1.1,
            }
        }
        with patch.object(strategy, "LAST_HOUR_BUY_BUFFER", 0.0), patch.object(
            strategy, "FINAL_15_MIN_BUY_BUFFER", 0.0
        ):
            exposure_pct = strategy.exceptional_initial_exposure_pct(
                "NVDA", 0.65, diagnostics
            )
        with patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            qty = strategy.apply_position_limits(
                1000,
                100.0,
                100000.0,
                "NVDA",
                initial_exposure_pct=exposure_pct,
            )
        self.assertEqual(exposure_pct, 0.30)
        self.assertEqual(qty, 300)

    def test_confirmed_half_percent_loss_bypasses_minimum_hold(self):
        pm = SimpleNamespace(
            data={
                "shares": 10,
                "cash": 100000.0,
                "avg_price": 100.0,
                "max_price": 100.0,
                "entry_time": datetime.utcnow().isoformat(),
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        diagnostics = {
            "AAPL": {
                "decision_threshold": 0.60,
                "intraday_mom": -0.001,
                "vwap_distance": -0.002,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=99.5
        ):
            decision = strategy.should_trade("AAPL", 0.50, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "sell")
        self.assertEqual(decision["risk_exit"], "confirmed_loss_exit")
        self.assertIn("CONFIRMED LOSS EXIT", decision["explain"])

    def test_half_percent_loss_without_bearish_confirmation_does_not_force_exit(self):
        decision = strategy._confirmed_loss_exit(
            "AAPL",
            10,
            99.5,
            100.0,
            0.70,
            0.58,
            {
                "AAPL": {
                    "intraday_mom": 0.002,
                    "vwap_distance": 0.001,
                }
            },
        )
        self.assertIsNone(decision)

    def test_sell_probability_with_rising_price_defers_but_never_adds(self):
        pm = SimpleNamespace(
            data={
                "shares": 10,
                "cash": 100000.0,
                "avg_price": 100.0,
                "max_price": 101.0,
                "entry_time": datetime.utcnow().isoformat(),
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        diagnostics = {
            "AAPL": {
                "decision_threshold": 0.60,
                "session_return": 0.01,
                "intraday_mom": 0.003,
                "vwap_distance": 0.002,
                "vwap_slope_2": 0.001,
                "relative_session_return": 0.002,
                "relative_return_4": 0.001,
                "volume_time_ratio": 1.0,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=101.0
        ):
            decision = strategy.should_trade("AAPL", 0.50, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "hold")
        self.assertNotIn("pyramid", decision)
        self.assertIn("SELL deferred", decision["explain"])

    def test_profitable_rising_position_defers_sell_after_minimum_hold(self):
        pm = SimpleNamespace(
            data={
                "shares": 10,
                "cash": 100000.0,
                "avg_price": 100.0,
                "max_price": 101.0,
                "entry_time": (datetime.utcnow() - timedelta(hours=1)).isoformat(),
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        diagnostics = {
            "AAPL": {
                "decision_threshold": 0.60,
                "session_return": 0.01,
                "intraday_mom": 0.0105,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=101.0
        ):
            decision = strategy.should_trade("AAPL", 0.513, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "hold")
        self.assertTrue(decision["trend_protected_sell"])
        self.assertIn("SELL trend-protected", decision["explain"])

    def test_sell_executes_after_minimum_hold_when_momentum_turns_negative(self):
        pm = SimpleNamespace(
            data={
                "shares": 10,
                "cash": 100000.0,
                "avg_price": 100.0,
                "max_price": 101.0,
                "entry_time": (datetime.utcnow() - timedelta(hours=1)).isoformat(),
            },
            refresh_live=lambda: None,
            save=lambda: None,
        )
        diagnostics = {
            "AAPL": {
                "decision_threshold": 0.60,
                "session_return": 0.01,
                "intraday_mom": -0.001,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
            }
        }
        with patch.object(strategy, "PortfolioManager", return_value=pm), patch.object(
            strategy, "fetch_latest_price", return_value=101.0
        ):
            decision = strategy.should_trade("AAPL", 0.513, diagnostics=diagnostics)

        self.assertEqual(decision["action"], "sell")
        self.assertNotIn("trend_protected_sell", decision)

    def test_exceptional_entry_falls_back_when_confirmation_is_incomplete(self):
        diagnostics = {
            "NVDA": {
                "decision_threshold": 0.50,
                "session_return": 0.01,
                "intraday_mom": 0.005,
                "vwap_distance": 0.003,
                "vwap_slope_2": 0.001,
                "relative_session_return": -0.001,
                "volume_time_ratio": 1.1,
            }
        }
        self.assertEqual(
            strategy.exceptional_initial_exposure_pct("NVDA", 0.75, diagnostics),
            0.30,
        )

    def test_secondary_pyramid_total_exposure_is_capped_at_fifty_percent(self):
        with patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 100000.0},
        ):
            qty = strategy.apply_position_limits(
                1000,
                100.0,
                100000.0,
                "ABBV",
                current_position_value=25000.0,
                is_pyramid=True,
            )
        self.assertEqual(qty, 250)

    def test_dynamic_stop_uses_smaller_account_equity_cap(self):
        pm = SimpleNamespace(
            data={"shares": 20, "avg_price": 267.378, "max_price": 267.378},
            save=lambda: None,
        )
        with patch.object(
            strategy, "MAX_LOSS_ACCOUNT_EQUITY_PCT", 0.005
        ), patch.object(strategy, "MAX_LOSS_PER_POSITION_PCT", 0.015), patch.object(
            strategy, "MAX_LOSS_PER_TRADE", None
        ), patch.object(
            strategy.account_cache,
            "get_account",
            return_value={"equity": 10800.0},
        ):
            self.assertIsNone(strategy.check_stop_tp("ABBV", 266.76, pm))
            decision = strategy.check_stop_tp("ABBV", 264.65, pm)

        self.assertEqual(decision["action"], "sell")
        self.assertEqual(decision["risk_exit"], "dynamic_risk_stop")
        self.assertIn("effective cap $54.00", decision["explain"])
        self.assertIn("position=1.50% ($80.21)", decision["explain"])

    def test_order_polling_waits_through_partial_fill_to_terminal_fill(self):
        client = _OrderClient(
            [
                SimpleNamespace(status="new", filled_qty="0"),
                SimpleNamespace(status="partially_filled", filled_qty="3"),
                SimpleNamespace(status="filled", filled_qty="5"),
            ]
        )
        with patch.object(trader.time, "sleep", return_value=None):
            result = trader._wait_for_terminal_order(
                client, "order-1", timeout_seconds=5
            )
        self.assertEqual(result.status, "filled")
        self.assertEqual(float(result.filled_qty), 5.0)


if __name__ == "__main__":
    unittest.main()
