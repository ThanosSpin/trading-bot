"""Exercise the actual signal path with providers replaced by local fixtures."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from predictive_model import model_xgb


class SessionFallbackTests(unittest.TestCase):
    def run_signal(self, metrics_probability):
        now = pd.Timestamp.now(tz="UTC")
        index = pd.date_range(end=now, periods=200, freq="15min")
        bars = pd.DataFrame({"Close": 100 + np.arange(200) * .01}, index=index)
        failed = {
            "trained_at": now.isoformat(),
            "champion_revalidation": {"version": 1, "scopes": {"regular": {
                "accepted": False, "samples": 120, "sessions": 12,
                "brier_score": .30, "baseline_brier": .25, "roc_auc": .55,
                "trading": {"net_return": -.02, "profit_factor": .5, "max_drawdown": -.05},
                "reasons": ["cost-aware net return is not positive"],
                "data_age_days": 1,
            }}},
        }
        fallback = None if metrics_probability is None else {
            "probability": metrics_probability, "bars": bars,
            "features": pd.DataFrame([{}]), "source": "offline_fixture",
            "bar_time": now, "bar_age_minutes": 0,
        }
        def load(symbol, mode):
            return {"kind": "daily"} if mode == "daily" else failed if mode == "intraday_mom" else None
        with contextlib.ExitStack() as stack:
            for name, value in {
                "get_market_session": "market_hours", "load_model": load,
                "fetch_vix_level": 15, "fetch_historical_data": bars,
                "build_daily_features": bars, "predict_from_model": .60,
                "fetch_intraday_history": bars, "get_current_session_start": None,
                "get_adaptive_regime_thresholds": {"mom_trig": .01, "vol_trig": .01},
                "_try_metrics_fallback": fallback,
            }.items():
                if name == "load_model":
                    stack.enter_context(patch.object(model_xgb, name, side_effect=value))
                else:
                    stack.enter_context(patch.object(model_xgb, name, return_value=value))
            stack.enter_context(patch.object(model_xgb, "log_prediction"))
            stack.enter_context(patch.object(model_xgb, "vix_market_regime_filter", side_effect=lambda p, **kw: p))
            with contextlib.redirect_stdout(io.StringIO()):
                return model_xgb.compute_signals("ABBV")

    def test_suspended_model_falls_back_to_daily_when_metrics_unavailable(self):
        result = self.run_signal(None)
        self.assertEqual(result["intraday_probability_status"], "session_validation_excluded")
        self.assertIsNone(result["intraday_prob"])
        self.assertFalse(result["allow_intraday"])
        self.assertEqual(result["intraday_weight_used"], 0)
        self.assertEqual(result["final_prob"], .60)

    def test_suspended_model_can_use_validated_metrics_fallback(self):
        result = self.run_signal(.58)
        self.assertEqual(result["intraday_probability_status"], "validated_metrics_fallback")
        self.assertEqual(result["intraday_prob"], .58)
        self.assertTrue(result["allow_intraday"])
        self.assertGreater(result["intraday_weight_used"], 0)
        self.assertGreater(result["final_prob"], .58)
        self.assertLess(result["final_prob"], .60)
