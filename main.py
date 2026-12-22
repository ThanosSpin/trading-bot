# main.py
#!/usr/bin/env python
import time

from predictive_model.data_loader import (
    fetch_historical_data,
    fetch_latest_price,
    fetch_previous_close,
)
from market import is_market_open, is_extended_hours, debug_market, is_trading_day
from predictive_model.model_xgb import compute_signals
from strategy import (
    compute_strategy_decisions,
    funding_buy_is_valid,
    # reset_session_state,
    mark_session_buy,
    session_has_bought,
    session_earnings_opening_symbols,
    mark_session_sell,
    mark_session_flattened,
    mark_session_position_closed,
    mark_session_stop,
    mark_daily_profit_trimmed,
    apply_position_limits,
    exceptional_initial_exposure_pct,
    _effective_buy_threshold,
    _effective_sell_threshold,
    effective_entry_exit_thresholds,
    combine_artifact_decision_thresholds,
    apply_daily_loss_guard,
    apply_daily_profit_guard,
    load_session_state,
    save_session_state,
    record_broker_sell_fills,
)
from portfolio import PortfolioManager
from trader import execute_trade, get_margin_status, get_recent_filled_sells
from entry_policy import apply_entry_symbol_guard, is_new_entry_allowed
from funding_execution import prepare_funding_orders
from nvda_funding import cancel_orphaned_funding_sells
from earnings_opening import (
    apply_earnings_event_day_entry_gate,
    apply_earnings_opening_continuation,
    apply_earnings_opening_protective_exit,
)
from predictive_model.model_monitor import (
    get_monitor,
    evaluate_predictions,
)
from account_cache import account_cache
from config import (
    SYMBOL,
    BUY_THRESHOLD,
    SELL_THRESHOLD,
    INTRADAY_WEIGHT,
    SPY_SYMBOL,
    QQQ_SYMBOL,
    WEAK_PROB_THRESHOLD,
    WEAK_RATIO_THRESHOLD,
    SPY_ENTRY_THRESHOLD,
    SPY_EXIT_THRESHOLD,
    SPY_MUTUAL_EXCLUSIVE,
    MAX_POSITION_SIZE_PCT,
    EXTENDED_HOURS_TRADING_ENABLED,
    PAPER_TRADE_SYMBOLS,
    USE_LIVE_TRADING,
    PAPER_TRADE_NOTES,
    MARGIN_EMERGENCY_PROB_THRESH,
    LOGS_DIR,
)

from broker import (
    get_trading_api,
    get_active_env,
    verify_active_account,
)

from config import BASE_URL as CONFIG_BASE_URL
import os, csv
import pandas as pd
from datetime import datetime, timezone, time as dtime
import pytz

os.environ["TZ"] = "America/New_York"
time.tzset()

# Track previous shares per symbol to detect external position changes
# _prev_shares = {}


# ===============================================================
# ✅ Helper Function
# ===============================================================
def print_banner(title: str = "", width: int = 60, char: str = "=") -> None:
    """
    Print a clean section banner.

    Examples:
        print_banner("RUNTIME ENVIRONMENT CHECK")
        print_banner()
        print_banner(width=60)
        print_banner(char="-")
    """
    # ---------------------------------------------------------
    # Normalize inputs
    # ---------------------------------------------------------
    title = str(title or "").strip()

    try:
        width = int(width)
    except Exception:
        width = 60

    if width < 1:
        width = 60

    # Use only the first character if a longer string is passed
    char = str(char or "=")[0]

    # ---------------------------------------------------------
    # Build banner line
    # ---------------------------------------------------------
    line = char * width

    # ---------------------------------------------------------
    # Print output
    # - with title: blank line + line + title + line
    # - without title: just the separator line
    # ---------------------------------------------------------
    if title:
        print()
        print(line)
        print(title)
        print(line)
    else:
        print(line)


def verify_runtime_environment():
    bot_env = get_active_env()

    print_banner("RUNTIME ENVIRONMENT CHECK")

    print(f"BOT_ENV={bot_env}")
    print(f"USE_LIVE_TRADING={USE_LIVE_TRADING}")

    if bot_env not in ("paper", "live", "live2", "live3"):
        raise RuntimeError(f"Unsupported BOT_ENV={bot_env}")

    # Verify that the credentials actually connect
    # to the expected Alpaca account.
    account = verify_active_account()

    print(f"ALPACA ACCOUNT={account.id}")
    print(f"ACCOUNT STATUS={account.status}")
    print(f"EQUITY=${float(account.equity):,.2f}")
    print(f"CASH=${float(account.cash):,.2f}")

    print_banner()

    return account

    # ---------------------------------------------------------
    # Verify actual Alpaca account
    # ---------------------------------------------------------

    account = verify_active_account()

    print(f"ALPACA ACCOUNT={account.id}")
    print(f"ACCOUNT STATUS={account.status}")
    print(f"EQUITY=${float(account.equity):,.2f}")
    print(f"CASH=${float(account.cash):,.2f}")

    print_banner()

    return account


# ===============================================================
# ✅ FIXED: Signal history logger with new schema
# ===============================================================
def _ensure_signal_log_schema(path: str, columns: list) -> None:
    """Expand an existing signal CSV without discarding its historical rows."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return

    with open(path, "r", newline="") as source:
        reader = csv.DictReader(source)
        existing_columns = reader.fieldnames or []
        if existing_columns == columns:
            return
        rows = list(reader)

    temporary_path = f"{path}.schema.tmp"
    with open(temporary_path, "w", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def log_signal_snapshot(
    sym: str,
    sig: dict,
    final_prob=None,
    intraday_weight=None,
    diagnostics=None,
) -> None:
    """
    Log signal snapshot with flexible schema handling.
    Auto-creates headers based on signal dict keys.
    """
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        symU = str(sym).upper().strip()
        path = os.path.join(LOGS_DIR, f"signals_{symU}.csv")

        # Define expected columns in order
        columns = [
            "timestamp",
            "symbol",
            "price",
            "dailyprob",
            "intradayprob",
            "finalprob",
            "intradayweight",
            "intradaymodelused",
            "intradaydiagnosticmodelused",
            "intradayprobabilitystatus",
            "intradayqualityscore",
            "intradayvol",
            "intradaymom",
            "intradaylatestbartime",
            "intradaybarageminutes",
            "intradaydatasource",
            "intradaybarfresh",
            "extendedhoursmodelready",
            "intradaymomentumfresh",
            "intradaymomentumconfirmed",
            "intradaymomentumbars",
            "intradaymomentumstartbartime",
            "intradaymomentumfreshnessreason",
            "intradaymomentumsource",
            "intradaymomentumwindowminutes",
            "intradaymomentumcurrentprice",
            "intradaymomentumcurrentpricetime",
            "intradaymomentumreferenceprice",
            "intradaymomentumreferencetime",
            "marketsession",
            "intradayregime",  # ✅ NEW field
            "allowintraday",  # ✅ NEW field
            "buythreshold",
            "sellthreshold",
            "sessionreturn",
            "vwapdistance",
            "vwapslope2",
            "relativereturn4",
            "relativestrengthaccel",
            "relativesessionreturn",
            "relativemarketavailable",
            "volumetimeratio",
            "sessionvolumepace",
        ]

        _ensure_signal_log_schema(path, columns)
        file_exists = os.path.exists(path) and os.path.getsize(path) > 0
        diag = diagnostics or {}

        # Prepare row data
        row_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": symU,
            "price": sig.get("price"),
            "dailyprob": sig.get("daily_prob"),
            "intradayprob": sig.get("intraday_prob"),
            "finalprob": final_prob if final_prob is not None else sig.get("final_prob"),
            "intradayweight": intraday_weight if intraday_weight is not None else sig.get("intraday_weight"),
            "intradaymodelused": sig.get("intraday_model_used"),
            "intradaydiagnosticmodelused": sig.get(
                "intraday_diagnostic_model_used"
            ),
            "intradayprobabilitystatus": sig.get("intraday_probability_status"),
            "intradayqualityscore": sig.get("intraday_quality_score"),
            "intradayvol": sig.get("intraday_vol"),
            "intradaymom": sig.get("intraday_mom"),
            "intradaylatestbartime": sig.get("intraday_latest_bar_time"),
            "intradaybarageminutes": sig.get("intraday_bar_age_minutes"),
            "intradaydatasource": sig.get("intraday_bar_source"),
            "intradaybarfresh": sig.get("intraday_bar_fresh"),
            "extendedhoursmodelready": sig.get("extended_hours_model_ready"),
            "intradaymomentumfresh": sig.get("intraday_momentum_fresh"),
            "intradaymomentumconfirmed": sig.get("intraday_momentum_confirmed"),
            "intradaymomentumbars": sig.get("intraday_momentum_bars"),
            "intradaymomentumstartbartime": sig.get(
                "intraday_momentum_start_bar_time"
            ),
            "intradaymomentumfreshnessreason": sig.get(
                "intraday_momentum_freshness_reason"
            ),
            "intradaymomentumsource": sig.get("intraday_momentum_source"),
            "intradaymomentumwindowminutes": sig.get(
                "intraday_momentum_window_minutes"
            ),
            "intradaymomentumcurrentprice": sig.get(
                "intraday_momentum_current_price"
            ),
            "intradaymomentumcurrentpricetime": sig.get(
                "intraday_momentum_current_price_time"
            ),
            "intradaymomentumreferenceprice": sig.get(
                "intraday_momentum_reference_price"
            ),
            "intradaymomentumreferencetime": sig.get(
                "intraday_momentum_reference_time"
            ),
            "marketsession": sig.get("market_session"),
            "intradayregime": sig.get("intraday_regime"),  # ✅ NEW
            "allowintraday": sig.get("allow_intraday"),  # ✅ NEW
            "buythreshold": diag.get("buy_threshold"),
            "sellthreshold": diag.get("sell_threshold"),
            "sessionreturn": diag.get("session_return"),
            "vwapdistance": diag.get("vwap_distance"),
            "vwapslope2": diag.get("vwap_slope_2"),
            "relativereturn4": diag.get("relative_return_4"),
            "relativestrengthaccel": diag.get("relative_strength_accel"),
            "relativesessionreturn": diag.get("relative_session_return"),
            "relativemarketavailable": diag.get("relative_market_available"),
            "volumetimeratio": diag.get("volume_time_ratio"),
            "sessionvolumepace": diag.get("session_volume_pace"),
        }

        # Write to CSV
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)

            # Write header if new file
            if not file_exists:
                writer.writeheader()

            writer.writerow(row_data)
    except Exception as e:
        print(f"[WARN] log_signal_snapshot failed for {sym}: {e}")


def log_guard_decision_snapshot(decisions: dict) -> None:
    """Persist the final action and guard explanation for funnel analysis."""
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        path = os.path.join(LOGS_DIR, "guard_decisions.csv")
        columns = [
            "timestamp",
            "symbol",
            "action",
            "qty",
            "explain",
            "relative_momentum",
            "weak_market_guarded_entry",
            "entry_blocked",
            "risk_exit",
            "exit_reason",
        ]
        file_exists = os.path.exists(path) and os.path.getsize(path) > 0
        with open(path, "a", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=columns)
            if not file_exists:
                writer.writeheader()
            timestamp = datetime.now(timezone.utc).isoformat()
            for symbol, decision in (decisions or {}).items():
                decision = decision or {}
                writer.writerow(
                    {
                        "timestamp": timestamp,
                        "symbol": str(symbol).upper(),
                        "action": decision.get("action"),
                        "qty": decision.get("qty"),
                        "explain": decision.get("explain"),
                        "relative_momentum": bool(
                            decision.get("relative_momentum", False)
                        ),
                        "weak_market_guarded_entry": bool(
                            decision.get("weak_market_guarded_entry", False)
                        ),
                        "entry_blocked": bool(decision.get("entry_blocked", False)),
                        "risk_exit": decision.get("risk_exit"),
                        "exit_reason": decision.get("exit_reason"),
                    }
                )
    except Exception as exc:
        print(f"[WARN] log_guard_decision_snapshot failed: {exc}")


# ===============================================================
# Fetch Predictions for All Symbols (USING compute_signals)
# ===============================================================
def get_predictions(symbols, debug=True):
    predictions = {}
    diagnostics = {}

    for sym in symbols:
        print(f"\n🔍 Fetching signals for {sym}...")

        sig = compute_signals(
            sym,
            lookback_minutes=2400,
            intraday_weight=INTRADAY_WEIGHT,
            resample_to="15min",
        )

        if sig is None:
            print(f"[WARN] compute_signals returned None for {sym}, skipping.")
            continue

        # ✅ DEBUG
        print(
            f"[MAIN] {sym} regime={sig.get('intraday_regime')} "
            f"model={sig.get('intraday_model_used') or sig.get('intraday_diagnostic_model_used')} "
            f"ip={sig.get('intraday_prob')} "
            f"probability_status={sig.get('intraday_probability_status')} "
            f"allow_intraday={sig.get('allow_intraday')}"
        )

        if debug:
            print(f"\n[DEBUG] {sym} Signals Summary")
            print("------------------------------------")
            print(f"Daily rows:         {sig.get('daily_rows')}")
            print(
                f"Intraday rows:      {sig.get('intraday_rows')}  "
                f"(before trim: {sig.get('intraday_before')})"
            )
            print(f"Daily prob:         {sig.get('daily_prob')}")
            print(f"Intraday prob:      {sig.get('intraday_prob')}")
            print(f"Final combined prob:{sig.get('final_prob')}")
            print(f"Intraday regime:    {sig.get('intraday_regime')}")
            print(f"Allow intraday:     {sig.get('allow_intraday')}")
            print("------------------------------------\n")

        daily_prob = sig.get("daily_prob")
        intraday_prob = sig.get("intraday_prob")
        q = sig.get("intraday_quality_score")
        allow_intraday = bool(sig.get("allow_intraday"))

        # Base weight from config
        base_w = float(INTRADAY_WEIGHT)

        # Compute adaptive weight
        if (
            allow_intraday
            and intraday_prob is not None
            and daily_prob is not None
            and q is not None
        ):
            # Clamp q into [0,1]
            q = max(0.0, min(float(q), 1.0))

            # Example: low quality → 0.5, high quality → base_w (e.g. 0.65)
            # You can tweak 0.5 as your minimum intraday weight.
            min_w = 0.325
            w = min_w + (base_w - min_w) * q
        else:
            # If intraday not allowed or missing, fall back to daily-only
            w = 0.0

        model_used = str(sig.get("intraday_model_used") or "").strip().lower()
        symU = str(sym).upper().strip()

        # Temporary production soft-guard:
        # NVDA intraday_mr looked directionally useful but poorly calibrated,
        # so cap its influence and let the daily model dominate.
        if symU == "NVDA" and model_used == "intraday_mr":
            old_w = float(w)
            w = min(old_w, 0.20)
            print(
                f"[PROD GUARD] {symU}: intraday_mr weight capped "
                f"{old_w:.3f} -> {w:.3f}"
            )

        if daily_prob is None and (
            intraday_prob is None or not allow_intraday
        ):
            print(f"[WARN] Invalid prediction for {sym}, skipping.")
            f"reasons={sig.get('failure_reasons')} "
            f"daily_rows={sig.get('daily_rows')} intraday_rows={sig.get('intraday_rows')} "
            f"model_used={sig.get('intraday_model_used')}"
            continue

        # Fallbacks if one side missing
        if daily_prob is None and allow_intraday:
            final_prob = float(intraday_prob)
        elif daily_prob is None:
            final_prob = None
        elif intraday_prob is None or not allow_intraday or w == 0.0:
            final_prob = float(daily_prob)
        else:
            daily_prob = float(daily_prob)
            intraday_prob = float(intraday_prob)
            final_prob = (1 - w) * daily_prob + w * intraday_prob

        print(
            f"[COMBINE] {sym}: daily={daily_prob} intraday={intraday_prob} "
            f"q={q} allow_intraday={allow_intraday} w={w:.3f} -> final={final_prob:.3f}"
        )

        predictions[sym] = final_prob

        daily_prediction = sig.get("daily_prediction")
        intraday_prediction = sig.get("intraday_prediction")
        daily_threshold = (
            daily_prediction.get("decision_threshold")
            if isinstance(daily_prediction, dict)
            else None
        )
        intraday_threshold = (
            intraday_prediction.get("decision_threshold")
            if isinstance(intraday_prediction, dict)
            else None
        )
        threshold_info = combine_artifact_decision_thresholds(
            sym, daily_threshold, intraday_threshold, w
        )

        active_model_predictions = []
        if daily_prob is not None:
            active_model_predictions.append(daily_prediction)
        if (
            intraday_prob is not None
            and w > 0.0
            and isinstance(intraday_prediction, dict)
        ):
            active_model_predictions.append(intraday_prediction)

        movement_expected = None
        if active_model_predictions and all(
            isinstance(prediction, dict)
            and "movement_expected" in prediction
            for prediction in active_model_predictions
        ):
            movement_expected = any(
                bool(prediction.get("movement_expected"))
                for prediction in active_model_predictions
            )

        cost_aware_threshold = bool(active_model_predictions) and all(
            isinstance(prediction, dict)
            and str(prediction.get("threshold_metric", "")).startswith("cost_aware_")
            for prediction in active_model_predictions
        )

        session_return = None
        try:
            previous_close = fetch_previous_close(sym)
            if previous_close is not None:
                current_price = float(sig.get("price") or 0.0)
                if previous_close > 0 and current_price > 0:
                    session_return = (current_price - previous_close) / previous_close
                    print(
                        f"[SESSION RETURN] {sym}: prev_close={previous_close:.2f} "
                        f"price={current_price:.2f} return={session_return:.2%}"
                    )
        except Exception as exc:
            print(f"[SESSION RETURN] {sym}: unavailable ({exc})")

        print(
            f"[THRESHOLD] {sym}: source={threshold_info['threshold_source']} "
            f"daily={daily_threshold} intraday={intraday_threshold} w={w:.3f} "
            f"raw={threshold_info['raw_decision_threshold']:.3f} "
            f"entry_floor={threshold_info['threshold_floor']:.3f} "
            f"class_boundary={threshold_info['decision_threshold']:.3f} "
            f"cost_aware={cost_aware_threshold} "
            f"movement_expected={movement_expected}"
        )

        diagnostics[sym] = {
            "daily_prob": sig.get("daily_prob"),
            "intraday_prob": sig.get("intraday_prob"),
            "final_prob": final_prob,
            # base config weight (for reference)
            "intraday_weight_base": sig.get("intraday_weight"),
            # adaptive weight actually used when mixing
            "intraday_weight_used": w,
            "intraday_model_used": sig.get("intraday_model_used"),
            "intraday_diagnostic_model_used": sig.get(
                "intraday_diagnostic_model_used"
            ),
            "intraday_probability_status": sig.get(
                "intraday_probability_status"
            ),
            "intraday_quality_score": sig.get("intraday_quality_score"),
            "intraday_vol": sig.get("intraday_vol"),
            "intraday_mom": sig.get("intraday_mom"),
            "intraday_latest_bar_time": sig.get("intraday_latest_bar_time"),
            "intraday_bar_age_minutes": sig.get("intraday_bar_age_minutes"),
            "intraday_bar_source": sig.get("intraday_bar_source"),
            "intraday_bar_fresh": sig.get("intraday_bar_fresh"),
            "extended_hours_model_ready": sig.get(
                "extended_hours_model_ready"
            ),
            "intraday_momentum_fresh": sig.get("intraday_momentum_fresh"),
            "intraday_momentum_confirmed": sig.get(
                "intraday_momentum_confirmed"
            ),
            "intraday_momentum_bars": sig.get("intraday_momentum_bars"),
            "intraday_momentum_start_bar_time": sig.get(
                "intraday_momentum_start_bar_time"
            ),
            "intraday_momentum_freshness_reason": sig.get(
                "intraday_momentum_freshness_reason"
            ),
            "intraday_momentum_source": sig.get("intraday_momentum_source"),
            "intraday_momentum_window_minutes": sig.get(
                "intraday_momentum_window_minutes"
            ),
            "intraday_momentum_current_price": sig.get(
                "intraday_momentum_current_price"
            ),
            "intraday_momentum_current_price_time": sig.get(
                "intraday_momentum_current_price_time"
            ),
            "pyramid_yahoo_price_fresh": sig.get("pyramid_yahoo_price_fresh"),
            "pyramid_yahoo_price_age_seconds": sig.get(
                "pyramid_yahoo_price_age_seconds"
            ),
            "intraday_momentum_reference_price": sig.get(
                "intraday_momentum_reference_price"
            ),
            "intraday_momentum_reference_time": sig.get(
                "intraday_momentum_reference_time"
            ),
            "market_session": sig.get("market_session"),
            "intraday_regime": sig.get("intraday_regime"),
            "allow_intraday": sig.get("allow_intraday"),
            "intraday_volume": sig.get("intraday_volume"),
            "intraday_volume_ratio": sig.get("intraday_volume_ratio"),
            "vwap_distance": sig.get("vwap_distance"),
            "vwap_slope_2": sig.get("vwap_slope_2"),
            "vwap_slope_4": sig.get("vwap_slope_4"),
            "above_vwap": sig.get("above_vwap"),
            "volume_time_ratio": sig.get("volume_time_ratio"),
            "volume_time_ratio_source": sig.get("volume_time_ratio_source"),
            "session_volume_pace": sig.get("session_volume_pace"),
            "relative_return_1": sig.get("relative_return_1"),
            "relative_return_2": sig.get("relative_return_2"),
            "relative_return_4": sig.get("relative_return_4"),
            "relative_return_4_source": sig.get("relative_return_4_source"),
            "relative_strength_accel": sig.get("relative_strength_accel"),
            "relative_session_return": sig.get("relative_session_return"),
            "relative_vwap_strength": sig.get("relative_vwap_strength"),
            "relative_market_available": sig.get("relative_market_available"),
            "price": sig.get("price"),
            "session_return": session_return,
            "daily_movement_expected": (
                daily_prediction.get("movement_expected")
                if isinstance(daily_prediction, dict)
                else None
            ),
            "intraday_movement_expected": (
                intraday_prediction.get("movement_expected")
                if isinstance(intraday_prediction, dict)
                else None
            ),
            "movement_expected": movement_expected,
            "cost_aware_threshold": cost_aware_threshold,
            **threshold_info,
        }
        entry_threshold, exit_threshold = effective_entry_exit_thresholds(sym, diagnostics)
        diagnostics[sym]["buy_threshold"] = entry_threshold
        diagnostics[sym]["sell_threshold"] = exit_threshold

        # Persist the exact production-adjusted probability, threshold, and
        # confirmation evidence used by the decision cycle.
        log_signal_snapshot(
            sym,
            sig,
            final_prob=final_prob,
            intraday_weight=w,
            diagnostics=diagnostics[sym],
        )

    # ✅ EVALUATE PAST PREDICTIONS (monitoring)
    print("\n📊 Evaluating past predictions...")

    for sym in symbols:
        for mode in ["daily", "intraday_mr", "intraday_mom"]:
            try:
                result = evaluate_predictions(symbol=sym, mode=mode, lookback_days=7)

                if result.get("sample_size", 0) > 5:  # Only show if enough data
                    print(
                        f"  ✅ {sym}/{mode}: {result['sample_size']} samples, "
                        f"accuracy={result['accuracy']:.2%}, "
                        f"brier={result['brier_score']:.4f}"
                    )
            except Exception as e:
                # Silent fail for evaluation errors
                pass

    return predictions, diagnostics


# ===============================================================
# Cycle Summary
# ===============================================================
def print_cycle_summary(decisions):
    buys = [s for s, d in decisions.items() if d.get("action") == "buy"]
    sells = [s for s, d in decisions.items() if d.get("action") == "sell"]
    holds = [s for s, d in decisions.items() if d.get("action") == "hold"]

    core_buy = next((s for s in buys if s in ("NVDA", "AAPL")), None)

    # ✅ Use cache instead of creating new PM
    cash = account_cache.get_account().get("cash", 0.0)

    print(
        f"📊 Cycle Summary | "
        f"BUY: {len(buys)} | "
        f"SELL: {len(sells)} | "
        f"HOLD: {len(holds)} | "
        f"Core BUY: {core_buy or '-'} | "
        f"Cash: ${cash:,.2f}"
    )


def print_signal_diagnostics(decisions, diagnostics):
    print("🔍 SIGNAL DIAGNOSTICS")

    def fmt(x, n=3):
        try:
            return "NA" if x is None else f"{float(x):.{n}f}"
        except:
            return "NA"

    def fmt_div(x):
        try:
            return "NA" if x is None else f"{float(x):.3f}"
        except:
            return "NA"

    decisions = decisions or {}
    diagnostics = diagnostics or {}

    for sym, d in decisions.items():
        sig = diagnostics.get(sym, {}) or {}
        dp = sig.get("daily_prob")
        ip = sig.get("intraday_prob")
        fp = sig.get("final_prob")
        w = sig.get("intraday_weight_used")  # adaptive weight from compute_signals
        if w is None:
            w = sig.get("intraday_weight_base")  # fallback to config weight if missing
        model_used = sig.get("intraday_model_used") or sig.get("model")
        vol = sig.get("intraday_vol")
        mom = sig.get("intraday_mom")
        q = sig.get("intraday_quality_score")

        div = fmt_div(ip - dp) if dp is not None and ip is not None else "NA"
        action = d.get("action", "hold").upper()

        # ---------------------------------------------------------
        # Effective thresholds used by strategy.py
        # ---------------------------------------------------------
        buy_thr, sell_thr = effective_entry_exit_thresholds(sym, diagnostics)

        # 🔥 VR FIX: intraday_vol / daily_vol
        vr = "NA"
        df_daily = None
        if vol is not None:
            try:
                df_daily = fetch_historical_data(sym, period="1mo", interval="1d")
                if df_daily is not None and len(df_daily) >= 20:
                    daily_close = df_daily["Close"]
                    daily_close = (
                        daily_close.iloc[:, 0]
                        if isinstance(daily_close, pd.DataFrame)
                        else daily_close
                    )
                    daily_rets = daily_close.pct_change().dropna()
                    daily_vol = (
                        float(daily_rets.std()) if len(daily_rets) >= 5 else 0.0024
                    )
                    vr = f"{vol/daily_vol:.2f}" if daily_vol > 0 else "NA"
            except:
                vr = f"{vol/0.0024:.1f}"  # fallback

        # ── Temporary NVDA volume debug ──────────────────────────────
        if sym == "NVDA":
            try:
                if df_daily is None:
                    df_daily = fetch_historical_data(sym, period="1mo", interval="1d")
                _vol_series = df_daily["Volume"]
                if isinstance(_vol_series, pd.DataFrame):
                    _vol_series = _vol_series.iloc[:, 0]
                _today_vol = float(_vol_series.iloc[-1])
                _avg_vol_mean = float(_vol_series.iloc[:-1].tail(20).mean())
                _avg_vol_median = float(_vol_series.iloc[:-1].tail(20).median())
                _vr_mean = _today_vol / _avg_vol_mean if _avg_vol_mean > 0 else 0
                _vr_median = _today_vol / _avg_vol_median if _avg_vol_median > 0 else 0
                print(
                    f"[DEBUG NVDA VOL] today={_today_vol:,.0f}  "
                    f"20d_avg(mean)={_avg_vol_mean:,.0f} ratio={_vr_mean:.2f}  |  "
                    f"20d_avg(median)={_avg_vol_median:,.0f} ratio={_vr_median:.2f}"
                )
            except Exception as _e:
                print(f"[DEBUG NVDA VOL] failed: {_e}")
        # ─────────────────────────────────────────────────────────────

        print(
            f"  {sym:<5} D={fmt(dp)} I={fmt(ip)} Δ={div} W={fmt(w):>5} → F={fmt(fp)} "
            f"| buy>={buy_thr:.3f} sell<={sell_thr:.3f} "
            f"| q={fmt(q):>4} vol={fmt(vol,5)} mom={fmt(mom,4)} vr={vr} "
            f"| intraday_bar={sig.get('intraday_latest_bar_time') or 'NA'} "
            f"age={fmt(sig.get('intraday_bar_age_minutes'), 1)}m "
            f"bar_source={sig.get('intraday_bar_source') or 'NA'} "
            f"bar_fresh={sig.get('intraday_bar_fresh')} "
            f"extended_model_ready={sig.get('extended_hours_model_ready')} "
            f"mom_fresh={sig.get('intraday_momentum_fresh')} "
            f"mom_confirmed={sig.get('intraday_momentum_confirmed')} "
            f"mom_source={sig.get('intraday_momentum_source')} "
            f"mom_window={fmt(sig.get('intraday_momentum_window_minutes'), 1)}m "
            f"session={sig.get('market_session')} "
            f"| regime={sig.get('intraday_regime')} | model={model_used} "
            f"| probability_status={sig.get('intraday_probability_status')} "
            f"| diagnostic_model={sig.get('intraday_diagnostic_model_used')} | {action}"
        )
        if sig.get("intraday_momentum_current_price_time") or sig.get(
            "intraday_momentum_reference_time"
        ):
            print(
                f"    [MOMENTUM POINTS] current="
                f"{sig.get('intraday_momentum_current_price')}@"
                f"{sig.get('intraday_momentum_current_price_time') or 'NA'} "
                f"reference={sig.get('intraday_momentum_reference_price')}@"
                f"{sig.get('intraday_momentum_reference_time') or 'NA'} "
                f"confirmed={sig.get('intraday_momentum_confirmed')}"
            )
        if (
            sig.get("relative_market_available")
            or str(sig.get("relative_return_4_source", "")).startswith(
                "yfinance_1m_prepost"
            )
        ):
            print(
                f"    [RELATIVE] {sym}: "
                f"session_vs_SPY={fmt(sig.get('relative_session_return'), 4)} "
                f"rel_60m={fmt(sig.get('relative_return_4'), 4)} "
                f"rel_60m_source={sig.get('relative_return_4_source')} "
                f"accel={fmt(sig.get('relative_strength_accel'), 4)} "
                f"VWAP={fmt(sig.get('vwap_distance'), 4)} "
                f"VWAP_slope_2={fmt(sig.get('vwap_slope_2'), 4)} "
                f"VWAP_slope={fmt(sig.get('vwap_slope_4'), 4)} "
                f"volume_time={fmt(sig.get('volume_time_ratio'), 2)} "
                f"volume_source={sig.get('volume_time_ratio_source')}"
            )
        if (
            sig.get("intraday_momentum_source") == "yfinance_1m_prepost"
            or sig.get("volume_time_ratio_source") == "extended_session_neutral"
        ):
            print(
                f"    [PYRAMID DATA] price={fmt(sig.get('price'), 4)} "
                f"yahoo_price_fresh={sig.get('pyramid_yahoo_price_fresh')} "
                f"yahoo_price_age={fmt(sig.get('pyramid_yahoo_price_age_seconds'), 1)}s "
                f"rel_60m={fmt(sig.get('relative_return_4'), 4)} "
                f"rel_source={sig.get('relative_return_4_source')} "
                f"volume_time={fmt(sig.get('volume_time_ratio'), 2)} "
                f"volume_source={sig.get('volume_time_ratio_source')}"
            )


# ===============================================================
# Close-time de-risk
# ===============================================================
NY_TZ = pytz.timezone("America/New_York")


def apply_close_time_derisk(
    decisions,
    diagnostics,
    margin_status,
    gain_trim_early=0.03,  # +3% before hard_close
    gain_trim_late=0.015,  # +1.5% after hard_close
    loss_limit_pct_close=-0.015,  # -1.5% daily loss limit
):
    now_ny = datetime.now(timezone.utc).astimezone(NY_TZ)
    close_cutoff = dtime(15, 30)
    hard_close = dtime(15, 50)

    print(
        f"[CLOSE-TIME DERISK] now={now_ny.time()} "
        f"gain_trim_early={gain_trim_early:.2%} "
        f"gain_trim_late={gain_trim_late:.2%} "
        f"loss_limit_pct_close={loss_limit_pct_close:.2%}"
    )

    # Only run this guard after close_cutoff.
    if now_ny.time() < close_cutoff:
        print("[CLOSE-TIME DERISK] Not applied (before close_cutoff).")
        return decisions

    # ---------------------------------------------------------
    # Broker account status
    # ---------------------------------------------------------
    # Keep margin_status for diagnostics only.
    #
    # Do NOT suppress a close-time risk exit merely because
    # trading_blocked=True. Closing an existing long position is
    # risk-reducing, so let the broker accept/reject the order.
    #
    # Legacy PDT fields such as "remaining" are intentionally
    # not used here.

    trading_blocked = bool((margin_status or {}).get("trading_blocked", False))

    if trading_blocked:
        print(
            "[CLOSE-TIME DERISK] WARNING: "
            "broker reports trading_blocked=true. "
            "Risk-reducing SELL decisions will still be generated; "
            "broker will determine whether the order is permitted."
        )

    any_triggered = False

    for sym, d in list(decisions.items()):
        # Only consider positions we might hold or buy
        if d.get("action") not in ("buy", "hold"):
            continue

        diag = diagnostics.get(sym, {}) or {}
        final_prob = diag.get("final_prob")
        daily_prob = diag.get("daily_prob")

        pm = PortfolioManager(sym)
        pm.refresh_live()
        shares = float(pm.data.get("shares", 0.0) or 0.0)
        avg_price = float(pm.data.get("avg_price", 0.0) or 0.0)
        last_price = float(fetch_latest_price(sym) or 0.0)

        if shares <= 0 or avg_price <= 0 or last_price <= 0:
            print(f"[CLOSE-TIME DERISK] {sym}: skipped (no valid shares/price).")
            continue

        unrealized_pct = (last_price - avg_price) / avg_price

        strong_signal = (
            final_prob is not None
            and final_prob >= 0.60
            and (daily_prob is None or daily_prob >= 0.55)
        )

        # ------------------------
        # 1) Daily loss limit
        # ------------------------
        hit_daily_loss = (
            loss_limit_pct_close is not None and unrealized_pct <= loss_limit_pct_close
        )

        # ------------------------
        # 2) Gain trimming (existing logic)
        # ------------------------
        should_trim_gain = False
        if unrealized_pct >= gain_trim_early and not strong_signal:
            should_trim_gain = True
        if (
            now_ny.time() >= hard_close
            and unrealized_pct >= gain_trim_late
            and not strong_signal
        ):
            should_trim_gain = True

        # Decide whether to SELL
        if not hit_daily_loss and not should_trim_gain:
            print(
                f"[CLOSE-TIME DERISK] Not triggered for {sym}: "
                f"unrealized={unrealized_pct:.2%}, strong_signal={strong_signal}."
            )
            continue

        # If daily loss hit: we want to flatten; if gain trimming: partial de-risk
        if hit_daily_loss:
            qty = int(shares)  # full position exit for daily loss
            reason = f"Close-time daily loss SELL: {unrealized_pct:.2%} <= {loss_limit_pct_close:.2%}"
        else:
            qty = max(1, int(shares * 0.5))  # keep your half-trim behavior
            reason = f"Close-time gain trim: up {unrealized_pct:.2%}"

        decisions[sym] = {
            "action": "sell",
            "qty": qty,
            "explain": reason,
            "priority_rank": 0,
            "exit_reason": (
                "close_time_loss" if hit_daily_loss else "close_time_gain_trim"
            ),
        }
        if hit_daily_loss:
            decisions[sym]["risk_exit"] = "close_time_loss"
        mark_session_flattened(sym)
        any_triggered = True
        print(f"🕒 CLOSE-TIME DERISK OVERRIDE: {sym} -> SELL {qty} | {reason}")

    if not any_triggered:
        print("[CLOSE-TIME DERISK] No symbols met loss/gain criteria this cycle.")

    return decisions


def apply_portfolio_weak_guard(
    decisions,
    diagnostics=None,
    loss_limit=None,  # set to None if you don't want absolute
    loss_limit_pct=-0.02,  # use percentage by default (e.g. -2.0%)
    strong_cut=0.80,
):
    """
    Block weak/marginal BUYs when portfolio is down more than the loss limit today.
    If loss_limit_pct is provided (negative), use percentage of equity; otherwise
    fall back to absolute loss_limit in dollars.

    Allow only strong signals (final_prob >= strong_cut).
    """
    diagnostics = diagnostics or {}

    # Get account info from cache
    acct = account_cache.get_account() or {}
    equity = float(acct.get("equity", 0.0) or 0.0)
    last_equity = float(acct.get("last_equity", equity) or equity)
    pnl_today = equity - last_equity
    pnl_today_pct = pnl_today / last_equity if last_equity > 0 else 0.0

    print(
        f"[PNL TODAY] equity={equity:.2f} last_equity={last_equity:.2f} "
        f"pnl_today={pnl_today:.2f} ({pnl_today_pct:.2%})"
    )

    # Decide trigger
    if loss_limit_pct is not None:
        print(
            f"[PORTFOLIO WEAK GUARD] pnl_today_pct={pnl_today_pct:.2%} "
            f"loss_limit_pct={loss_limit_pct:.2%} strong_cut={strong_cut:.2f}"
        )
        triggered = pnl_today_pct <= loss_limit_pct
    elif loss_limit is not None:
        print(
            f"[PORTFOLIO WEAK GUARD] pnl_today={pnl_today:.2f} "
            f"loss_limit={loss_limit:.2f} strong_cut={strong_cut:.2f}"
        )
        triggered = pnl_today <= loss_limit
    else:
        # No limits specified → guard disabled
        print("[PORTFOLIO WEAK GUARD] Disabled (no loss limits set).")
        return decisions

    if not triggered:
        print("[PORTFOLIO WEAK GUARD] Not triggered (pnl_today above limit).")
        return decisions

    print("[PORTFOLIO WEAK GUARD] Triggered: screening BUYs by strength.")
    for sym, d in list(decisions.items()):
        if d.get("action") != "buy" or int(d.get("qty", 0)) <= 0:
            continue

        diag = diagnostics.get(sym, {}) or {}
        fp = diag.get("final_prob")
        if fp is None:
            fp = diag.get("daily_prob")

        # If no prob info, treat as weak and block
        if fp is None:
            prev_explain = d.get("explain", "")
            decisions[sym] = {
                "action": "hold",
                "qty": 0,
                "explain": (
                    f"{sym} BUY blocked by portfolio weak guard "
                    f"(no prob, pnl_today={pnl_today:.2f} ({pnl_today_pct:.2%})). "
                    f"{prev_explain}"
                ),
                "priority_rank": d.get("priority_rank", 999),
            }
            continue

        fp = float(fp)
        # Only allow if very strong
        if fp < strong_cut:
            prev_explain = d.get("explain", "")
            decisions[sym] = {
                "action": "hold",
                "qty": 0,
                "explain": (
                    f"{sym} BUY blocked by portfolio weak guard "
                    f"(final_prob={fp:.3f} < {strong_cut:.3f}, "
                    f"pnl_today={pnl_today:.2f} ({pnl_today_pct:.2%})). "
                    f"{prev_explain}"
                ),
                "priority_rank": d.get("priority_rank", 999),
            }
        else:
            print(
                f"[PORTFOLIO WEAK GUARD] Allowing strong BUY {sym}: "
                f"final_prob={fp:.3f} >= {strong_cut:.3f}"
            )

    return decisions


# ===============================================================
# Execute decisions (clean & safe)
# ===============================================================
def execute_decisions(decisions, diagnostics=None):
    """
    Execute SELLs first (to free capital), then BUYs.

    Supports flags from strategy.py:
      - recalc_all_in=True        -> recompute qty from live cash after SELLs
      - recalc_after_sells=True   -> recompute qty using remaining cash after higher-priority buys
      - priority_rank=int         -> lower rank executes first (1 before 2)
    """
    diagnostics = diagnostics or {}

    def _entry_reason(decision):
        explain = str(decision.get("explain", "")).lower()
        if decision.get("earnings_opening_continuation"):
            return "earnings_opening_continuation"
        if decision.get("confirmed_rebuy"):
            return "confirmed_rebuy"
        if decision.get("nvda_guarded_momentum"):
            return "nvda_guarded_momentum"
        if decision.get("relative_momentum"):
            return "relative_momentum"
        if decision.get("pyramid"):
            return "pyramid"
        if decision.get("recalc_all_in") or decision.get("recalc_after_sells"):
            return "rotation"
        if "rebuy" in explain or "same-day" in explain:
            return "rebuy"
        if "dip-buy" in explain:
            return "dip_buy"
        return "ordinary"

    def _exit_reason(decision):
        if decision.get("exit_reason"):
            return str(decision["exit_reason"])
        if decision.get("risk_exit"):
            return str(decision["risk_exit"])
        explain = str(decision.get("explain", "")).lower()
        if "rotation" in explain or "rotate" in explain or "sold to fund" in explain:
            return "rotation"
        if "profit" in explain or "gain trim" in explain:
            return "profit_trim"
        if "close-time" in explain:
            return "close_time_derisk"
        if "stop" in explain:
            return "stop"
        return "model_exit"

    def _attribution(sym, decision, action, shares_before, price):
        diag = diagnostics.get(sym, {}) or {}
        enriched = dict(decision)
        entry_threshold, exit_threshold = effective_entry_exit_thresholds(sym, diagnostics)
        enriched.update(
            {
                "model_used": diag.get("intraday_model_used") or diag.get("model") or "daily",
                "regime": diag.get("intraday_regime") or "daily",
                "entry_reason": _entry_reason(decision) if action == "buy" else "",
                "exit_reason": _exit_reason(decision) if action == "sell" else "",
                "decision_probability": diag.get("final_prob"),
                "buy_threshold": entry_threshold,
                "sell_threshold": exit_threshold,
                "position_value_before": float(shares_before or 0.0) * float(price or 0.0),
            }
        )
        return enriched

    def _get_live_account_cash(proxy_symbol: str = "NVDA") -> float:
        # cash is account-level; any symbol PM works, proxy_symbol is just a handle
        try:
            pm_cash = PortfolioManager(proxy_symbol)
            pm_cash.refresh_live()
            return float(pm_cash.data.get("cash", 0.0))
        except Exception:
            # fallback to SPY proxy
            try:
                pm_cash = PortfolioManager("SPY")
                pm_cash.refresh_live()
                return float(pm_cash.data.get("cash", 0.0))
            except Exception:
                return 0.0

    def _fmt(x, n=3):
        try:
            return "NA" if x is None else f"{float(x):.{n}f}"
        except Exception:
            return "NA"

    def _print_probabilities_with_thresholds(sym: str) -> None:
        sig = diagnostics.get(sym, {}) or {}

        dp = sig.get("daily_prob")
        ip = sig.get("intraday_prob")
        fp = sig.get("final_prob")
        w_used = sig.get("intraday_weight_used") or sig.get("intraday_weight_base")
        regime = sig.get("intraday_regime")
        model_used = sig.get("intraday_model_used") or sig.get("model")

        buy_thr, sell_thr = effective_entry_exit_thresholds(sym, diagnostics)

        print(
            f"Probabilities: D={_fmt(dp)} I={_fmt(ip)} F={_fmt(fp)} "
            f"| BUY>={buy_thr:.3f} SELL<={sell_thr:.3f} "
            f"| regime={regime} | model={model_used} | w={_fmt(w_used)}"
        )

    # Later portfolio, earnings, and close-time guards can invalidate a
    # destination after strategy planning. Reconcile funding before any SELL.
    decisions = cancel_orphaned_funding_sells(decisions)
    if any(d.get("funding_sell") and d.get("action") == "sell" for d in decisions.values()):
        account_cache.invalidate()
        funding_cash = float((account_cache.get_account() or {}).get("cash", 0.0) or 0.0)
        funding_prices = {}
        funding_positions = {}
        for symbol in decisions:
            pm = PortfolioManager(symbol)
            pm.refresh_live()
            funding_positions[symbol] = float(pm.data.get("shares", 0.0) or 0.0)
            funding_prices[symbol] = float(fetch_latest_price(symbol) or 0.0)

        def _funding_limit(symbol, decision, qty, cash):
            return apply_position_limits(
                qty, funding_prices[symbol], cash, symbol,
                current_position_value=max(0.0, funding_positions[symbol]) * funding_prices[symbol],
                is_pyramid=bool(decision.get("pyramid")),
                is_confirmed_rebuy=bool(decision.get("confirmed_rebuy")),
                initial_exposure_pct=decision.get("initial_exposure_pct"),
            )

        decisions = prepare_funding_orders(
            decisions, cash=funding_cash, prices=funding_prices, positions=funding_positions,
            validate_buy=lambda symbol, decision: (
                (funding_positions[symbol] <= 0 or decision.get("pyramid"))
                and funding_buy_is_valid(symbol, decision, diagnostics)
            ),
            limit_buy=_funding_limit, cash_fraction=float(MAX_POSITION_SIZE_PCT),
        )

    sell_syms = [
        s
        for s, d in decisions.items()
        if d.get("action") == "sell" and int(d.get("qty", 0)) > 0
    ]

    buy_syms = [
        s
        for s, d in decisions.items()
        if d.get("action") == "buy" and int(d.get("qty", 0)) > 0
    ]

    hold_syms = [
        s
        for s, d in decisions.items()
        if d.get("action") not in ("buy", "sell") or int(d.get("qty", 0)) <= 0
    ]

    any_sell_filled = False
    sell_failed = set()

    # ✅ Fetch account state ONCE at the beginning
    account_cache.invalidate()  # Force fresh data for this cycle
    account_state = account_cache.get_account()
    remaining_cash = account_state.get("cash", 0.0)

    # -------------------------
    # PASS 1: SELLs
    # -------------------------
    for sym in sell_syms:
        decision = decisions[sym]
        qty = int(decision.get("qty", 0))
        explain = decision.get("explain", "")

        pm = PortfolioManager(sym)
        decision_diag = diagnostics.get(sym, {}) or {}
        yahoo_price = decision_diag.get("intraday_momentum_current_price")
        yahoo_price_fresh = (
            decision_diag.get("intraday_momentum_source") == "yfinance_1m_prepost"
            and decision_diag.get("pyramid_yahoo_price_fresh") is True
        )
        if yahoo_price_fresh and yahoo_price is not None and float(yahoo_price) > 0:
            price = float(yahoo_price)
            price_source = (
                "Yahoo 1m extended @ "
                f"{decision_diag.get('intraday_momentum_current_price_time') or 'timestamp unavailable'} "
                f"(age={decision_diag.get('pyramid_yahoo_price_age_seconds')}s)"
            )
        else:
            price = fetch_latest_price(sym)
            price_source = "fetch_latest_price fallback"

        print(f"\n--- {sym} Decision ---")
        print(
            f"Action: SELL | Qty: {qty} | Price: {price} | "
            f"Source: {price_source}"
        )
        print(f"Reason: {explain}")
        _print_probabilities_with_thresholds(sym)

        if price is None or qty <= 0:
            print(f"[WARN] {sym} invalid sell input, skipping.")
            sell_failed.add(sym)
            continue

        # Snapshot the broker position before submission so the execution log
        # records the actual pre-fill position rather than a post-fill refresh.
        pm.refresh_live()
        shares_before = float(pm.data.get("shares", 0.0) or 0.0)
        filled_qty, filled_price = execute_trade("sell", qty, sym, decision=decision)

        if not filled_qty:
            print(f"[WARN] {sym} SELL not filled.")
            sell_failed.add(sym)
            continue

        any_sell_filled = True
        account_cash = _get_live_account_cash(proxy_symbol=sym)
        pm._apply(
            "sell",
            filled_price,
            filled_qty,
            account_cash=account_cash,
            decision=_attribution(
                sym, decision, "sell", shares_before, filled_price
            ),
        )
        mark_session_sell(sym)
        if decision.get("exit_reason") == "daily_profit_guard":
            mark_daily_profit_trimmed(sym)
        if decision.get("risk_exit"):
            mark_session_stop(sym, decision["risk_exit"])
        pm.refresh_live()
        if float(pm.data.get("shares", 0.0) or 0.0) <= 0:
            mark_session_position_closed(sym)
        save_session_state()
        print(f"Updated Snapshot (cash + {sym} position): ${pm.value():.2f}")

    # An unresolved cancellation can still fill later. Defer all BUYs until
    # broker reconciliation rather than treating its partial fill as settled.
    if any(decisions[sym].get("execution_pending") for sym in sell_syms):
        print("[WARN] BUY batch deferred: a SELL order is still unresolved.")
        return

    # -------------------------
    # Refresh cash after SELLs
    # -------------------------
    account_cache.invalidate()
    global_cash_after_sells = _get_live_account_cash(proxy_symbol="NVDA")
    remaining_cash = global_cash_after_sells

    # -------------------------
    # PASS 2: BUYs (priority order)
    # -------------------------
    def _buy_sort_key(sym: str):
        d = decisions.get(sym, {})
        # priority_rank: 1 executes before 2, etc.
        # if missing, default to 999 so it runs after priority buys
        return int(d.get("priority_rank", 999))

    buy_syms_sorted = sorted(buy_syms, key=_buy_sort_key)

    for sym in buy_syms_sorted:
        decision = decisions[sym]
        explain = decision.get("explain", "") or ""
        decision_diag = diagnostics.get(sym, {}) or {}
        yahoo_price_fresh = decision_diag.get("pyramid_yahoo_price_fresh") is True
        if (
            decision.get("pyramid")
            and decision_diag.get("intraday_momentum_source")
            == "yfinance_1m_prepost"
            and not yahoo_price_fresh
        ):
            print(
                f"[PYRAMID PRICE GUARD] {sym}: Yahoo 1m price is not fresh "
                "enough for sizing; skipping BUY."
            )
            continue
        price = (
            float(decision_diag["intraday_momentum_current_price"])
            if yahoo_price_fresh
            else fetch_latest_price(sym)
        )

        print(f"\n--- {sym} Decision ---")
        print(f"Action: BUY | Price: {price}")
        print(f"Reason: {explain}")
        _print_probabilities_with_thresholds(sym)

        if price is None or price <= 0:
            print(f"[WARN] No valid price for {sym}, skipping.")
            continue

        qty = int(decision.get("qty", 0))

        # Flag-based recompute (preferred, no string matching)
        recalc_all_in = bool(decision.get("recalc_all_in", False))
        recalc_after_sells = bool(decision.get("recalc_after_sells", False))
        initial_exposure_pct = decision.get("initial_exposure_pct")
        if initial_exposure_pct is None:
            initial_exposure_pct = exceptional_initial_exposure_pct(
                sym,
                (diagnostics.get(sym, {}) or {}).get("final_prob", 0.0),
                diagnostics,
            )
        else:
            initial_exposure_pct = float(initial_exposure_pct)

        # Use refreshed actual cash, never planned sale proceeds. Failed or
        # partial funding sales reduce affordability instead of inflating size.
        remaining_cash = min(remaining_cash, max(0.0, _get_live_account_cash(proxy_symbol=sym)))
        pm = PortfolioManager(sym)
        pm.refresh_live()
        shares_before = float(pm.data.get("shares", 0.0) or 0.0)
        if not is_new_entry_allowed(sym):
            continue
        if decision.get("funding_sources") and not funding_buy_is_valid(sym, decision, diagnostics):
            continue
        original_cap = int(decision.get("max_buy_qty", qty))
        if recalc_all_in or recalc_after_sells:
            qty = int(remaining_cash // price)
        if "max_buy_qty" in decision:
            qty = min(qty, original_cap)
        qty = min(qty, int(max(0.0, remaining_cash) // price))
        qty = apply_position_limits(
            qty, price, remaining_cash, sym,
            current_position_value=max(0.0, shares_before) * price,
            is_pyramid=bool(decision.get("pyramid")),
            is_confirmed_rebuy=bool(decision.get("confirmed_rebuy", False)),
            # Pyramid orders use their dedicated total-position ceiling; the
            # 30% initial-entry cap applies only to opening a new position.
            initial_exposure_pct=(
                None if decision.get("pyramid") else initial_exposure_pct
            ),
        )

        if qty <= 0:
            print("[INFO] BUY skipped — insufficient cash.")
            continue

        pm = PortfolioManager(sym)
        # Capture the position immediately before the order. Refreshing after
        # the fill and then applying the fill would count the execution twice.
        pm.refresh_live()
        shares_before = float(pm.data.get("shares", 0.0) or 0.0)
        filled_qty, filled_price = execute_trade("buy", qty, sym, decision=decision)

        if not filled_qty:
            print(f"[WARN] {sym} BUY not filled.")
            if decision.get("execution_pending"):
                break
            continue

        account_cash = _get_live_account_cash(proxy_symbol=sym)
        pm._apply(
            "buy",
            filled_price,
            filled_qty,
            account_cash=account_cash,
            decision=_attribution(
                sym, decision, "buy", shares_before, filled_price
            ),
        )
        mark_session_buy(
            sym,
            is_pyramid=bool(decision.get("pyramid", False)),
            entry_reason=_entry_reason(decision),
        )
        print(f"Updated Portfolio Value for {sym}: ${pm.value():.2f}")

        # update remaining cash after successful buy
        remaining_cash = _get_live_account_cash(proxy_symbol=sym)
        if decision.get("execution_pending"):
            print("[WARN] Remaining BUYs deferred: an order is still unresolved.")
            break

    # -------------------------
    # PASS 3: HOLD prints
    # -------------------------
    for sym in hold_syms:
        decision = decisions[sym]
        decision_diag = diagnostics.get(sym, {}) or {}
        yahoo_price = decision_diag.get("intraday_momentum_current_price")
        yahoo_price_fresh = (
            decision_diag.get("intraday_momentum_source") == "yfinance_1m_prepost"
            and decision_diag.get("pyramid_yahoo_price_fresh") is True
        )
        if yahoo_price_fresh and yahoo_price is not None and float(yahoo_price) > 0:
            price = float(yahoo_price)
            price_source = (
                "Yahoo 1m extended @ "
                f"{decision_diag.get('intraday_momentum_current_price_time') or 'timestamp unavailable'} "
                f"(age={decision_diag.get('pyramid_yahoo_price_age_seconds')}s)"
            )
        else:
            price = fetch_latest_price(sym)
            price_source = "fetch_latest_price fallback"
        print(f"\n--- {sym} Decision ---")
        print(
            f"Action: HOLD | Qty: 0 | Price: {price} | "
            f"Source: {price_source}"
        )
        print(f"Reason: {decision.get('explain', '')}")
        _print_probabilities_with_thresholds(sym)
        print("[INFO] HOLD — No trade executed.")


# ===============================================================
# Orchestrator
# ===============================================================
def process_all_symbols(symbols):
    symbols = symbols if isinstance(symbols, list) else [symbols]
    symbols = [s.upper() for s in symbols]

    spy_sym = SPY_SYMBOL.upper()

    # Core universe = configured symbols WITHOUT SPY
    core_symbols = [s for s in symbols if s != spy_sym]

    # ----------------------------
    # Step 0: Detect manual / external sells -> update session_state
    # ----------------------------
    # detect_external_sells(core_symbols)

    # ----------------------------
    # Step 1: Predictions for core stocks
    # ----------------------------
    predictions, diagnostics = get_predictions(core_symbols, debug=False)

    if not predictions:
        print("[INFO] No valid predictions available. Stopping.")
        return

    # ----------------------------
    # Step 1b: Always fetch weak-market ETF predictions so held ETF exits
    # remain monitored and QQQ can serve as the second-priority candidate.
    # ----------------------------
    etf_syms = [spy_sym, QQQ_SYMBOL.upper()]
    etf_preds, etf_diag = get_predictions(etf_syms, debug=False)
    predictions.update(etf_preds)
    diagnostics.update(etf_diag)
    for etf_sym in etf_syms:
        if etf_sym not in etf_preds:
            print(f"[WARN] Could not get valid prediction for {etf_sym} this cycle.")

    # ----------------------------
    # Step 2: Strategy logic
    # ----------------------------
    symbols_for_strategy = list(predictions.keys())
    decisions = compute_strategy_decisions(
        predictions,
        symbols=symbols_for_strategy,
        diagnostics=diagnostics,
    )

    if not isinstance(decisions, dict):
        raise RuntimeError(
            "compute_strategy_decisions() must return a decisions dictionary; "
            f"received {type(decisions).__name__}"
        )

    # Predictions and risk management continue for every symbol, while new
    # live entries are limited by the environment-specific entry allowlist.
    decisions = apply_entry_symbol_guard(decisions)

    # ✅ NEW: portfolio-level weak guard
    decisions = apply_portfolio_weak_guard(
        decisions,
        diagnostics=diagnostics,
        loss_limit=-40.0,  # your chosen -40$
        strong_cut=0.75,  # only very strong signals allowed on bad days
    )

    # On a configured earnings day, ordinary model, breakout, rotation, and
    # rebuy paths may not bypass the dedicated five-minute event checks. The
    # continuation function below can replace this HOLD after confirmation.
    decisions = apply_earnings_event_day_entry_gate(decisions)

    # Earnings continuation path. This independent event path
    # runs after the broad weak-market model guard because it requires its own
    # five-minute SPY-relative, VWAP, breakout, and volume confirmations. The
    # allowlist and normal execution/risk sizing still apply.
    decisions = apply_earnings_opening_continuation(
        decisions,
        diagnostics,
        already_bought_symbols=[
            symbol for symbol in core_symbols if session_has_bought(symbol)
        ],
    )
    decisions = apply_entry_symbol_guard(decisions)
    decisions = apply_earnings_opening_protective_exit(
        decisions,
        session_earnings_opening_symbols(),
    )

    # Daily loss guard for existing positions (fires intraday)
    decisions = apply_daily_loss_guard(decisions, diagnostics, loss_limit_pct=-0.015)

    # Daily profit guard (intraday; trims 50% at +2%)
    decisions = apply_daily_profit_guard(decisions, diagnostics)

    # Close-time de-risk (for gain - loss trimming)
    try:
        margin_status = get_margin_status() or {}
        if not isinstance(margin_status, dict):
            print("[WARN] Unexpected margin status; using empty status.")
            margin_status = {}
    except Exception as e:
        print(f"[WARN] Could not fetch margin status for close-time de-risk: {e}")
        margin_status = {}

    decisions = apply_close_time_derisk(decisions, diagnostics, margin_status)

    # ============================================================
    # Emergency signal deterioration exit
    # ============================================================

    for sym in core_symbols:
        sig_prob = predictions.get(sym)

        if sig_prob is None:
            continue

        if sig_prob >= MARGIN_EMERGENCY_PROB_THRESH:
            continue

        pm = PortfolioManager(sym)
        pm.refresh_live()

        shares = int(float(pm.data.get("shares", 0) or 0))

        if shares <= 0:
            continue

        decisions[sym] = {
            "action": "sell",
            "qty": shares,
            "explain": (
                f"🚨 EMERGENCY EXIT: "
                f"prob_up={sig_prob:.3f} < "
                f"{MARGIN_EMERGENCY_PROB_THRESH:.3f}"
            ),
            "priority_rank": 0,
            "exit_reason": "emergency_signal_exit",
        }

        print(
            f"🚨 EMERGENCY SELL OVERRIDE: "
            f"{sym} shares={shares} "
            f"prob_up={sig_prob:.3f}"
        )

    # Momentum freshness is diagnostic and only activates momentum-specific
    # guards; it must not impose a blanket BUY hold when other entry guards pass.
    for sym, decision in decisions.items():
        if str(decision.get("action", "")).lower() != "buy":
            continue
        signal_diag = diagnostics.get(sym, {}) or {}
        if signal_diag.get("intraday_momentum_confirmed") is not True:
            print(
                f"[MOMENTUM] {sym} BUY not blocked by missing 45-90m confirmation; "
                f"state={signal_diag.get('intraday_momentum_freshness_reason')}"
            )

    log_guard_decision_snapshot(decisions)

    print("\n================== DECISIONS ==================")
    for sym, d in decisions.items():
        print(f"{sym}: {d['action'].upper()} {d['qty']} — {d['explain']}")
    print("================================================\n")

    # ----------------------------
    # Step 3: Execute trades
    # ----------------------------
    execute_decisions(decisions, diagnostics=diagnostics)

    # ----------------------------
    # Step 4: Execute Cycle Summary
    # ----------------------------
    print("\n================== CYCLE SUMMARY ==================")
    print_cycle_summary(decisions)
    print("================================================\n")

    # ----------------------------
    # Step 5: Execute Signal Diagnostics
    # ----------------------------
    print_signal_diagnostics(decisions, diagnostics)


# def detect_external_sells(symbols):
#     """Detect positions closed outside bot decisions (e.g. manual dashboard sells)."""
#     global _prev_shares
#     print(f"[DEBUG] detect_external_sells called for: {symbols}")

#     for sym in symbols:
#         pm = PortfolioManager(sym)
#         pm.refresh_live()
#         shares = float(pm.data.get("shares", 0.0) or 0.0)

#         prev = _prev_shares.get(sym, 0.0)
#         print(f"[DEBUG] {sym}: prev_shares={prev}, current_shares={shares}")

#         # If previous > 0 and now 0, treat as an external sell
#         if prev > 0 and shares == 0:
#             print(f"[SESSION] Detected external SELL for {sym} (prev={prev}, now={shares})")
#             mark_session_sell(sym)

#         _prev_shares[sym] = shares

# ================================================================================
# PORTFOLIO RECONCILIATION
# ================================================================================


def reconcile_portfolio_state(symbol: str, verbose: bool = False):
    """
    Treat Alpaca as the source of truth. Refresh local portfolio state,
    record a broker-confirmed external full close, and ensure the local
    snapshot matches the broker before strategy decisions run.
    """
    result = {
        "drift_detected": False,
        "local_shares": 0.0,
        "alpaca_shares": 0.0,
        "corrected": False,
    }

    try:
        symbol = symbol.upper()
        pm = PortfolioManager(symbol)

        # Read saved state FIRST: this lets us recognize a full external close.
        local_shares = float(pm.data.get("shares", 0.0) or 0.0)
        local_avg_price = float(pm.data.get("avg_price", 0.0) or 0.0)

        # Query Alpaca directly after invalidating cached data.
        account_cache.invalidate()
        pos = account_cache.get_position(symbol)

        alpaca_shares = float(getattr(pos, "qty", 0.0) or 0.0)
        alpaca_avg_price = float(getattr(pos, "avg_entry_price", 0.0) or 0.0)

        result["local_shares"] = local_shares
        result["alpaca_shares"] = alpaca_shares

        print(
            f"[RECON DEBUG] {symbol}: "
            f"saved_local={local_shares:g}, "
            f"alpaca={alpaca_shares:g}"
        )

        # A previously held local position is now completely gone at Alpaca.
        if local_shares > 0 and alpaca_shares == 0:
            result["drift_detected"] = True

            pm.data["shares"] = 0.0
            pm.data["avg_price"] = 0.0
            pm.save()

            mark_session_sell(symbol)
            result["corrected"] = True

            print(
                f"[SESSION] External full SELL recorded: {symbol} "
                f"(local={local_shares:g}, Alpaca=0)"
            )
            return result

        # Any other quantity / average-price mismatch: Alpaca wins.
        if abs(local_shares - alpaca_shares) > 1e-9 or (
            alpaca_shares > 0 and abs(local_avg_price - alpaca_avg_price) > 1e-9
        ):
            result["drift_detected"] = True

            pm.data["shares"] = alpaca_shares
            pm.data["avg_price"] = alpaca_avg_price if alpaca_shares > 0 else 0.0
            pm.save()

            result["corrected"] = True

            print(
                f"[RECON] {symbol}: local position synchronized "
                f"to Alpaca ({alpaca_shares:g} shares)."
            )
        elif verbose:
            print(f"[RECON] {symbol}: already synchronized.")

        # Refresh after saving so in-memory data agrees with the saved snapshot.
        pm.refresh_live()

        return result

    except Exception as e:
        print(f"[RECON ERROR] {symbol}: {e}")
        return result


def reconcile_all_symbols(symbols: list, verbose: bool = False):
    print_banner("🔄 PORTFOLIO RECONCILIATION", width=60)
    """
    Reconcile portfolio state for all symbols.

    Returns:
        dict: Summary of reconciliation results
    """
    results = {"total": len(symbols), "drifts_detected": 0, "corrected": 0, "failed": 0}

    for sym in symbols:
        result = reconcile_portfolio_state(sym, verbose=verbose)

        if result["drift_detected"]:
            results["drifts_detected"] += 1
        if result["corrected"]:
            results["corrected"] += 1

    print("\nReconciliation complete:")
    print(f"  Total symbols: {results['total']}")
    print(f"  Drifts detected: {results['drifts_detected']}")
    print(f"  Auto-corrected: {results['corrected']}")
    print_banner()

    return results


def verify_trading_config():
    """
    Verify trading configuration on startup.
    Shows which symbols are live vs paper.
    """
    print_banner("🔧 TRADING CONFIGURATION")

    bot_env = get_active_env()
    if bot_env == "paper":
        global_mode = "PAPER TRADING"
    elif USE_LIVE_TRADING:
        global_mode = "LIVE TRADING"
    else:
        global_mode = "SIMULATION"

    print(f"\n📊 Global Mode: {global_mode}")

    if bot_env == "paper":
        print(f"\n🧪 Paper Trading Symbols:")
        for symbol in SYMBOL:
            print(f"   🧪 {symbol} → PAPER")

            if symbol in PAPER_TRADE_NOTES:
                notes = PAPER_TRADE_NOTES[symbol]
                print(f"      Reason: {notes.get('reason', 'N/A')}")
                print(f"      Review: {notes.get('review_date', 'N/A')}")

    elif USE_LIVE_TRADING:
        print(f"\n✅ Live Trading Symbols:")
        for symbol in SYMBOL:
            if symbol.upper() not in [s.upper() for s in PAPER_TRADE_SYMBOLS]:
                print(f"   🟢 {symbol} → LIVE")

        if PAPER_TRADE_SYMBOLS:
            print(f"\n📝 Paper Trading Symbols:")
            for symbol in PAPER_TRADE_SYMBOLS:
                print(f"   📝 {symbol} → PAPER ONLY")

                if symbol in PAPER_TRADE_NOTES:
                    notes = PAPER_TRADE_NOTES[symbol]
                    print(f"      Reason: {notes.get('reason', 'N/A')}")
                    print(f"      Review: {notes.get('review_date', 'N/A')}")

    else:
        print(f"\n📝 All symbols in simulation mode:")
        for symbol in SYMBOL:
            print(f"   📝 {symbol}")

    print_banner()



# ===============================================================
# Entry Point
# ===============================================================
def reconcile_recent_sell_fills(symbols):
    """Apply and durably record broker SELL fills from today's NY session."""
    recent_sells = get_recent_filled_sells(symbols)
    changed = record_broker_sell_fills(recent_sells)
    if changed:
        # Persist broker reconciliation immediately. If this process exits
        # before the normal end-of-cycle save, the same fills must not be
        # replayed by the next cron invocation.
        save_session_state()
    return changed


def main():
    verify_runtime_environment()
    symbols = SYMBOL if isinstance(SYMBOL, list) else [SYMBOL]
    verify_trading_config()

    # reset_session_state()

    # 1) Load previous session state (buys/sells/sell_times) from disk
    load_session_state()

    reconcile_recent_sell_fills(symbols)

    # Wait for confirmation if live trading
    bot_env = get_active_env()

    if bot_env in ("live", "live2", "live3"):
        print(f"⚠️  Starting {bot_env.upper()} trading in 5 seconds...")
        print("   Press Ctrl+C to abort")
        time.sleep(5)

    elif bot_env == "paper":
        print("🧪 Starting PAPER order execution in 3 seconds...")
        print("   Orders will be sent to Alpaca paper account")
        time.sleep(3)

    print("🚀 Trading bot started\n")

    # Always show market diagnostics first
    print("\n🔧 Running market diagnostics...")
    debug_market()

    # Optional market-hours guard
    force_run_closed = os.getenv("FORCE_RUN_CLOSED", "0") == "1"
    session_open = is_market_open() or (
        EXTENDED_HOURS_TRADING_ENABLED and is_extended_hours()
    )
    if not force_run_closed and not session_open:
        print("⏳ Market is closed. Exiting.")
        return

    if force_run_closed:
        print("⚠️ FORCE_RUN_CLOSED=1 -> bypassing market-hours guard for this run")

    # margin Display
    try:
        margin = get_margin_status()
        if margin:
            equity = margin.get("equity", 0.0)
            bp = margin.get("buying_power", 0.0)
            multiplier = margin.get("multiplier", None)
            blocked = bool(margin.get("trading_blocked", False))

            print("📊 Margin / Buying Power Status:")
            print(f"Equity:        ${equity:.2f}")
            print(f"Buying Power:  ${bp:.2f}")
            print(f"Multiplier:    {multiplier if multiplier is not None else 'N/A'}")
            print(f"Trading Blocked: {blocked}")
            print("--------------------------------------")
        else:
            print("📊 Margin / Buying Power Status: unable to fetch.")
    except Exception:
        pass

    print("\n🔄 Reconciling portfolios with Alpaca...")
    try:
        reconcile_all_symbols(symbols, verbose=False)
    except Exception as e:
        print(f"⚠️ Reconciliation failed — skipping trading cycle: {e}")
        save_session_state()
        return

    try:
        process_all_symbols(symbols)
    finally:
        save_session_state()


if __name__ == "__main__":
    main()
