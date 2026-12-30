from typing import Dict, List, Optional
import pandas as pd

from entry_policy import is_new_entry_allowed
import numpy as np
import pytz
import json, os
from datetime import datetime as _dt, timezone, timedelta
from config import (
    ENV_NAME,
    BOT_ENV,
    BUY_THRESHOLD,
    SELL_THRESHOLD,
    STOP_LOSS,
    RISK_FRACTION,
    SPY_SYMBOL,
    QQQ_SYMBOL,
    WEAK_MARKET_ETF_SYMBOLS,
    PRICE_WEAK_THRESHOLD,
    WEAK_PROB_THRESHOLD,
    WEAK_RATIO_THRESHOLD,
    PRICE_WEAK_RATIO_THRESHOLD,
    WEAK_MARKET_GUARDED_ENTRY_EQUITY_PCT,
    LAST_HOUR_BUY_BUFFER,
    FINAL_15_MIN_BUY_BUFFER,
    TRAIL_ACTIVATE,
    SPY_ENTRY_THRESHOLD,
    SPY_EXIT_THRESHOLD,
    SPY_MUTUAL_EXCLUSIVE,
    SPY_RISK_FRACTION,
    QQQ_ENTRY_THRESHOLD,
    QQQ_EXIT_THRESHOLD,
    QQQ_RISK_FRACTION,
    TRAIL_STOP,
    MARGIN_TIERING_ENABLED,
    MARGIN_EMERGENCY_STOP,
    RS_MARGIN,
    MAX_POSITION_SIZE_PCT,
    CASH_CAP,
    MAX_POSITION_SIZE_DOLLARS,
    INITIAL_POSITION_EQUITY_PCT,
    EXCEPTIONAL_INITIAL_POSITION_EQUITY_PCT,
    EXCEPTIONAL_ENTRY_MIN_VOLUME_TIME_RATIO,
    CONFIRMED_REBUY_POSITION_EQUITY_PCT,
    CONFIRMED_REBUY_MIN_VOLUME_TIME_RATIO,
    CORE_CONFIRMED_POSITION_EQUITY_PCT,
    OTHER_CONFIRMED_POSITION_EQUITY_PCT,
    CORE_CONFIRMED_POSITION_SYMBOLS,
    CONFIRMED_PYRAMID_MIN_VOLUME_TIME_RATIO,
    CONFIRMED_LOSS_EXIT_PCT,
    EARLY_WARNING_EXIT_MIN_RETURN_PCT,
    EARLY_WARNING_EXIT_REQUIRED_SIGNALS,
    EARLY_WARNING_EXIT_CONFIRM_CYCLES,
    TREND_PROTECTED_SELL_ENABLED,
    TREND_PROTECTED_SELL_MIN_PROBABILITY,
    DIP_BUY_ENABLED,
    DIP_BUY_THRESHOLD,
    DIP_BUY_MIN_PROB,
    PYRAMID_THRESHOLD,
    MAX_LOSS_PER_TRADE,
    MAX_LOSS_ACCOUNT_EQUITY_PCT,
    MAX_LOSS_PER_POSITION_PCT,
    AAPL_BUY_THRESHOLD,
    AAPL_SELL_THRESHOLD,
    GUARDED_MOMENTUM_SYMBOLS,
    GUARDED_MOMENTUM_MIN_PROBABILITY_FLOOR,
    GUARDED_MOMENTUM_AAPL_MIN_PROBABILITY,
    GUARDED_MOMENTUM_MIN_RELATIVE_SESSION,
    GUARDED_MOMENTUM_MIN_RELATIVE_60M,
    GUARDED_MOMENTUM_MIN_VOLUME_TIME_RATIO,
    GUARDED_MOMENTUM_LOW_VOLUME_SIZE_MULTIPLIER,
    OVERBOUGHT_RSI_THRESHOLD,
    OVERBOUGHT_MAX_VWAP_DISTANCE,
    NVDA_GUARDED_MOMENTUM_ENTRY_ENABLED,
    NVDA_MOMENTUM_FINAL_PROB_MIN,
    NVDA_MOMENTUM_MIN_RELATIVE_SESSION,
    NVDA_MOMENTUM_MIN_RELATIVE_60M,
    NVDA_MOMENTUM_MIN_VOLUME_TIME_RATIO,
    NVDA_MOMENTUM_INITIAL_POSITION_EQUITY_PCT,
    REBUY_COOLDOWN_MINUTES,
    ALLOW_SAME_DAY_REBUY,
    USE_ARTIFACT_THRESHOLDS,
    ARTIFACT_THRESHOLD_FALLBACK,
    MODEL_ENTRY_BUFFER,
    MODEL_EXIT_BUFFER,
    COST_AWARE_BUY_FLOOR,
    COST_AWARE_SELL_CEILING,
    COST_AWARE_MIN_HYSTERESIS,
    MODEL_PYRAMID_BUFFER,
    MODEL_FULL_PYRAMID_BUFFER,
    DAILY_ONLY_PYRAMID_ENABLED,
    DAILY_ONLY_PYRAMID_MAX_PRICE_AGE_SECONDS,
    EXTENDED_HOURS_MAX_INTRADAY_BAR_AGE_MINUTES,
    MODEL_MIN_CLASS_BOUNDARY,
    AAPL_MODEL_MIN_CLASS_BOUNDARY,
    BUY_SESSION_RETURN_FLOOR,
    CORE_ENTRY_MIN_VOLUME_TIME_RATIO,
    MR_REVERSAL_ENTRY_ENABLED,
    MR_REVERSAL_PROB_BUFFER,
    MR_REVERSAL_MIN_MOMENTUM,
    MR_REVERSAL_MIN_RELATIVE_ACCEL,
    MR_REVERSAL_MIN_RELATIVE_60M,
    MR_REVERSAL_MIN_VOLUME_TIME_RATIO,
    MR_REVERSAL_CONFIRM_CYCLES,
    MR_REVERSAL_INITIAL_POSITION_EQUITY_PCT,
    SPY_USE_ARTIFACT_THRESHOLDS,
    SPY_MODEL_ENTRY_BUFFER,
    SPY_MODEL_EXIT_BUFFER,
    PROFIT_TRIGGER_PCT,
    PROFIT_FLOOR_ACTIVATE_PCT,
    PROFIT_FLOOR_MIN_LOCK_PCT,
    PROFIT_FLOOR_TRAIL_PCT,
    ROTATION_MIN_EDGE,
    MAX_NEW_SECONDARY_BUYS_PER_CYCLE,
    MAX_NEW_SECONDARY_BUYS_WITH_NVDA,
    MAX_PYRAMID_ADDITIONS,
    POST_STOP_REBUY_COOLDOWN_MINUTES,
    RELATIVE_MOMENTUM_ENTRY_ENABLED,
)
from portfolio import PortfolioManager
from predictive_model.data_loader import (
    fetch_historical_data,
    fetch_latest_price,
    fetch_fresh_pyramid_price,
    fetch_previous_close,
)
from account_cache import account_cache
from nvda_funding import plan_entry_funding, cancel_orphaned_funding_sells

NY_TZ = pytz.timezone("America/New_York")
# ---------------------------------------------------------
# Session state - tracks per-symbol activity within one trading day.
# main.py calls reset_session_state() at bot startup each day.
# ---------------------------------------------------------
_session_state: dict = {
    "session_date": None,  # New York trading date (YYYY-MM-DD)
    "cash_cap_starting_cash": None,  # Cash captured on first bot cycle
    "buys": set(),  # symbols bought at least once today
    "sells": set(),  # symbols sold at least once today
    "flattened": set(),  # symbols force-flattened near close today
    "buy_times": {},  # sym -> datetime of last buy (UTC)
    "sell_times": {},
    "soft_stops": {},  # NEW: sym -> ISO timestamp of last soft stop today
    "processed_sell_order_ids": set(),
    "pyramid_counts": {},
    "last_pyramid_times": {},
    "stop_exits": {},
    "deterioration_exit_counts": {},
    "daily_profit_trimmed": set(),
    "mr_reversal_counts": {},
    "earnings_opening_buys": set(),
}

SESSION_ENV = str(BOT_ENV).strip().lower()

if SESSION_ENV not in {"live", "live2", "live3", "paper"}:
    raise RuntimeError(f"Invalid BOT_ENV for session state: {BOT_ENV!r}")

SESSION_STATE_PATH = os.path.join(
    os.path.dirname(__file__),
    f"session_state_{SESSION_ENV}.json",
)


def reset_session_state():
    """Call once at bot startup each trading day."""
    _session_state["session_date"] = _dt.now(NY_TZ).date().isoformat()
    _session_state["cash_cap_starting_cash"] = None
    _session_state["buys"].clear()
    _session_state["sells"].clear()
    _session_state["flattened"].clear()
    _session_state["buy_times"].clear()
    _session_state["sell_times"].clear()
    _session_state["soft_stops"].clear()
    _session_state["processed_sell_order_ids"].clear()
    _session_state["pyramid_counts"].clear()
    _session_state["last_pyramid_times"].clear()
    _session_state["stop_exits"].clear()
    _session_state["deterioration_exit_counts"].clear()
    _session_state["daily_profit_trimmed"].clear()
    _session_state["mr_reversal_counts"].clear()
    _session_state["earnings_opening_buys"].clear()
    print("[SESSION] Session state reset for new trading day.")


def load_session_state():
    global _session_state
    try:
        if os.path.exists(SESSION_STATE_PATH):
            with open(SESSION_STATE_PATH, "r") as f:
                data = json.load(f)

            current_session_date = _dt.now(NY_TZ).date().isoformat()
            saved_session_date = data.get("session_date")
            if saved_session_date != current_session_date:
                print(
                    "[SESSION] New NY trading date detected: "
                    f"saved={saved_session_date or 'legacy/unknown'} "
                    f"current={current_session_date}. Resetting session state."
                )
                reset_session_state()
                save_session_state()
                return

            _session_state["session_date"] = current_session_date
            starting_cash = data.get("cash_cap_starting_cash")
            _session_state["cash_cap_starting_cash"] = (
                max(0.0, float(starting_cash)) if starting_cash is not None else None
            )

            _session_state["buys"] = set(data.get("buys", []))
            _session_state["sells"] = set(data.get("sells", []))
            _session_state["flattened"] = set(data.get("flattened", []))

            _session_state["buy_times"] = {
                k: _dt.fromisoformat(v) for k, v in data.get("buy_times", {}).items()
            }
            _session_state["sell_times"] = {
                k: _dt.fromisoformat(v) for k, v in data.get("sell_times", {}).items()
            }

            _session_state["soft_stops"] = data.get("soft_stops", {})
            _session_state["processed_sell_order_ids"] = set(
                data.get("processed_sell_order_ids", [])
            )
            _session_state["pyramid_counts"] = {
                str(k).upper(): int(v)
                for k, v in data.get("pyramid_counts", {}).items()
            }
            _session_state["last_pyramid_times"] = {
                str(k).upper(): _dt.fromisoformat(v)
                for k, v in data.get("last_pyramid_times", {}).items()
            }
            _session_state["stop_exits"] = data.get("stop_exits", {})
            _session_state["deterioration_exit_counts"] = {
                str(k).upper(): int(v)
                for k, v in data.get("deterioration_exit_counts", {}).items()
            }
            _session_state["daily_profit_trimmed"] = set(
                str(sym).upper() for sym in data.get("daily_profit_trimmed", [])
            )
            _session_state["mr_reversal_counts"] = {
                str(k).upper(): int(v)
                for k, v in data.get("mr_reversal_counts", {}).items()
            }
            _session_state["earnings_opening_buys"] = set(
                data.get("earnings_opening_buys", [])
            )
            print(f"[SESSION] Loaded state from {SESSION_STATE_PATH}")
    except Exception as e:
        print(f"[WARN] Failed to load session_state: {e}")


def save_session_state():
    try:
        data = {
            "session_date": (
                _session_state.get("session_date") or _dt.now(NY_TZ).date().isoformat()
            ),
            "cash_cap_starting_cash": _session_state.get("cash_cap_starting_cash"),
            "buys": list(_session_state["buys"]),
            "sells": list(_session_state["sells"]),
            "flattened": list(_session_state["flattened"]),
            "buy_times": {
                k: v.isoformat() for k, v in _session_state["buy_times"].items()
            },
            "sell_times": {
                k: v.isoformat() for k, v in _session_state["sell_times"].items()
            },
            "soft_stops": _session_state["soft_stops"],
            "processed_sell_order_ids": list(
                _session_state["processed_sell_order_ids"]
            ),
            "pyramid_counts": _session_state["pyramid_counts"],
            "last_pyramid_times": {
                k: v.isoformat()
                for k, v in _session_state["last_pyramid_times"].items()
            },
            "stop_exits": _session_state["stop_exits"],
            "deterioration_exit_counts": _session_state["deterioration_exit_counts"],
            "daily_profit_trimmed": list(_session_state["daily_profit_trimmed"]),
            "mr_reversal_counts": _session_state["mr_reversal_counts"],
            "earnings_opening_buys": list(_session_state["earnings_opening_buys"]),
        }
        with open(SESSION_STATE_PATH, "w") as f:
            json.dump(data, f)
        print(f"[SESSION] Saved state to {SESSION_STATE_PATH}")
        return True
    except Exception as e:
        print(f"[WARN] Failed to save session_state: {e}")
        return False


def record_broker_sell_fills(fills):
    changed = False
    for fill in fills:
        order_id = str(fill["id"])
        symbol = str(fill["symbol"]).upper()

        if order_id in _session_state["processed_sell_order_ids"]:
            continue

        sold_at = fill.get("filled_at")

        if not mark_session_sell(symbol, sold_at=sold_at):
            continue

        _session_state["processed_sell_order_ids"].add(order_id)
        changed = True

        print(
            f"[SESSION] Broker SELL recorded: "
            f"{symbol}, qty={fill['filled_qty']}, order={order_id}"
        )

    return changed


def mark_session_buy(
    sym: str,
    is_pyramid: bool = False,
    entry_reason: str = None,
):
    sym = sym.upper()
    _session_state["buys"].add(sym)
    _session_state["buy_times"][sym] = _dt.now(timezone.utc)
    if entry_reason == "earnings_opening_continuation":
        _session_state["earnings_opening_buys"].add(sym)
    if is_pyramid:
        _session_state["pyramid_counts"][sym] = (
            int(_session_state["pyramid_counts"].get(sym, 0)) + 1
        )
        _session_state["last_pyramid_times"][sym] = _dt.now(timezone.utc)


def session_has_bought(sym: str) -> bool:
    """Return whether this environment already bought the symbol today."""
    return str(sym).upper() in _session_state["buys"]


def session_earnings_opening_symbols():
    """Return symbols entered by the event-opening strategy today."""
    return set(_session_state["earnings_opening_buys"])


def mark_session_position_closed(sym: str):
    """Reset per-position pyramid state only after the broker position is flat."""
    sym = sym.upper()
    _session_state["pyramid_counts"].pop(sym, None)
    _session_state["last_pyramid_times"].pop(sym, None)
    _session_state["daily_profit_trimmed"].discard(sym)


def session_profit_trimmed(sym: str) -> bool:
    return str(sym).upper() in _session_state["daily_profit_trimmed"]


def mark_daily_profit_trimmed(sym: str):
    _session_state["daily_profit_trimmed"].add(str(sym).upper())


def mark_session_stop(sym: str, stop_kind: str):
    sym = sym.upper()
    _session_state["stop_exits"][sym] = {
        "timestamp": _dt.now(timezone.utc).isoformat(),
        "kind": str(stop_kind),
    }


def _pyramid_allowed(sym: str) -> tuple:
    sym = sym.upper()
    count = int(_session_state["pyramid_counts"].get(sym, 0))
    if count >= int(MAX_PYRAMID_ADDITIONS):
        return False, (
            f"{sym}: pyramid blocked - maximum {MAX_PYRAMID_ADDITIONS} "
            f"adds reached for this position."
        )
    return True, ""


def _eligible_rotation_targets(symbols, decisions, position_shares):
    """Return guarded BUY targets that do not already have a position."""
    return [
        sym
        for sym in symbols
        if is_new_entry_allowed(sym)
        and (decisions.get(sym) or {}).get("action") == "buy"
        and float(position_shares.get(sym, 0.0) or 0.0) <= 0
    ]


def _select_secondary_entry_symbols(candidates, position_shares, limit):
    """Select the strongest flat secondary candidates without consuming held slots."""
    ranked = sorted(
        (
            (sym, float(prob))
            for sym, prob in candidates.items()
            if float(position_shares.get(sym, 0.0) or 0.0) <= 0
        ),
        key=lambda item: (-item[1], item[0]),
    )
    return [sym for sym, _ in ranked[: max(0, int(limit))]]


def _suppress_unselected_secondary_buy(
    symbol, action, selected_secondaries, current_shares=0.0
):
    """Block only an unselected new secondary BUY; never consume a slot for holdings."""
    if action != "buy" or symbol not in ("AAPL", "ABBV", "PLTR"):
        return False
    if float(current_shares or 0.0) > 0:
        return False
    if isinstance(selected_secondaries, str):
        selected_secondaries = [selected_secondaries]
    return symbol not in set(selected_secondaries or [])


def mark_session_sell(sym: str, sold_at=None):
    sym = sym.upper()

    if sold_at is None:
        sold_at = _dt.now(timezone.utc)

    if isinstance(sold_at, str):
        try:
            sold_at = _dt.fromisoformat(sold_at.replace("Z", "+00:00"))
        except Exception:
            print(f"[MARK_SELL] {sym}: ignoring invalid sold_at={sold_at!r}")
            return False

    if not isinstance(sold_at, _dt):
        print(f"[MARK_SELL] {sym}: ignoring invalid sold_at={sold_at!r}")
        return False

    if sold_at.tzinfo is None:
        sold_at = sold_at.replace(tzinfo=timezone.utc)

    sold_at = sold_at.astimezone(timezone.utc)

    current_session_date = _dt.now(NY_TZ).date()
    sold_session_date = sold_at.astimezone(NY_TZ).date()
    if sold_session_date != current_session_date:
        print(
            f"[MARK_SELL] {sym}: ignoring stale sold_at={sold_at} "
            f"(NY date={sold_session_date}, current NY date={current_session_date})"
        )
        return False

    _session_state["sells"].add(sym)

    existing = _session_state["sell_times"].get(sym)
    if existing is None or sold_at > existing:
        _session_state["sell_times"][sym] = sold_at
        print(f"[MARK_SELL] {sym}: updated sell_times to {sold_at}")
    else:
        print(
            f"[MARK_SELL] {sym}: keeping existing sell_times={existing} "
            f"(new={sold_at} is not newer)"
        )

    return True


def mark_session_flattened(sym: str):
    _session_state["flattened"].add(sym.upper())


def _rebuy_allowed(
    sym: str,
    prob_up: float,
    diagnostics: Dict[str, dict] = None,
    *,
    is_pyramid: bool = False,
) -> tuple:
    """
    Returns (allowed: bool, reason: str).
    Enforces session and time-based rebuy locks. Same-day re-entry and pyramid
    probability floors use the effective pyramid threshold, without a separate
    legacy rebuy probability buffer.
    """
    sym = sym.upper()

    if not ALLOW_SAME_DAY_REBUY:
        return False, f"{sym}: same-day rebuy disabled (ALLOW_SAME_DAY_REBUY=False)."

    if sym in _session_state["flattened"]:
        return False, f"{sym}: rebuy blocked - was force-flattened at close today."

    stop_info = _session_state.get("stop_exits", {}).get(sym)
    if stop_info:
        try:
            stop_time = _dt.fromisoformat(str(stop_info["timestamp"]))
            if stop_time.tzinfo is None:
                stop_time = stop_time.replace(tzinfo=timezone.utc)
            elapsed = (_dt.now(timezone.utc) - stop_time).total_seconds() / 60.0
            if elapsed < float(POST_STOP_REBUY_COOLDOWN_MINUTES):
                remaining = float(POST_STOP_REBUY_COOLDOWN_MINUTES) - elapsed
                return False, (
                    f"{sym}: post-stop rebuy blocked ({elapsed:.0f}min elapsed; "
                    f"{remaining:.0f}min remaining after {stop_info.get('kind', 'stop')})."
                )
        except (KeyError, TypeError, ValueError):
            pass

    last_sell_time = _session_state["sell_times"].get(sym)
    if last_sell_time is not None and not is_pyramid:
        elapsed_min = (_dt.now(timezone.utc) - last_sell_time).total_seconds() / 60

        if elapsed_min < REBUY_COOLDOWN_MINUTES:
            remaining = REBUY_COOLDOWN_MINUTES - elapsed_min
            return False, (
                f"{sym}: buy blocked - sell cooldown active "
                f"({elapsed_min:.0f}min elapsed; "
                f"{remaining:.0f}min remaining)."
            )

    if sym not in _session_state["buys"]:
        return True, ""

    required_prob = max(
        _effective_buy_threshold(sym, diagnostics),
        _effective_pyramid_threshold(sym, diagnostics),
    )

    if is_pyramid and _daily_only_pyramid_context((diagnostics or {}).get(sym, {})):
        required_prob = _effective_buy_threshold(sym, diagnostics)

    if prob_up < required_prob:
        return False, (
            f"{sym}: same-day rebuy blocked - prob={prob_up:.3f} < "
            f"required_effective_threshold={required_prob:.3f}."
        )

    return True, (
        f"{sym}: same-day rebuy/add ALLOWED - "
        f"prob={prob_up:.3f} >= required_effective_threshold={required_prob:.3f}."
    )


# ---------------------------------------------------------
# Helper for afterhours_dip
# ---------------------------------------------------------
def detect_afterhours_dip(sym: str, threshold: float = 0.015) -> bool:
    """
    Returns True if stock dropped >= threshold after market close.
    Compares current pre-market price vs yesterday's close.
    """
    try:
        from predictive_model.data_loader import (
            fetch_historical_data,
            fetch_latest_price,
        )

        # Get yesterday's close
        df = fetch_historical_data(sym, period="5d", interval="1d")
        if df is None or len(df) < 1:
            return False

        last_close = float(df["Close"].iloc[-1])

        # Get current price (pre-market or live)
        current = fetch_latest_price(sym)
        if current is None:
            return False

        drop_pct = (current - last_close) / last_close

        print(
            f"[DIP] {sym} close={last_close:.2f} current={current:.2f} drop={drop_pct:.2%}"
        )

        return drop_pct <= -threshold  # True if dropped >= 1.5%

    except Exception as e:
        print(f"[ERROR] detect_afterhours_dip: {e}")
        return False


# ---------------------------------------------------------
# Helper for position limits
# ---------------------------------------------------------
def apply_position_limits(
    qty: int,
    price: float,
    cash: float,
    symbol: str,
    *,
    current_position_value: float = 0.0,
    is_pyramid: bool = False,
    is_confirmed_rebuy: bool = False,
    initial_exposure_pct: float = None,
) -> int:
    """
    Apply hard position size limits to prevent over-concentration.

    Args:
        qty: Proposed quantity to buy
        price: Current price per share
        cash: Available cash
        symbol: Symbol being traded

    Returns:
        Adjusted quantity after limits
    """
    if qty <= 0 or price <= 0:
        return 0

    cash = cash_available_under_cap(cash)
    proposed_value = qty * price

    # Use equity for exposure limits so repeated additions cannot each consume
    # a fresh percentage of the remaining cash. If account data is temporarily
    # unavailable, cash plus the current position is a conservative fallback.
    account = account_cache.get_account() or {}
    equity = _safe_float(account.get("equity"), None)
    if equity is None or equity <= 0:
        equity = max(float(cash) + max(float(current_position_value), 0.0), 0.0)

    if is_pyramid:
        core_symbols = {str(s).upper() for s in CORE_CONFIRMED_POSITION_SYMBOLS}
        exposure_pct = (
            float(CORE_CONFIRMED_POSITION_EQUITY_PCT)
            if symbol.upper() in core_symbols
            else float(OTHER_CONFIRMED_POSITION_EQUITY_PCT)
        )
    elif is_confirmed_rebuy:
        exposure_pct = float(CONFIRMED_REBUY_POSITION_EQUITY_PCT)
    else:
        requested_pct = _safe_float(initial_exposure_pct, None)
        exposure_pct = (
            min(
                float(EXCEPTIONAL_INITIAL_POSITION_EQUITY_PCT),
                max(0.0, requested_pct),
            )
            if requested_pct is not None
            else float(INITIAL_POSITION_EQUITY_PCT)
        )

    requested_cap = _safe_float(initial_exposure_pct, None)
    if requested_cap is not None:
        exposure_pct = min(exposure_pct, max(0.0, requested_cap))

    remaining_exposure = max(
        0.0,
        (equity * exposure_pct) - max(float(current_position_value), 0.0),
    )
    max_by_equity = int(remaining_exposure // price)

    # Limit 1: Percentage of cash
    max_by_pct = int((cash * MAX_POSITION_SIZE_PCT) // price)

    # Limit 2: Absolute dollar amount (if configured)
    if MAX_POSITION_SIZE_DOLLARS is not None:
        max_by_dollars = int(MAX_POSITION_SIZE_DOLLARS // price)
        max_allowed = min(max_by_pct, max_by_dollars, max_by_equity)
    else:
        max_allowed = min(max_by_pct, max_by_equity)

    # Return lesser of proposed and max allowed
    if qty > max_allowed:
        print(
            f"[RISK] {symbol}: Position size limited {qty} - > {max_allowed} "
            f"(${proposed_value:.2f} - > ${max_allowed * price:.2f})"
        )
        return max_allowed

    return qty


def initialize_cash_cap_starting_cash(cash: float) -> float:
    """Capture available cash once per New York trading day."""
    starting_cash = _session_state.get("cash_cap_starting_cash")
    if starting_cash is None:
        starting_cash = max(0.0, float(cash or 0.0))
        _session_state["cash_cap_starting_cash"] = starting_cash
        _session_state["session_date"] = _dt.now(NY_TZ).date().isoformat()
        allowed_fraction = float(MAX_POSITION_SIZE_PCT) * float(CASH_CAP)
        reserve_floor = starting_cash * (1.0 - allowed_fraction)
        print(
            f"[CASH CAP] Starting cash=${starting_cash:.2f}; "
            f"bot-buy budget=${starting_cash * allowed_fraction:.2f}; "
            f"reserve floor=${reserve_floor:.2f}"
        )
        if not save_session_state():
            raise RuntimeError(
                "Cash-cap starting balance could not be persisted; "
                "refusing to size BUY orders."
            )
    return float(starting_cash)


def cash_available_under_cap(cash: float) -> float:
    """Return cash above the configured daily manual-use reserve."""
    available_cash = max(0.0, float(cash or 0.0))
    cap = float(CASH_CAP)
    max_cash_pct = float(MAX_POSITION_SIZE_PCT)
    if not 0.0 <= cap <= 1.0:
        raise ValueError(f"CASH_CAP must be between 0 and 1; received {cap}")
    if not 0.0 <= max_cash_pct <= 1.0:
        raise ValueError(
            "MAX_POSITION_SIZE_PCT must be between 0 and 1; "
            f"received {max_cash_pct}"
        )
    starting_cash = initialize_cash_cap_starting_cash(available_cash)
    reserve_floor = starting_cash * (1.0 - max_cash_pct * cap)
    return min(available_cash, max(0.0, available_cash - reserve_floor))


# ---------------------------------------------------------
# Helper to build clean decision dicts
# ---------------------------------------------------------
def _safe_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default


def _momentum_is_confirmed(diagnostics: dict) -> bool:
    """Whether intraday momentum has a valid, fresh 45-90 minute reference."""
    diagnostics = diagnostics or {}
    if "intraday_momentum_confirmed" in diagnostics:
        return diagnostics.get("intraday_momentum_confirmed") is True
    # Preserve compatibility for older callers that do not supply the status.
    return _safe_float(diagnostics.get("intraday_mom"), None) is not None


def _core_entry_volume_block(diagnostics: dict) -> tuple:
    """Evaluate core-entry participation using a causal session-volume ratio.

    ``volume_time_ratio`` compares cumulative volume with the historical
    cumulative baseline for the same time of day. The legacy
    ``intraday_volume_ratio`` compares partial-session volume with a full-day
    average and therefore suppresses otherwise valid entries near the open.
    """
    diagnostics = diagnostics or {}
    ratio = _safe_float(diagnostics.get("volume_time_ratio"), None)
    if ratio is None or not np.isfinite(ratio):
        return False, None, float(CORE_ENTRY_MIN_VOLUME_TIME_RATIO)

    minimum = float(CORE_ENTRY_MIN_VOLUME_TIME_RATIO)
    return ratio < minimum, ratio, minimum


def _overbought_entry_is_extended(rsi: float, diagnostics: dict) -> tuple:
    """Return whether an overbought symbol is also too extended to chase."""
    try:
        rsi_value = float(rsi)
    except (TypeError, ValueError):
        return False, "invalid RSI"
    if rsi_value <= float(OVERBOUGHT_RSI_THRESHOLD):
        return False, f"RSI={rsi_value:.1f}"

    d = diagnostics or {}
    try:
        momentum = float(d.get("intraday_mom"))
    except (TypeError, ValueError):
        momentum = 0.0
    try:
        vwap_distance = float(d.get("vwap_distance"))
    except (TypeError, ValueError):
        vwap_distance = 0.0

    extended = vwap_distance > float(OVERBOUGHT_MAX_VWAP_DISTANCE)
    detail = (
        f"RSI={rsi_value:.1f}, momentum={momentum:.2%}, " f"VWAP={vwap_distance:.2%}"
    )
    return extended, detail


def _momentum_entry_is_extended(diagnostics: dict) -> tuple:
    """Compatibility helper: the standalone chase blocker has been removed."""
    return False, "standalone chase blocker disabled"


def _apply_weak_market_buy_filter(
    decisions: dict,
    core_symbols,
    *,
    equity: float,
    prices: dict,
) -> dict:
    """Block ordinary BUYs while allowing small fully guarded entries."""
    for sym in core_symbols:
        decision = decisions.get(sym) or {}
        if decision.get("action") != "buy":
            continue

        if decision.get("relative_momentum"):
            price = _safe_float((prices or {}).get(sym), 0.0) or 0.0
            max_qty = (
                int(
                    float(equity) * float(WEAK_MARKET_GUARDED_ENTRY_EQUITY_PCT) // price
                )
                if equity > 0 and price > 0
                else 0
            )
            qty = min(int(decision.get("qty", 0) or 0), max_qty)
            if qty > 0:
                decision = dict(decision)
                decision["qty"] = qty
                decision["weak_market_guarded_entry"] = True
                prior_cap = _safe_float(decision.get("initial_exposure_pct"), None)
                weak_cap = float(WEAK_MARKET_GUARDED_ENTRY_EQUITY_PCT)
                decision["initial_exposure_pct"] = min(weak_cap, prior_cap) if prior_cap is not None else weak_cap
                decision["explain"] = (
                    f"{decision.get('explain', '')} WEAK-MARKET GUARDED SIZE - "
                    f"capped at {float(WEAK_MARKET_GUARDED_ENTRY_EQUITY_PCT):.1%}."
                )
                decisions[sym] = decision
                continue

        decisions[sym] = make_decision(
            "hold",
            0,
            f"{sym} BUY blocked by weak-market filter. "
            f"{decision.get('explain', '')}",
        )
    return decisions


def _artifact_threshold_from_diag(
    sym: str, diagnostics: Dict[str, dict] = None
) -> float:
    d = (diagnostics or {}).get(sym.upper(), {}) or {}
    thr = _safe_float(d.get("decision_threshold"), None)

    if thr is not None:
        return thr

    if sym.upper() == "AAPL":
        return float(AAPL_BUY_THRESHOLD)

    return float(ARTIFACT_THRESHOLD_FALLBACK or BUY_THRESHOLD)


def combine_artifact_decision_thresholds(
    sym: str,
    daily_threshold,
    intraday_threshold,
    intraday_weight: float,
) -> dict:
    """Blend model thresholds consistently with the blended probability.

    The returned boundary separates model classes 0 and 1. Entry and exit
    helpers apply their own buffers around this boundary. Absolute entry floors
    remain in place so a low classification threshold cannot make buying more
    aggressive than the configured strategy minimum.
    """
    sym = str(sym).upper()
    fallback = float(
        AAPL_BUY_THRESHOLD
        if sym == "AAPL"
        else (ARTIFACT_THRESHOLD_FALLBACK or BUY_THRESHOLD)
    )
    daily = _safe_float(daily_threshold, None)
    intraday = _safe_float(intraday_threshold, None)
    daily = daily if daily is not None and np.isfinite(daily) else None
    intraday = intraday if intraday is not None and np.isfinite(intraday) else None
    raw_weight = _safe_float(intraday_weight, 0.0)
    weight = (
        max(0.0, min(raw_weight, 1.0))
        if raw_weight is not None and np.isfinite(raw_weight)
        else 0.0
    )

    if daily is not None and intraday is not None:
        raw = (1.0 - weight) * daily + weight * intraday
        source = "blended"
    elif daily is not None:
        raw = daily
        source = "daily"
    elif intraday is not None:
        raw = intraday
        source = "intraday"
    else:
        raw = fallback
        source = "fallback"

    effective = max(0.05, min(0.95, float(raw)))
    return {
        "decision_threshold": effective,
        "raw_decision_threshold": float(raw),
        "daily_decision_threshold": daily,
        "intraday_decision_threshold": intraday,
        "threshold_floor": fallback,
        "threshold_source": source,
    }


def _effective_buy_threshold(sym: str, diagnostics: Dict[str, dict] = None) -> float:
    sym = sym.upper()
    configured_base = float(AAPL_BUY_THRESHOLD if sym == "AAPL" else BUY_THRESHOLD)
    symbol_diagnostics = (diagnostics or {}).get(sym, {}) or {}
    threshold_source = symbol_diagnostics.get("threshold_source")
    cost_aware_threshold = bool(USE_ARTIFACT_THRESHOLDS and
                               symbol_diagnostics.get("cost_aware_threshold", False))
    # The configured BUY value is an actual floor for all models. A missing
    # artifact does not add a second buffer to that floor. Real artifact entry
    # boundaries and late-session buffers may still require a higher score.
    thr = configured_base
    if USE_ARTIFACT_THRESHOLDS:
        boundary = _safe_float(symbol_diagnostics.get("decision_threshold"), None)
        if boundary is not None and np.isfinite(boundary) and threshold_source != "fallback":
            thr = max(thr, boundary + float(MODEL_ENTRY_BUFFER))
    effective_sell = _effective_sell_threshold(sym, diagnostics)
    hysteresis = (float(COST_AWARE_MIN_HYSTERESIS)
                  if cost_aware_threshold and threshold_source != "fallback"
                  else float(MODEL_ENTRY_BUFFER))
    thr = min(0.95, max(thr, effective_sell + hysteresis))

    # 2) Time-of-day adjustment: stricter in last hour before close
    now_ny = _dt.now(NY_TZ)
    minutes_since_open = (now_ny.hour * 60 + now_ny.minute) - (9 * 60 + 30)
    minutes_to_close = (16 * 60) - (now_ny.hour * 60 + now_ny.minute)

    # Require moderately stronger signals late in the session, with an extra
    # increment during the final 15 minutes when execution risk is highest.
    if 0 <= minutes_to_close <= 60:
        late_session_buffer = (
            float(FINAL_15_MIN_BUY_BUFFER)
            if minutes_to_close <= 15
            else float(LAST_HOUR_BUY_BUFFER)
        )
        window = "final 15 minutes" if minutes_to_close <= 15 else "last hour"
        adjusted = round(min(0.95, thr + late_session_buffer), 12)

        print(
            f"[TIME-AWARE BUY THR] {sym}: {window} before close "
            f"(minutes_to_close={minutes_to_close}), "
            f"base={thr:.3f} + buffer={late_session_buffer:.3f} -> {adjusted:.3f}"
        )
        return adjusted

    # Outside last hour: use normal threshold
    return round(thr, 12)


def _effective_sell_threshold(sym: str, diagnostics: Dict[str, dict] = None) -> float:
    sym = sym.upper()
    if USE_ARTIFACT_THRESHOLDS:
        class_boundary = _artifact_threshold_from_diag(sym, diagnostics)
        artifact_exit = class_boundary - float(MODEL_EXIT_BUFFER)
        configured_base = float(
            AAPL_BUY_THRESHOLD
            if sym == "AAPL"
            else (ARTIFACT_THRESHOLD_FALLBACK or BUY_THRESHOLD)
        )
        configured_ceiling = (float(AAPL_SELL_THRESHOLD) if sym == "AAPL"
                              else configured_base - float(MODEL_EXIT_BUFFER))
        # Artifact boundaries may trigger an earlier exit, never a later one.
        symbol_diag = (diagnostics or {}).get(sym, {}) or {}
        supplied_boundary = _safe_float(symbol_diag.get("decision_threshold"), None)
        if supplied_boundary is None or not np.isfinite(supplied_boundary) or symbol_diag.get("threshold_source") == "fallback":
            artifact_exit = configured_ceiling
        threshold = max(0.05, min(0.95, max(configured_ceiling, artifact_exit)))
        symbol_diagnostics = (diagnostics or {}).get(sym, {}) or {}
        if (
            sym != "AAPL"
            and symbol_diagnostics.get("threshold_source") != "fallback"
            and bool(symbol_diagnostics.get("cost_aware_threshold", False))
        ):
            threshold = min(threshold, float(COST_AWARE_SELL_CEILING))
        return threshold
    return float(SELL_THRESHOLD)


def _daily_only_pyramid_context(diagnostics: dict) -> bool:
    """Require explicit daily-only inference, never an omitted legacy field."""
    diag = diagnostics or {}
    daily = _safe_float(diag.get("daily_prob"), None)
    final = _safe_float(diag.get("final_prob"), None)
    weight = _safe_float(diag.get("intraday_weight_used"), None)
    return bool(
        DAILY_ONLY_PYRAMID_ENABLED
        and daily is not None
        and np.isfinite(daily)
        and 0 <= daily <= 1
        and final is not None
        and np.isfinite(final)
        and abs(final - daily) < 1e-10
        and "intraday_prob" in diag
        and diag["intraday_prob"] is None
        and diag.get("allow_intraday") is False
        and weight == 0.0
    )


def _daily_only_pyramid_confirmation(symbol: str, diag: dict) -> tuple:
    """Confirm positive price momentum without using an excluded model's output."""
    momentum = _safe_float(diag.get("intraday_mom"), None)
    if (
        diag.get("intraday_momentum_confirmed") is not True
        or diag.get("intraday_momentum_fresh") is not True
        or momentum is None
        or not np.isfinite(momentum)
        or momentum <= 0
    ):
        return None, "explicit fresh positive momentum confirmation is required"
    try:
        now = pd.Timestamp(_dt.now(timezone.utc))
        current = pd.Timestamp(diag.get("intraday_momentum_current_price_time"))
        reference = pd.Timestamp(diag.get("intraday_momentum_reference_time"))
        reference_price = float(diag.get("intraday_momentum_reference_price"))
        if (
            pd.isna(current)
            or pd.isna(reference)
            or current.tzinfo is None
            or reference.tzinfo is None
        ):
            raise ValueError("missing aware timestamp")
        age = (now - current).total_seconds() / 60
        window = (current - reference).total_seconds() / 60
        if (
            not -5 / 60 <= age <= float(EXTENDED_HOURS_MAX_INTRADAY_BAR_AGE_MINUTES)
            or not 45 <= window <= 90
            or not np.isfinite(reference_price)
            or reference_price <= 0
        ):
            raise ValueError("stale or invalid momentum window")
    except (TypeError, ValueError, OverflowError):
        return None, "momentum timestamps/reference are stale or invalid"
    fresh = fetch_fresh_pyramid_price(
        symbol, max_age_seconds=float(DAILY_ONLY_PYRAMID_MAX_PRICE_AGE_SECONDS), now=now
    )
    if fresh is None:
        return None, (
            f"no timestamped price within the {DAILY_ONLY_PYRAMID_MAX_PRICE_AGE_SECONDS:g}-second freshness limit"
        )
    # The fresh price must still confirm the earlier trend, even if the latest
    # 15-minute momentum bar was positive before a reversal.
    fresh_time = pd.Timestamp(fresh["timestamp"])
    if not 45 <= (fresh_time - reference).total_seconds() / 60 <= 90:
        return None, "fresh price has no valid 45-90 minute momentum reference"
    if fresh["price"] <= reference_price:
        return None, "fresh price no longer confirms positive momentum"
    return fresh, ""


def _effective_pyramid_threshold(
    sym: str, diagnostics: Dict[str, dict] = None
) -> float:
    base_buy = _effective_buy_threshold(sym, diagnostics)
    return round(min(0.99, base_buy + float(MODEL_PYRAMID_BUFFER)), 12)


def _effective_full_pyramid_threshold(
    sym: str, diagnostics: Dict[str, dict] = None
) -> float:
    base_buy = _effective_buy_threshold(sym, diagnostics)
    return round(min(0.99, base_buy + float(MODEL_FULL_PYRAMID_BUFFER)), 12)


def exceptional_initial_exposure_pct(
    sym: str,
    probability: float,
    diagnostics: Dict[str, dict] = None,
) -> float:
    """Keep initial exposure at 30%, including broadly confirmed entries."""
    sym = sym.upper()
    default = float(INITIAL_POSITION_EQUITY_PCT)
    core_symbols = {str(s).upper() for s in CORE_CONFIRMED_POSITION_SYMBOLS}
    if sym not in core_symbols:
        return default

    diag = (diagnostics or {}).get(sym, {}) or {}
    required_probability = _effective_pyramid_threshold(sym, diagnostics)
    checks = (
        _safe_float(probability, 0.0) >= required_probability,
        _safe_float(diag.get("session_return"), 0.0) > 0.0,
        _momentum_is_confirmed(diag)
        and _safe_float(diag.get("intraday_mom"), 0.0) > 0.0,
        _safe_float(diag.get("vwap_distance"), 0.0) > 0.0,
        _safe_float(diag.get("vwap_slope_2"), 0.0) > 0.0,
        _safe_float(diag.get("relative_session_return"), 0.0) > 0.0,
        _safe_float(diag.get("volume_time_ratio"), 0.0)
        >= float(EXCEPTIONAL_ENTRY_MIN_VOLUME_TIME_RATIO),
    )
    if all(checks):
        return float(EXCEPTIONAL_INITIAL_POSITION_EQUITY_PCT)
    return default


def confirmed_rebuy_exposure_pct(
    sym: str,
    probability: float,
    diagnostics: Dict[str, dict] = None,
) -> float:
    """Return the confirmed same-day re-entry target, capped by configuration."""
    sym = sym.upper()
    default = float(INITIAL_POSITION_EQUITY_PCT)

    if sym not in _session_state["buys"]:
        return default
    if _session_state.get("stop_exits", {}).get(sym):
        return default
    if sym in _session_state["flattened"]:
        return default

    diag = (diagnostics or {}).get(sym, {}) or {}
    required_probability = max(
        _effective_buy_threshold(sym, diagnostics),
        _effective_pyramid_threshold(sym, diagnostics),
    )
    checks = (
        _safe_float(probability, 0.0) >= required_probability,
        _safe_float(diag.get("session_return"), 0.0) > 0.0,
        _momentum_is_confirmed(diag)
        and _safe_float(diag.get("intraday_mom"), 0.0) > 0.0,
        _safe_float(diag.get("vwap_distance"), 0.0) > 0.0,
        _safe_float(diag.get("relative_session_return"), 0.0) > 0.0,
        _safe_float(diag.get("volume_time_ratio"), 0.0)
        >= float(CONFIRMED_REBUY_MIN_VOLUME_TIME_RATIO),
    )
    if all(checks):
        return float(CONFIRMED_REBUY_POSITION_EQUITY_PCT)
    return default


def _confirmed_loss_exit(
    sym: str,
    shares: float,
    price: float,
    avg_cost: float,
    probability: float,
    sell_threshold: float,
    diagnostics: Dict[str, dict] = None,
):
    """Exit a 0.5% losing position when model or price evidence deteriorates."""
    if shares <= 0 or price <= 0 or avg_cost <= 0:
        return None

    position_return = (float(price) - float(avg_cost)) / float(avg_cost)
    if position_return > float(CONFIRMED_LOSS_EXIT_PCT):
        return None

    diag = (diagnostics or {}).get(str(sym).upper(), {}) or {}
    confirmations = []
    if _safe_float(probability, 1.0) <= float(sell_threshold):
        confirmations.append(
            f"prob={float(probability):.3f}<=SELL={float(sell_threshold):.3f}"
        )

    momentum = _safe_float(diag.get("intraday_mom"), None)
    if _momentum_is_confirmed(diag) and momentum is not None and momentum <= 0.0:
        confirmations.append(f"momentum={momentum:.3%}<=0")

    vwap_distance = _safe_float(diag.get("vwap_distance"), None)
    if vwap_distance is not None and vwap_distance < 0.0:
        confirmations.append(f"VWAP={vwap_distance:.3%}<0")

    if not confirmations:
        return None

    return make_decision(
        "sell",
        int(shares),
        (
            f"{str(sym).upper()}: CONFIRMED LOSS EXIT - position return "
            f"{position_return:.2%} <= {float(CONFIRMED_LOSS_EXIT_PCT):.2%}; "
            + "; ".join(confirmations)
            + "."
        ),
        risk_exit="confirmed_loss_exit",
        exit_reason="confirmed_loss_exit",
    )


def _confirmed_deterioration_exit(
    sym: str,
    shares: float,
    price: float,
    avg_cost: float,
    diagnostics: Dict[str, dict] = None,
):
    """Exit near breakeven when two deterioration signals persist twice."""
    sym = str(sym).upper()
    counts = _session_state.setdefault("deterioration_exit_counts", {})
    if shares <= 0 or price <= 0 or avg_cost <= 0:
        counts.pop(sym, None)
        return None

    position_return = (float(price) - float(avg_cost)) / float(avg_cost)
    if not (float(EARLY_WARNING_EXIT_MIN_RETURN_PCT) <= position_return <= 0.0):
        counts.pop(sym, None)
        return None

    diag = (diagnostics or {}).get(sym, {}) or {}
    signals = []
    momentum = _safe_float(diag.get("intraday_mom"), None)
    if _momentum_is_confirmed(diag) and momentum is not None and momentum < 0.0:
        signals.append(f"confirmed momentum={momentum:.3%}<0")

    vwap_distance = _safe_float(diag.get("vwap_distance"), None)
    if vwap_distance is not None and vwap_distance < 0.0:
        signals.append(f"VWAP distance={vwap_distance:.3%}<0")

    vwap_slope_2 = _safe_float(diag.get("vwap_slope_2"), None)
    if vwap_slope_2 is not None and vwap_slope_2 < 0.0:
        signals.append(f"2-period VWAP slope={vwap_slope_2:.3%}<0")

    if len(signals) < int(EARLY_WARNING_EXIT_REQUIRED_SIGNALS):
        counts.pop(sym, None)
        return None

    cycle_count = int(counts.get(sym, 0)) + 1
    counts[sym] = cycle_count
    if cycle_count < int(EARLY_WARNING_EXIT_CONFIRM_CYCLES):
        return None

    counts.pop(sym, None)
    return make_decision(
        "sell",
        int(shares),
        (
            f"{sym}: CONFIRMED DETERIORATION EXIT - position return "
            f"{position_return:.2%} within [{float(EARLY_WARNING_EXIT_MIN_RETURN_PCT):.2%}, 0.00%]; "
            f"confirmed for {cycle_count} consecutive cycles; "
            + "; ".join(signals)
            + "."
        ),
        exit_reason="confirmed_deterioration_exit",
    )


def _trend_protected_sell_reason(
    sym: str,
    price: float,
    avg_cost: float,
    probability: float,
    diagnostics: Dict[str, dict] = None,
):
    """Explain why a profitable, rising position may defer a model SELL."""
    if not bool(TREND_PROTECTED_SELL_ENABLED) or price <= 0 or avg_cost <= 0:
        return None

    position_return = (float(price) - float(avg_cost)) / float(avg_cost)
    if position_return <= 0.0:
        return None
    if _safe_float(probability, 0.0) < float(TREND_PROTECTED_SELL_MIN_PROBABILITY):
        return None

    diag = (diagnostics or {}).get(str(sym).upper(), {}) or {}
    session_return = _safe_float(diag.get("session_return"), None)
    momentum = _safe_float(diag.get("intraday_mom"), None)
    vwap_distance = _safe_float(diag.get("vwap_distance"), None)
    vwap_slope = _safe_float(diag.get("vwap_slope_2"), None)

    if not _momentum_is_confirmed(diag) or any(
        value is None or value <= 0.0
        for value in (session_return, momentum, vwap_distance, vwap_slope)
    ):
        return None

    return (
        f"SELL trend-protected - position return={position_return:.2%}, "
        f"session={session_return:.2%}, momentum={momentum:.3%}, "
        f"VWAP={vwap_distance:.3%}, VWAP_slope={vwap_slope:.3%}; "
        f"prob={float(probability):.3f}."
    )


def _confirmed_mr_reversal_entry(
    sym: str,
    probability: float,
    buy_threshold: float,
    diagnostics: Dict[str, dict] = None,
):
    """Confirm an early mean-reversion turn across consecutive bot cycles."""
    sym = sym.upper()
    diag = (diagnostics or {}).get(sym, {}) or {}
    state = _session_state["mr_reversal_counts"]

    momentum = _safe_float(diag.get("intraday_mom"), None)
    values = {
        "probability": _safe_float(probability, 0.0),
        "relative_accel": _safe_float(diag.get("relative_strength_accel"), None),
        "volume_time_ratio": _safe_float(diag.get("volume_time_ratio"), None),
    }

    checks = (
        bool(MR_REVERSAL_ENTRY_ENABLED),
        str(diag.get("intraday_regime", "")).lower() == "mr",
        _momentum_is_confirmed(diag)
        and momentum is not None
        and float(MR_REVERSAL_MIN_MOMENTUM) <= momentum <= 0.0,
        values["probability"] >= float(buy_threshold) + float(MR_REVERSAL_PROB_BUFFER),
        values["relative_accel"] is not None
        and values["relative_accel"] >= float(MR_REVERSAL_MIN_RELATIVE_ACCEL),
        values["volume_time_ratio"] is not None
        and values["volume_time_ratio"] >= float(MR_REVERSAL_MIN_VOLUME_TIME_RATIO),
    )

    if not all(checks):
        state.pop(sym, None)
        return False, 0

    confirmation_count = min(
        int(state.get(sym, 0)) + 1,
        int(MR_REVERSAL_CONFIRM_CYCLES),
    )
    state[sym] = confirmation_count
    return confirmation_count >= int(MR_REVERSAL_CONFIRM_CYCLES), confirmation_count


def _effective_spy_entry_threshold(diagnostics: Dict[str, dict] = None) -> float:
    if not SPY_USE_ARTIFACT_THRESHOLDS:
        return float(SPY_ENTRY_THRESHOLD)
    class_boundary = _artifact_threshold_from_diag(SPY_SYMBOL, diagnostics)
    artifact_entry = class_boundary + float(SPY_MODEL_ENTRY_BUFFER)
    return min(0.98, max(float(SPY_ENTRY_THRESHOLD), artifact_entry))


def _effective_spy_exit_threshold(diagnostics: Dict[str, dict] = None) -> float:
    # Keep the long-position exit threshold independent from the model's
    # optimized entry/classification boundary.
    return float(SPY_EXIT_THRESHOLD)


def _spy_held_position_exit(probability, shares, diagnostics=None):
    """Exit held SPY when its sell threshold is met, independent of market gate."""
    if probability is None or float(shares or 0.0) <= 0:
        return None
    threshold = _effective_spy_exit_threshold(diagnostics)
    if float(probability) <= threshold:
        qty = int(float(shares))
        if qty > 0:
            return make_decision(
                "sell",
                qty,
                f"{SPY_SYMBOL}: SPY exit - prob={float(probability):.3f} "
                f"<= {threshold:.3f}.",
            )
    return None


def effective_entry_exit_thresholds(symbol, diagnostics=None):
    """Report the thresholds used by the symbol's actual decision path."""
    if str(symbol).upper() == str(SPY_SYMBOL).upper():
        return (_effective_spy_entry_threshold(diagnostics),
                _effective_spy_exit_threshold(diagnostics))
    return (_effective_buy_threshold(symbol, diagnostics),
            _effective_sell_threshold(symbol, diagnostics))


def make_decision(action: str, qty: int, explain: str, **meta):
    d = {"action": action, "qty": int(qty), "explain": explain.strip()}
    d.update(meta)  # allow flags like recalc_all_in=True
    return d


def _core_buy_intent(
    preds: Dict[str, float],
    core_symbols: List[str],
    diagnostics: Dict[str, dict] = None,
) -> List[str]:
    """Symbols that WANT to buy based on prob only (ignores cash/qty)."""
    return [
        s
        for s in core_symbols
        if is_new_entry_allowed(s)
        and preds.get(s, 0.0) >= _effective_buy_threshold(s, diagnostics)
    ]


def _any_core_buy(decisions: Dict[str, dict], core_symbols: List[str]) -> bool:
    """True if any core symbol has a BUY decision."""
    return any(
        is_new_entry_allowed(s) and (decisions.get(s) or {}).get("action") == "buy"
        for s in core_symbols
    )


def _force_spy_exit_if_core_buy(
    decisions: Dict[str, dict], spy_sym: str, explain_suffix: str = ""
):
    """If core has a BUY, sell SPY if held; otherwise hold SPY."""
    spy_pm = PortfolioManager(spy_sym)
    try:
        spy_pm.refresh_live()
    except:
        pass
    spy_shares = float(spy_pm.data.get("shares", 0.0))

    if spy_shares > 0:
        decisions[spy_sym] = make_decision(
            "sell",
            int(spy_shares),
            f"{spy_sym}: SELL (rotate into core) - core BUY opportunity detected. {explain_suffix}".strip(),
        )
    else:
        decisions[spy_sym] = make_decision(
            "hold",
            0,
            f"{spy_sym}: HOLD - no position, core BUY opportunity detected. {explain_suffix}".strip(),
        )


# ---------------------------------------------------------
# Helper for daily-loss guard
# ---------------------------------------------------------
def apply_daily_loss_guard(decisions, diagnostics, loss_limit_pct=-0.015):
    """
    Sell positions immediately when unrealized loss crosses loss_limit_pct.
    Runs every cycle.
    """
    print(f"[DAILY LOSS GUARD] loss_limit_pct={loss_limit_pct:.2%}")

    if loss_limit_pct is None:
        print("[DAILY LOSS GUARD] Disabled (loss_limit_pct is None).")
        return decisions

    any_triggered = False

    for sym, d in list(decisions.items()):
        if d.get("action") not in ("hold", "sell", "buy"):
            continue

        pm = PortfolioManager(sym)
        try:
            pm.refresh_live()
        except Exception as e:
            print(f"[DAILY LOSS GUARD] {sym}: skipped (refresh_live failed: {e})")
            continue

        shares = float(pm.data.get("shares", 0.0) or 0.0)
        avg_price = float(pm.data.get("avg_price", 0.0) or 0.0)
        diag = (diagnostics or {}).get(str(sym).upper(), {}) or {}
        session = str(diag.get("market_session") or "").lower()
        yahoo_price = _safe_float(
            diag.get("intraday_momentum_current_price"), None
        )
        yahoo_price_fresh = (
            diag.get("intraday_momentum_source") == "yfinance_1m_prepost"
            and diag.get("pyramid_yahoo_price_fresh") is True
            and yahoo_price is not None
            and yahoo_price > 0
        )

        if yahoo_price_fresh:
            last_price = float(yahoo_price)
            price_source = (
                "fresh Yahoo 1m extended "
                f"(age={diag.get('pyramid_yahoo_price_age_seconds')}s)"
            )
        elif session in {"pre_market", "after_hours", "closed"}:
            print(
                f"[DAILY LOSS GUARD] {sym}: skipped; no fresh extended-hours "
                f"price available (session={session})."
            )
            continue
        else:
            last_price = float(fetch_latest_price(sym) or 0.0)
            price_source = "latest Alpaca/Yahoo fallback"

        if shares <= 0 or avg_price <= 0 or last_price <= 0:
            print(f"[DAILY LOSS GUARD] {sym}: skipped (no valid shares/price).")
            continue

        unrealized_pct = (last_price - avg_price) / avg_price

        if unrealized_pct <= loss_limit_pct:
            qty = int(shares)
            decisions[sym] = {
                "action": "sell",
                "qty": qty,
                "explain": (
                    f"Daily loss guard SELL: unrealized={unrealized_pct:.2%} "
                    f"<= {loss_limit_pct:.2%} (price=${last_price:.4f}, "
                    f"avg=${avg_price:.4f}, source={price_source})."
                ),
                "priority_rank": 0,
                "risk_exit": "daily_loss_guard",
                "exit_reason": "daily_loss_guard",
            }
            any_triggered = True
            print(
                f"[DAILY LOSS GUARD] TRIGGERED for {sym}: "
                f"unrealized={unrealized_pct:.2%} <= {loss_limit_pct:.2%} "
                f"at ${last_price:.4f} vs avg ${avg_price:.4f} "
                f"({price_source}) → SELL {qty}"
            )
        else:
            print(
                f"[DAILY LOSS GUARD] Not triggered for {sym}: "
                f"unrealized={unrealized_pct:.2%} above limit {loss_limit_pct:.2%} "
                f"at ${last_price:.4f} vs avg ${avg_price:.4f} ({price_source})."
            )

    if not any_triggered:
        print("[DAILY LOSS GUARD] No symbols hit the loss limit this cycle.")

    return decisions


# ---------------------------------------------------------
# Helper for daily profit
# ---------------------------------------------------------
def apply_daily_profit_guard(decisions, diagnostics=None):
    """
    One-time per-position trim when unrealized gain reaches PROFIT_TRIGGER_PCT.
    """
    diagnostics = diagnostics or {}
    print(f"[DAILY PROFIT GUARD] PROFIT_TRIGGER_PCT={PROFIT_TRIGGER_PCT:.2%}")

    any_triggered = False

    for sym, d in list(decisions.items()):
        sym = str(sym).upper()
        # Only consider symbols we might hold or sell
        if d.get("action") not in ("hold", "sell", "buy"):
            continue
        if d.get("action") == "sell":
            # Preserve an already-selected full or risk exit.
            continue
        if session_profit_trimmed(sym):
            print(f"[DAILY PROFIT GUARD] {sym}: one-time trim already executed.")
            continue

        pm = PortfolioManager(sym)
        try:
            pm.refresh_live()
        except Exception as e:
            print(f"[DAILY PROFIT GUARD] {sym}: skipped (refresh_live failed: {e})")
            continue

        shares = float(pm.data.get("shares", 0.0) or 0.0)
        avg_price = float(pm.data.get("avg_price", 0.0) or 0.0)
        last_price = float(fetch_latest_price(sym) or 0.0)

        if shares <= 0 or avg_price <= 0 or last_price <= 0:
            print(f"[DAILY PROFIT GUARD] {sym}: skipped (no valid shares/price).")
            continue

        unrealized_pct = (last_price - avg_price) / avg_price

        if unrealized_pct >= PROFIT_TRIGGER_PCT:
            qty = min(int(shares), max(1, int(shares * 0.5)))
            is_full_exit = qty >= int(shares)

            decisions[sym] = {
                "action": "sell",
                "qty": qty,
                "explain": (
                    f"Daily profit guard: SELL {qty} of {int(shares)} at "
                    f"{unrealized_pct:.2%} (trigger {PROFIT_TRIGGER_PCT:.2%}); "
                    + ("one-share position fully exited." if is_full_exit else "one-time half trim.")
                ),
                "priority_rank": 0,
                "exit_reason": "daily_profit_guard",
                "profit_trim_full_exit": is_full_exit,
            }
            any_triggered = True

            print(
                f"[DAILY PROFIT GUARD] TRIGGERED for {sym}: "
                f"unrealized={unrealized_pct:.2%} >= {PROFIT_TRIGGER_PCT:.2%} "
                f"→ SELL {qty} of {int(shares)}."
            )
        else:
            print(
                f"[DAILY PROFIT GUARD] Not triggered for {sym}: "
                f"unrealized={unrealized_pct:.2%} below trigger {PROFIT_TRIGGER_PCT:.2%}."
            )

    if not any_triggered:
        print("[DAILY PROFIT GUARD] No symbols hit the profit trigger this cycle.")

    return decisions


# ---------------------------------------------------------
# Helper for weak market
# ---------------------------------------------------------
def _weak_market(
    symbols: List[str], preds: Dict[str, float], diagnostics: Dict[str, dict] = None
) -> bool:
    """
    Return True if enough of the non-SPY symbols are weak.
    Weakness is defined by:
      - prob_up <= WEAK_PROB_THRESHOLD (existing), OR
      - today's price return <= PRICE_WEAK_THRESHOLD (e.g. -1%)
    """
    etf_symbols = {str(s).upper() for s in WEAK_MARKET_ETF_SYMBOLS}
    universe = [s for s in symbols if str(s).upper() not in etf_symbols]
    if not universe:
        print("WEAK-MARKET: universe empty, treating as NOT weak.")
        return False

    # 1) Probability-based weakness (existing behavior)
    weak_prob = [s for s in universe if preds.get(s, 1.0) <= WEAK_PROB_THRESHOLD]
    prob_ratio = len(weak_prob) / max(len(universe), 1)

    # 2) Price-based weakness (new behavior)
    weak_price = []

    for sym in universe:
        try:
            prev_close = fetch_previous_close(sym)
            if prev_close is None:
                print(f"[WEAK-MARKET PRICE] {sym}: no historical data, skipping.")
                continue

            diag = (diagnostics or {}).get(str(sym).upper(), {}) or {}
            signal_price = diag.get("intraday_momentum_current_price")
            signal_source = str(diag.get("intraday_momentum_source") or "")
            signal_price_fresh = (
                signal_price is not None
                and float(signal_price) > 0
                and (
                    diag.get("intraday_bar_fresh") is True
                    or (
                        signal_source == "yfinance_1m_prepost"
                        and diag.get("pyramid_yahoo_price_fresh") is True
                    )
                )
            )
            last_price = (
                float(signal_price)
                if signal_price_fresh
                else float(fetch_latest_price(sym) or 0.0)
            )

            if prev_close <= 0 or last_price <= 0:
                print(
                    f"[WEAK-MARKET PRICE] {sym}: invalid prices (prev_close={prev_close}, last={last_price}), skipping."
                )
                continue

            ret = (last_price - prev_close) / prev_close
            print(
                f"[WEAK-MARKET PRICE] {sym}: prev_close={prev_close:.2f}, "
                f"last={last_price:.2f}, ret={ret:.2%}, "
                f"source={(signal_source if signal_price_fresh else 'fetch_latest_price')}"
            )

            if ret <= PRICE_WEAK_THRESHOLD:
                weak_price.append(sym)
        except Exception as e:
            print(f"[WEAK-MARKET PRICE] {sym}: error {e}, skipping.")
            continue

    price_ratio = len(weak_price) / max(len(universe), 1)

    # Treat the configured probability boundary as inclusive. With the current
    # four-symbol universe, three weak probabilities are sufficient to block
    # new core entries.
    is_weak = (prob_ratio >= WEAK_RATIO_THRESHOLD) and (
        price_ratio >= PRICE_WEAK_RATIO_THRESHOLD
    )

    print(
        f"[WEAK-MARKET DEBUG] universe={universe} "
        f"weak_prob={weak_prob} (prob_ratio={prob_ratio:.2f}) "
        f"weak_price={weak_price} (price_ratio={price_ratio:.2f}) "
        f"prob_ratio_rule=>={WEAK_RATIO_THRESHOLD:.2f} AND "
        f"price_ratio_threshold={PRICE_WEAK_RATIO_THRESHOLD:.2f} "
        f"is_weak={is_weak}"
    )

    return is_weak


def _any_stock_trade(decisions: Dict[str, dict], symbols: List[str]) -> bool:
    """True if any non-SPY symbol has buy/sell decision."""
    for s in symbols:
        if s in {str(etf).upper() for etf in WEAK_MARKET_ETF_SYMBOLS}:
            continue
        a = (decisions.get(s) or {}).get("action", "hold")
        if a in ("buy", "sell"):
            return True
    return False


# ---------------------------------------------------------
# Evaluate STOP-LOSS / TAKE-PROFIT (universal)
# ---------------------------------------------------------
def check_stop_tp(
    symbol: str,
    price: float,
    pm: PortfolioManager,
    prob_up: float = None,
    effective_buy_threshold: float = None,
):
    """
    Check hard stop-loss / trailing stop / dollar stop / EOD exits
    and NEW soft stop (loss + strong signal disagreement).
    Returns a decision dict or None.
    """
    symbol = str(symbol).upper().strip()

    symbol = symbol.upper()
    shares = float(pm.data.get("shares", 0.0))
    entry_price = float(pm.data.get("avg_price", 0.0))

    if shares <= 0 or entry_price <= 0 or price <= 0:
        return None

    # soft stop: if down ~1.5% even though signal is strong, exit and mark soft_stop ---
    if prob_up is not None and effective_buy_threshold is not None:
        unrealized_pct = (price - entry_price) / entry_price
        if unrealized_pct <= -0.015 and prob_up > effective_buy_threshold:
            # record that we bailed via soft stop today
            _session_state.setdefault("soft_stops", {})[symbol] = _dt.now(
                timezone.utc
            ).isoformat()

            return make_decision(
                "sell",
                int(shares),
                (
                    f"{symbol}: SOFT STOP hit - loss {unrealized_pct:.1%} despite strong signal "
                    f"(prob_up={prob_up:.3f} > BUY={effective_buy_threshold:.3f})."
                ),
                risk_exit="soft_stop",
            )

    # Maintain max_price while holding
    mp = float(pm.data.get("max_price", entry_price) or entry_price)
    if price > mp:
        pm.data["max_price"] = price
        try:
            pm.save()
        except:
            pass
        mp = price

    # helpers
    def _loss_pct() -> float:
        # positive number when losing, e.g. 0.03 == -3%
        return max(0.0, 1.0 - (float(price) / float(entry_price)))

    def _margin_tiered_sell(reason: str, risk_exit: str):
        """
        Sell the position when a risk-management exit is triggered.

        Legacy PDT/day-trade blocking has been removed.

        Under Alpaca's current intraday-margin rules, same-day exits are
        permitted. Accounts below $2,000 are restricted to 1x buying power,
        but are not subject to the old PDT trade-count restriction.
        """
        return make_decision(
            "sell",
            int(shares),
            reason,
            risk_exit=risk_exit,
        )

    # Dynamic primary stop: cap risk by both account equity and position cost.
    # If account equity cannot be read, retain the position-based cap rather
    # than disabling the risk exit.
    position_cost = entry_price * shares
    cap_candidates = []
    position_cap = None
    equity_cap = None

    if MAX_LOSS_PER_POSITION_PCT is not None:
        position_cap = position_cost * float(MAX_LOSS_PER_POSITION_PCT)
        if position_cap > 0:
            cap_candidates.append(position_cap)

    if MAX_LOSS_ACCOUNT_EQUITY_PCT is not None:
        try:
            account_state = account_cache.get_account() or {}
            account_equity = float(account_state.get("equity", 0.0) or 0.0)
        except Exception as exc:
            account_equity = 0.0
            print(f"[WARN] {symbol}: could not read equity for risk cap: {exc}")

        equity_cap = account_equity * float(MAX_LOSS_ACCOUNT_EQUITY_PCT)
        if equity_cap > 0:
            cap_candidates.append(equity_cap)

    if cap_candidates:
        loss_cap = min(cap_candidates)
        unrealized_loss = (entry_price - price) * shares
        if unrealized_loss >= loss_cap:
            cap_details = []
            if equity_cap and equity_cap > 0:
                cap_details.append(
                    f"account={float(MAX_LOSS_ACCOUNT_EQUITY_PCT):.2%} (${equity_cap:.2f})"
                )
            if position_cap and position_cap > 0:
                cap_details.append(
                    f"position={float(MAX_LOSS_PER_POSITION_PCT):.2%} (${position_cap:.2f})"
                )
            return _margin_tiered_sell(
                (
                    f"{symbol}: RISK-STOP hit - loss ${unrealized_loss:.2f} "
                    f">= effective cap ${loss_cap:.2f} "
                    f"(min of {', '.join(cap_details)})"
                ),
                "dynamic_risk_stop",
            )

    # Optional legacy fixed-dollar stop.
    if MAX_LOSS_PER_TRADE is not None:
        unrealized_loss = (entry_price - price) * shares
        if unrealized_loss >= MAX_LOSS_PER_TRADE:
            return _margin_tiered_sell(
                f"{symbol}: DOLLAR-STOP hit - loss ${unrealized_loss:.2f} >= cap ${MAX_LOSS_PER_TRADE:.2f}",
                "dollar_stop",
            )
    # ---------------------------------------------------------------------

    # 1) HARD STOP-LOSS
    if price <= entry_price * STOP_LOSS:
        return _margin_tiered_sell(
            f"{symbol}: STOP-LOSS hit {price:.2f} <= {STOP_LOSS*100:.1f}% of entry {entry_price:.2f}",
            "hard_stop",
        )

    # After a +1% high, lock at least +0.20% or trail the high by 0.75%,
    # whichever yields the higher floor. Keep this as a normal profit exit so
    # a valid same-day re-entry uses the standard cooldown.
    if mp >= entry_price * (1.0 + float(PROFIT_FLOOR_ACTIVATE_PCT)):
        profit_floor = max(
            entry_price * (1.0 + float(PROFIT_FLOOR_MIN_LOCK_PCT)),
            mp * (1.0 - float(PROFIT_FLOOR_TRAIL_PCT)),
        )
        if price <= profit_floor:
            return make_decision(
                "sell",
                int(shares),
                (
                    f"{symbol}: PROFIT FLOOR hit {price:.2f} <= {profit_floor:.2f}; "
                    f"high={mp:.2f}, minimum lock="
                    f"{float(PROFIT_FLOOR_MIN_LOCK_PCT):.2%}, "
                    f"trail={float(PROFIT_FLOOR_TRAIL_PCT):.2%}."
                ),
                exit_reason="profit_floor",
            )

    # 2) TRAILING STOP: remain armed after the high-water mark activates it.
    if mp >= entry_price * TRAIL_ACTIVATE:
        trail_level = mp * TRAIL_STOP
        if price <= trail_level:
            return _margin_tiered_sell(
                (
                    f"{symbol}: TRAIL-STOP hit {price:.2f} <= {TRAIL_STOP*100:.1f}% of max {mp:.2f} "
                    f"(activated after +{(TRAIL_ACTIVATE-1)*100:.1f}% profit)"
                ),
                "trailing_stop",
            )

    # fix: EOD exit - don't hold a losing position overnight ---------
    try:
        _ny = pytz.timezone("America/New_York")
        _now_ny = _dt.now(_ny)
        _mins_to_close = (16 * 60) - (_now_ny.hour * 60 + _now_ny.minute)
        _is_near_close = 0 <= _mins_to_close <= 30  # last 30min: 3:30-4:00 PM ET

        if _is_near_close and price < entry_price * 0.99:
            return _margin_tiered_sell(
                f"{symbol}: EOD exit - down {((price/entry_price)-1):.1%} at close "
                f"(avoiding overnight risk, entry=${entry_price:.2f})",
                "eod_loss_exit",
            )
    except Exception:
        pass
    # ---------------------------------------------------------------------

    return None


# ---------------------------------------------------------
# Per-symbol trading logic (baseline)
# ---------------------------------------------------------
def should_trade(
    symbol: str,
    prob_up: float,
    total_symbols: int = 1,
    concurrent_buys: int = 1,
    available_cash: float = None,
    diagnostics: Dict[str, dict] = None,
):

    d_diag = (diagnostics or {}).get(symbol.upper(), {}) or {}

    pm = PortfolioManager(symbol)
    try:
        pm.refresh_live()
    except:
        pass

    shares = float(pm.data.get("shares", 0.0))
    cash = float(pm.data.get("cash", 0.0))
    if d_diag.get("pyramid_yahoo_price_fresh") is True:
        price = _safe_float(d_diag.get("intraday_momentum_current_price"), None)
    else:
        price = fetch_latest_price(symbol)

    if price is None or price <= 0:
        return make_decision("hold", 0, f"{symbol}: no valid price.")

    if available_cash is not None:
        cash = float(available_cash)

    # ---------------------------------------------------------
    # Allocation logic
    # ---------------------------------------------------------
    if total_symbols == 1:
        max_invest = cash
    elif total_symbols == 2:
        max_invest = cash * RISK_FRACTION if concurrent_buys == 2 else cash
    else:
        max_invest = cash * RISK_FRACTION

    # ---------------------------------------------------------
    # Effective thresholds (artifact / model aware)
    # ---------------------------------------------------------
    effective_buy_threshold = _effective_buy_threshold(symbol, diagnostics)
    effective_sell_threshold = _effective_sell_threshold(symbol, diagnostics)
    effective_pyramid_threshold = _effective_pyramid_threshold(symbol, diagnostics)
    effective_full_pyramid_threshold = _effective_full_pyramid_threshold(
        symbol, diagnostics
    )

    if shares > 0 or prob_up < effective_buy_threshold:
        _session_state["mr_reversal_counts"].pop(symbol.upper(), None)

    # ---------------------------------------------------------
    # Explanation prefix
    # ---------------------------------------------------------
    explain = (
        f"{symbol}: prob_up={prob_up:.3f} "
        f"(BUY>={effective_buy_threshold:.3f}, "
        f"SELL<={effective_sell_threshold:.3f}, "
        f"shares={shares:.4g}). "
    )

    # ---------------------------------------------------------
    # Intraday momentum (price-direction filter)
    # Use diagnostics: intraday_mom > 0 => price going up
    # ---------------------------------------------------------
    intraday_mom = d_diag.get("intraday_mom")
    momentum_confirmed = _momentum_is_confirmed(d_diag)

    # Risk exits are evaluated before should_trade() by the orchestrator. When
    # both active two-stage models expect no meaningful move, keep the current
    # position and suppress model-driven entries, pyramids, and exits.
    no_meaningful_move = d_diag.get("movement_expected") is False
    session_return = _safe_float(d_diag.get("session_return"), None)

    # A persistent early warning can exit near breakeven before the wider
    # confirmed-loss safeguard.
    if shares > 0:
        deterioration_exit = _confirmed_deterioration_exit(
            symbol,
            shares,
            price,
            float(pm.data.get("avg_price", 0.0) or 0.0),
            diagnostics,
        )
        if deterioration_exit is not None:
            return deterioration_exit

    # A confirmed loss exit is risk-driven and therefore bypasses the
    # 45-minute minimum hold used only for ordinary model exits.
    if shares > 0:
        confirmed_loss = _confirmed_loss_exit(
            symbol,
            shares,
            price,
            float(pm.data.get("avg_price", 0.0) or 0.0),
            prob_up,
            effective_sell_threshold,
            diagnostics,
        )
        if confirmed_loss is not None:
            return confirmed_loss

    # The movement gate and session-return filter suppress entries and pyramids.
    # They intentionally do not delay signal exits for an existing position.
    if prob_up >= effective_buy_threshold:
        if no_meaningful_move:
            return make_decision(
                "hold",
                0,
                explain + "HOLD - two-stage movement gate expects no meaningful move.",
            )
        if (session_return is not None and session_return <= float(BUY_SESSION_RETURN_FLOOR)
            and not (momentum_confirmed and intraday_mom is not None and intraday_mom > 0)
            and not (shares <= 0 and momentum_confirmed
                     and intraday_mom is not None and intraday_mom <= 0)):
            return make_decision(
                "hold",
                0,
                explain + f"HOLD - entry blocked while session return is "
                f"{session_return:.2%} <= {float(BUY_SESSION_RETURN_FLOOR):.2%}.",
            )

    # ---------------------------------------------------------
    # If already in a position, don't pyramid by default
    # ---------------------------------------------------------
    if shares > 0 and prob_up >= effective_buy_threshold:
        daily_only_pyramid = _daily_only_pyramid_context(d_diag)
        if daily_only_pyramid:
            fresh_price, blocked_reason = _daily_only_pyramid_confirmation(symbol, d_diag)
            if fresh_price is None:
                return make_decision(
                    "hold", 0, explain + "HOLD - daily-only pyramid blocked: " + blocked_reason + "."
                )
            price = fresh_price["price"]
            effective_pyramid_threshold = effective_buy_threshold
            explain += (
                f"Daily-only pyramid eligibility uses BUY>={effective_buy_threshold:.3f}; "
                f"fresh price={price:.4f} source={fresh_price['source']} "
                f"age={fresh_price['age_seconds']:.1f}s; positive momentum confirmed. "
            )

        # -- Guard 2: add only after the existing position confirms --------
        if (
            not daily_only_pyramid
            and d_diag.get("intraday_momentum_source") == "yfinance_1m_prepost"
            and d_diag.get("pyramid_yahoo_price_fresh") is not True
        ):
            return make_decision(
                "hold",
                0,
                explain
                + "HOLD - pyramid requires a Yahoo 1-minute price no more than "
                "90 seconds old when Alpaca bars are unavailable.",
            )

        avg_cost = float(pm.data.get("avg_price", 0.0))
        if avg_cost <= 0:
            return make_decision(
                "hold",
                0,
                explain + "HOLD - pyramid blocked; average entry is unavailable.",
            )
        if session_return is None:
            return make_decision(
                "hold",
                0,
                explain + "HOLD - pyramid requires session-return data; "
                "current value is unavailable.",
            )

        if not momentum_confirmed or intraday_mom is None or intraday_mom <= 0:
            detail = "unavailable" if intraday_mom is None else f"{intraday_mom:.3%}"
            return make_decision(
                "hold",
                0,
                explain + f"HOLD - pyramid requires positive intraday momentum "
                f"(current={detail}).",
            )

        confirmation_checks = (
            ("time-normalized volume", _safe_float(d_diag.get("volume_time_ratio"), None),
             float(CONFIRMED_PYRAMID_MIN_VOLUME_TIME_RATIO), True),
        )
        failed_confirmations = []
        for label, value, minimum, inclusive in confirmation_checks:
            # Missing/invalid volume is not evidence of weak participation.
            # Keep the threshold as a veto only for a measured finite ratio.
            if value is None or not np.isfinite(value):
                explain += "Time-normalized volume unavailable; volume check skipped. "
                continue
            failed = value < minimum if inclusive else value <= minimum
            if failed:
                detail = "unavailable" if value is None else f"{value:.3%}"
                operator = ">=" if inclusive else ">"
                failed_confirmations.append(
                    f"{label}={detail} (requires {operator}{minimum:.3%})"
                )
        if failed_confirmations:
            return make_decision(
                "hold",
                0,
                explain
                + "HOLD - pyramid confirmation incomplete: "
                + "; ".join(failed_confirmations)
                + ".",
            )

        # Permit confirmed additions through a 5% position gain.
        avg_cost = float(pm.data.get("avg_price", 0.0))
        if avg_cost > 0 and price > avg_cost:
            run_up_pct = (price - avg_cost) / avg_cost
            if run_up_pct > 0.05:
                return make_decision(
                    "hold",
                    0,
                    explain + f"HOLD - pyramid blocked, already up {run_up_pct:.1%} "
                    f"from entry ${avg_cost:.2f} (chasing prevention).",
                )

        # -- Reduce add size in a red session or weak broad market --------
        pyramid_size_multiplier = 1.0
        pyramid_size_reasons = []
        if session_return < 0:
            pyramid_size_multiplier *= 0.50
            pyramid_size_reasons.append(
                f"session return {session_return:.2%} is negative"
            )
        if prob_up < effective_full_pyramid_threshold:
            pyramid_size_multiplier *= 0.50
            pyramid_size_reasons.append(
                f"probability {prob_up:.3f} is below the full-size threshold "
                f"{effective_full_pyramid_threshold:.3f}"
            )
        try:
            spy_df = fetch_historical_data("SPY", period="5d", interval="15m")
            if spy_df is not None and len(spy_df) >= 8:
                spy_close = spy_df["Close"]
                if isinstance(spy_close, pd.DataFrame):
                    spy_close = spy_close.iloc[:, 0]
                spy_recent = float(spy_close.iloc[-1])
                spy_2h_ago = float(spy_close.iloc[-8])  # ~2h ago (8 x 15min bars)
                spy_trend = (spy_recent - spy_2h_ago) / spy_2h_ago
                if spy_trend < -0.01:  # SPY down more than 1% across eight bars
                    pyramid_size_multiplier *= 0.50
                    pyramid_size_reasons.append(
                        f"SPY declined {spy_trend:.2%} over 2h"
                    )
        except Exception:
            pass
        pyramid_size_note = ""
        if pyramid_size_reasons:
            pyramid_size_note = (
                f" Size reduced to {pyramid_size_multiplier:.0%} because "
                + " and ".join(pyramid_size_reasons)
                + "."
            )

        # ---------------------------------------------------------
        # Only allow pyramiding above the stronger pyramid threshold
        # ---------------------------------------------------------
        if prob_up < effective_pyramid_threshold:
            return make_decision(
                "hold",
                0,
                explain + f"HOLD - already in position (shares={shares:g}); "
                f"pyramiding requires prob>={effective_pyramid_threshold:.3f} "
                f"(current={prob_up:.3f}).",
            )

        pyramid_allowed, pyramid_reason = _pyramid_allowed(symbol)
        if not pyramid_allowed:
            return make_decision("hold", 0, explain + pyramid_reason)

        # Pyramiding: use full available cash, not fractional allocation
        affordable = int(cash // price)

        # Apply position limits
        qty = apply_position_limits(
            affordable,
            price,
            cash,
            symbol,
            current_position_value=shares * price,
            is_pyramid=True,
        )
        if qty > 0 and pyramid_size_multiplier < 1.0:
            # Preserve a valid one-share opportunity while halving every
            # larger addition after the ordinary cash and exposure caps.
            qty = max(1, int(qty * pyramid_size_multiplier))

        # Flat re-entries observe the ordinary sell cooldown. Pyramids do not
        # wait after a normal sell; the post-stop lock above still applies.
        allowed, cooldown_reason = _rebuy_allowed(
            symbol,
            prob_up,
            diagnostics,
            is_pyramid=True,
        )

        if not allowed:
            return make_decision(
                "hold",
                0,
                explain + " " + cooldown_reason,
            )

        if qty > 0:
            return make_decision(
                "buy",
                qty,
                explain + f"PYRAMID BUY - adding to position "
                f"(current={shares:g}, new={qty}, prob={prob_up:.3f})."
                + pyramid_size_note,
                pyramid=True,
            )
        else:
            return make_decision(
                "hold",
                0,
                explain + f"HOLD - pyramiding signal but insufficient cash "
                f"(available=${cash:.2f}).",
            )

    # ---------------------------------------------------------
    # BUY - with session-state rebuy guard
    # Now: prob_up must clear buy threshold AND intraday momentum positive
    # ---------------------------------------------------------
    if prob_up >= effective_buy_threshold:

        mr_reversal_entry = False

        # A confirmed mean-reversion turn may enter before the slower one-hour
        # momentum measure crosses zero. Momentum-regime entries retain the
        # original positive-momentum requirement.
        if momentum_confirmed and intraday_mom is not None and intraday_mom <= 0:
            reversal_confirmed, confirmation_count = _confirmed_mr_reversal_entry(
                symbol,
                prob_up,
                effective_buy_threshold,
                diagnostics,
            )
            if not reversal_confirmed:
                confirmation_detail = (
                    f"; reversal confirmation {confirmation_count}/"
                    f"{int(MR_REVERSAL_CONFIRM_CYCLES)}"
                    if confirmation_count > 0
                    else ""
                )
                return make_decision(
                    "hold",
                    0,
                    explain + f"HOLD - final_prob>=BUY threshold but intraday momentum "
                    f"is non-positive ({intraday_mom:.3%}); waiting for "
                    f"price to turn up{confirmation_detail}.",
                )
            mr_reversal_entry = True

        # Check if this is a same-day rebuy
        is_same_day_rebuy = shares <= 0 and symbol.upper() in _session_state["buys"]
        if is_same_day_rebuy:
            allowed, reason = _rebuy_allowed(symbol, prob_up, diagnostics)
            if not allowed:
                return make_decision("hold", 0, explain + reason)
            else:
                print(f"[REBUY] {reason}")

        affordable = int(cash // price)
        target = int(max_invest // price)
        qty = min(affordable, target)
        initial_exposure_pct = (
            float(MR_REVERSAL_INITIAL_POSITION_EQUITY_PCT)
            if mr_reversal_entry
            else exceptional_initial_exposure_pct(symbol, prob_up, diagnostics)
        )
        confirmed_rebuy = False
        if is_same_day_rebuy and not mr_reversal_entry:
            rebuy_exposure_pct = confirmed_rebuy_exposure_pct(
                symbol,
                prob_up,
                diagnostics,
            )
            if rebuy_exposure_pct > float(INITIAL_POSITION_EQUITY_PCT):
                initial_exposure_pct = rebuy_exposure_pct
                confirmed_rebuy = True
        qty = apply_position_limits(
            qty,
            price,
            cash,
            symbol,
            is_confirmed_rebuy=confirmed_rebuy,
            initial_exposure_pct=initial_exposure_pct,
        )

        if qty > 0:
            if mr_reversal_entry:
                return make_decision(
                    "buy",
                    qty,
                    explain
                    + "MR REVERSAL BUY - two-cycle turn confirmed while one-hour "
                    f"momentum remains {intraday_mom:.3%}. qty={qty}",
                    mr_reversal=True,
                    initial_exposure_pct=initial_exposure_pct,
                )
            if confirmed_rebuy:
                return make_decision(
                    "buy",
                    qty,
                    explain + "CONFIRMED REBUY - trend resumed with probability, "
                    f"VWAP, relative-strength, and volume confirmation. qty={qty}",
                    confirmed_rebuy=True,
                    initial_exposure_pct=initial_exposure_pct,
                )
            return make_decision(
                "buy", qty, explain + f"BUY. qty={qty}",
                initial_exposure_pct=initial_exposure_pct,
            )

        return make_decision(
            "hold", 0, explain + "BUY signal but insufficient cash.",
            entry_candidate=True, initial_exposure_pct=initial_exposure_pct,
            confirmed_rebuy=confirmed_rebuy, mr_reversal=mr_reversal_entry,
        )

    # ---------------------------------------------------------
    # Guard 3: minimum hold time before signal-based sell
    # ---------------------------------------------------------
    if prob_up <= effective_sell_threshold:
        if shares > 0:
            entry_ts = pm.data.get("entry_time")
            if entry_ts:
                try:
                    entry_dt = _dt.fromisoformat(entry_ts)
                    held_min = (_dt.utcnow() - entry_dt).total_seconds() / 60
                    if held_min < 45:
                        return make_decision(
                            "hold",
                            0,
                            explain + f"SELL deferred - held only {held_min:.0f}min "
                            f"(min=45min).",
                        )
                except Exception:
                    pass

            trend_protection = _trend_protected_sell_reason(
                symbol,
                price,
                float(pm.data.get("avg_price", 0.0) or 0.0),
                prob_up,
                diagnostics,
            )
            if trend_protection is not None:
                return make_decision(
                    "hold",
                    0,
                    explain + trend_protection,
                    trend_protected_sell=True,
                )

            return make_decision(
                "sell", int(shares), explain + f"SELL. qty={int(shares)}"
            )

        return make_decision("hold", 0, explain + "SELL signal but no position.")

    # ---------------------------------------------------------
    # HOLD
    # ---------------------------------------------------------
    return make_decision("hold", 0, explain + "Within thresholds -> HOLD.")


# ============================================================
# MOMENTUM BREAKOUT DETECTION
# ============================================================
def check_momentum_breakout(sym: str, diagnostics: dict, preds: dict) -> tuple:
    """
    Detect strong momentum breakouts that model might underestimate.
    Returns: (force_buy: bool, reason: str)
    """
    import pandas as pd

    d = diagnostics.get(sym, {})
    prob = preds.get(sym, 0.0)

    # Get momentum metrics
    mom = d.get("intraday_mom")
    vol = d.get("intraday_vol")
    price = d.get("intraday_momentum_current_price") or d.get("price")

    if not _momentum_is_confirmed(d) or not all([mom is not None, price]):
        return False, ""

    try:
        mom = float(mom)
        vol = float(vol) if vol else 0.0
        price = float(price)

        # Fetch 50-day MA for trend context
        df = fetch_historical_data(sym, period="3mo", interval="1d")
        if df is None or len(df) < 50:
            return False, ""

        # âœ… FIX: Extract scalar value from Series
        close_series = df["Close"]
        if isinstance(close_series, pd.DataFrame):
            close_series = close_series.iloc[:, 0]

        ma50_series = close_series.rolling(50).mean()
        ma50 = float(ma50_series.iloc[-1])  # âœ… Convert to scalar

        # Calculate how far above MA50
        above_ma = (price - ma50) / ma50

        # BREAKOUT CONDITIONS:
        # 1. Price >3% above 50-day MA (established uptrend)
        # 2. Intraday momentum >1% (strong continuation)
        # 3. Model at least neutral (prob >= 0.45)
        # 4. High volatility confirms real move (vol > 1.5%)

        if (
            above_ma > 0.02  # âœ… LOWERED: 2% above MA50 (was 3%)
            and mom > 0.008  # âœ… LOWERED: 0.8% hourly momentum (was 1%)
            and prob >= 0.52  # âœ… LOWERED: Model prob >=50% (was 45%)
            and vol > 0.012
        ):  # âœ… LOWERED: Vol >1.2% (was 1.5%)

            return True, (
                f"[MOMENTUM BREAKOUT] {sym}: "
                f"+{above_ma:.1%} above MA50, "
                f"mom_1h={mom:.2%}, "
                f"vol={vol:.2%}, "
                f"model_prob={prob:.1%}"
            )

    except Exception as e:
        print(f"[WARN] Momentum breakout check failed for {sym}: {e}")

    return False, ""


def check_relative_momentum_entry(
    sym: str,
    diagnostics: dict,
    preds: dict,
    now_ny=None,
) -> tuple:
    """Return a guarded early relative-strength entry score and explanation."""
    d = (diagnostics or {}).get(sym, {}) or {}

    # Allow the legacy NVDA momentum artifact to act below the ordinary blend
    # floor only when current market evidence independently confirms the move.
    # Existing positions remain subject to the normal pyramid path.
    if sym.upper() == "NVDA":
        nvda_result = _check_nvda_guarded_momentum_entry(
            sym, diagnostics, preds, now_ny=now_ny
        )
        if nvda_result[0]:
            return nvda_result

    # A weak daily probability can drag a confirmed intraday continuation
    # below the ordinary blended threshold. Apply the same guarded path across
    # the stock universe; low time-adjusted volume receives smaller sizing.
    if sym.upper() in {str(item).upper() for item in GUARDED_MOMENTUM_SYMBOLS}:
        guarded_result = _check_guarded_momentum_entry(sym, diagnostics, now_ny=now_ny)
        if guarded_result[0]:
            return guarded_result

    return False, 0.0, f"[RELATIVE REJECT] {sym}: generic relative entry disabled"


def _check_nvda_guarded_momentum_entry(
    sym: str,
    diagnostics: dict,
    preds: dict,
    now_ny=None,
) -> tuple:
    """Allow a confirmed NVDA continuation entry below its ordinary floor."""
    d = (diagnostics or {}).get(sym, {}) or {}
    if not bool(NVDA_GUARDED_MOMENTUM_ENTRY_ENABLED):
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: disabled"
    if float(d.get("relative_market_available", 0.0) or 0.0) < 1.0:
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: benchmark unavailable"
    if d.get("movement_expected") is False:
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: movement_expected=False"
    if d.get("intraday_model_used") != "intraday_mom":
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: momentum model inactive"
    if not _momentum_is_confirmed(d):
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: 45-90m momentum unconfirmed"

    values = {}
    for name in (
        "session_return",
        "relative_return_4",
        "volume_time_ratio",
        "intraday_mom",
    ):
        try:
            values[name] = float(d.get(name))
        except (TypeError, ValueError):
            return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: missing {name}"

    probability = float((preds or {}).get(sym, 0.0) or 0.0)
    now_ny = now_ny or _dt.now(NY_TZ)
    minute = now_ny.hour * 60 + now_ny.minute
    if not (9 * 60 + 45 <= minute < 15 * 60):
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: outside entry window"

    failures = []
    if probability < float(NVDA_MOMENTUM_FINAL_PROB_MIN):
        failures.append(
            f"final_prob={probability:.3f} < "
            f"{float(NVDA_MOMENTUM_FINAL_PROB_MIN):.3f}"
        )
    if values["intraday_mom"] <= 0.0:
        failures.append(f"momentum={values['intraday_mom']:.2%} <= 0")
    if values["session_return"] <= 0.0:
        failures.append(f"session={values['session_return']:.2%} <= 0")
    if values["relative_return_4"] <= float(NVDA_MOMENTUM_MIN_RELATIVE_60M):
        failures.append(
            f"rel_60m={values['relative_return_4']:.2%} <= "
            f"{float(NVDA_MOMENTUM_MIN_RELATIVE_60M):.2%}"
        )
    if values["volume_time_ratio"] < float(NVDA_MOMENTUM_MIN_VOLUME_TIME_RATIO):
        failures.append(
            f"volume_time={values['volume_time_ratio']:.2f} < "
            f"{float(NVDA_MOMENTUM_MIN_VOLUME_TIME_RATIO):.2f}"
        )
    if failures:
        return False, 0.0, f"[NVDA MOMENTUM REJECT] {sym}: " + "; ".join(failures)

    score = (
        probability
        + values["relative_return_4"]
    )
    reason = (
        f"[NVDA GUARDED MOMENTUM] {sym}: final_prob={probability:.3f}, "
        f"session={values['session_return']:.2%}, "
        f"rel_60m={values['relative_return_4']:.2%}, "
        f"volume_time={values['volume_time_ratio']:.2f}, "
        f"initial_exposure="
        f"{float(NVDA_MOMENTUM_INITIAL_POSITION_EQUITY_PCT):.0%}"
    )
    return True, float(score), reason


def _check_guarded_momentum_entry(
    sym: str,
    diagnostics: dict,
    now_ny=None,
) -> tuple:
    """Allow a confirmed intraday-momentum entry below its blend floor."""
    label = sym.upper()
    d = (diagnostics or {}).get(sym, {}) or {}
    if float(d.get("relative_market_available", 0.0) or 0.0) < 1.0:
        return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: benchmark unavailable"
    if d.get("movement_expected") is False:
        return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: movement_expected=False"
    if d.get("intraday_model_used") != "intraday_mom":
        return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: momentum model inactive"
    if not _momentum_is_confirmed(d):
        return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: 45-90m momentum unconfirmed"

    values = {}
    for name in (
        "intraday_prob",
        "session_return",
        "relative_session_return",
        "volume_time_ratio",
        "intraday_mom",
    ):
        try:
            values[name] = float(d.get(name))
        except (TypeError, ValueError):
            return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: missing {name}"

    now_ny = now_ny or _dt.now(NY_TZ)
    minute = now_ny.hour * 60 + now_ny.minute
    if not (9 * 60 + 45 <= minute < 15 * 60):
        return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: outside entry window"

    artifact_threshold = _safe_float(d.get("intraday_decision_threshold"), None)
    probability_floor = float(GUARDED_MOMENTUM_MIN_PROBABILITY_FLOOR)
    if artifact_threshold is not None and np.isfinite(artifact_threshold):
        probability_floor = max(
            probability_floor,
            float(artifact_threshold) + float(MODEL_ENTRY_BUFFER),
        )
    if label == "AAPL":
        probability_floor = max(
            probability_floor,
            float(GUARDED_MOMENTUM_AAPL_MIN_PROBABILITY),
        )
    probability_floor = min(0.95, probability_floor)

    failures = []
    if values["intraday_prob"] < probability_floor:
        failures.append(
            f"intraday_prob={values['intraday_prob']:.3f} < "
            f"symbol_floor={probability_floor:.3f}"
        )
    if values["session_return"] <= 0.0:
        failures.append(f"session={values['session_return']:.2%} <= 0")
    if GUARDED_MOMENTUM_MIN_RELATIVE_SESSION is not None and values[
        "relative_session_return"
    ] < float(GUARDED_MOMENTUM_MIN_RELATIVE_SESSION):
        failures.append(
            f"vs_SPY={values['relative_session_return']:.2%} < "
            f"{float(GUARDED_MOMENTUM_MIN_RELATIVE_SESSION):.2%}"
        )
    if values["intraday_mom"] <= 0.0:
        failures.append(f"momentum={values['intraday_mom']:.2%} <= 0")
    if failures:
        return False, 0.0, f"[GUARDED MOMENTUM REJECT] {sym}: " + "; ".join(failures)

    score = (
        values["intraday_prob"]
        + 2.0 * values["relative_session_return"]
    )
    size_multiplier = (
        float(GUARDED_MOMENTUM_LOW_VOLUME_SIZE_MULTIPLIER)
        if values["volume_time_ratio"] < float(GUARDED_MOMENTUM_MIN_VOLUME_TIME_RATIO)
        else 1.0
    )
    reason = (
        f"[GUARDED MOMENTUM] {label}: intraday_prob={values['intraday_prob']:.3f}, "
        f"prob_floor={probability_floor:.3f}, "
        f"session={values['session_return']:.2%}, "
        f"vs_SPY={values['relative_session_return']:.2%}, "
        f"volume_time={values['volume_time_ratio']:.2f}, "
        f"size={size_multiplier:.0%}"
    )
    return True, float(score), reason


def _check_aapl_guarded_momentum_entry(
    sym: str,
    diagnostics: dict,
    now_ny=None,
) -> tuple:
    """Backward-compatible wrapper for callers and historical tests."""
    return _check_guarded_momentum_entry(sym, diagnostics, now_ny=now_ny)


# ---------------------------------------------------------
# NVDA-priority coordinator
# ---------------------------------------------------------
def funding_buy_is_valid(symbol, decision, diagnostics):
    """Recheck a linked destination against the cycle's final diagnostics."""
    if not is_new_entry_allowed(symbol):
        return False
    diag = (diagnostics or {}).get(symbol, {}) or {}
    probability = _safe_float(diag.get("final_prob"), None)
    if probability is None or not np.isfinite(probability) or diag.get("movement_expected") is False:
        return False
    allowed, _ = _rebuy_allowed(symbol, probability, diagnostics)
    if not allowed:
        return False
    if decision.get("nvda_guarded_momentum"):
        return _check_nvda_guarded_momentum_entry(symbol, diagnostics, {symbol: probability})[0]
    if decision.get("relative_momentum"):
        return check_relative_momentum_entry(symbol, diagnostics, {symbol: probability})[0]
    if decision.get("momentum_override"):
        return check_momentum_breakout(symbol, diagnostics, {symbol: probability})[0]
    return probability >= _effective_buy_threshold(symbol, diagnostics)


def compute_strategy_decisions(
    predictions: Dict[str, float],
    symbols: List[str] = None,
    diagnostics: Dict[str, dict] = None,
    session_state: dict = None,
):

    # Merge caller-supplied session state into the module-level store
    if session_state is not None:
        for key in ("buys", "sells", "flattened"):
            val = session_state.get(key)
            if isinstance(val, (set, list)):
                _session_state[key].update(val)
        buy_times = session_state.get("buy_times")
        if isinstance(buy_times, dict):
            _session_state["buy_times"].update(buy_times)

    spy_sym = SPY_SYMBOL.upper()
    qqq_sym = QQQ_SYMBOL.upper()
    etf_symbols = {str(s).upper() for s in WEAK_MARKET_ETF_SYMBOLS}

    if symbols is None:
        symbols = list(predictions.keys())

    symbols = [s.upper() for s in symbols]
    preds = {k.upper(): v for k, v in predictions.items()}
    core_symbols = [s for s in symbols if s not in etf_symbols]

    # ---------------------------------------------------------
    # BUY GUARDRAIL HELPERS (use intraday diagnostics)
    # ---------------------------------------------------------
    diagnostics = diagnostics or {}

    # -- Fix 4: reduce intraday weight in first 30min after open ----------
    _ny = pytz.timezone("America/New_York")
    _now_ny = _dt.now(_ny)
    _market_open_min = (_now_ny.hour * 60 + _now_ny.minute) - (9 * 60 + 30)
    _opening_window = 0 <= _market_open_min <= 30

    if _opening_window:
        print(
            f"[WEIGHT] First 30min of session - capping intraday weight to 0.30 for all symbols"
        )
        for sym in list(diagnostics.keys()):
            d = diagnostics[sym]
            if isinstance(d, dict) and d.get("intraday_weight") is not None:
                try:
                    d["intraday_weight"] = min(float(d["intraday_weight"]), 0.30)
                except Exception:
                    pass
    # ---------------------------------------------------------------------

    def _diag(sym: str) -> dict:
        return diagnostics.get(sym.upper()) or {}

    def _block_buy_on_weak_volume(sym: str) -> bool:
        """
        Guardrail: avoid full-size BUY when intraday volume is weak
        relative to its recent average.

        Returns True if volume is too weak for the current regime.
        """
        blocked, ratio, minimum = _core_entry_volume_block(_diag(sym))
        if blocked:
            print(
                f"[VOLUME-TIME BLOCK] {sym}: volume_time_ratio={ratio:.2f} "
                f"< {minimum:.2f}"
            )
        return blocked

    def _block_buy_overbought(sym: str) -> bool:
        """Block buy if RSI indicates overbought conditions."""
        try:
            df = fetch_historical_data(sym, period="1mo", interval="1d")
            if df is None or len(df) < 15:
                return False

            close = df["Close"]
            close = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close

            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rs = gain / loss.replace(0, 1e-9)
            rsi = float((100 - 100 / (1 + rs)).iloc[-1])

            blocked, detail = _overbought_entry_is_extended(rsi, _diag(sym))
            if blocked:
                print(f"[RSI BLOCK] {sym} {detail} - extended, blocking BUY")
                return True
            if rsi > float(OVERBOUGHT_RSI_THRESHOLD):
                print(f"[RSI PASS] {sym} {detail} - confirmed trend is not extended")
        except Exception:
            pass
        return False

    def _is_buy(sym: str) -> bool:
        """
        Core BUY predicate used for AAPL/ABBV/PLTR and other symbols.

        Returns True only if:
        - final_prob >= BUY_THRESHOLD
        - NOT blocked by momentum pullback guard
        - NOT blocked by weak volume guard
        """
        threshold = _effective_buy_threshold(sym, diagnostics)
        if _diag(sym).get("movement_expected") is False:
            print(f"[DEBUG _is_buy] {sym} BLOCKED: no meaningful move expected")
            return False
        session_return = _safe_float(_diag(sym).get("session_return"), None)
        momentum = _safe_float(_diag(sym).get("intraday_mom"), None)
        if (session_return is not None and session_return <= float(BUY_SESSION_RETURN_FLOOR)
            and not (_momentum_is_confirmed(_diag(sym))
                     and momentum is not None and momentum > 0)):
            print(
                f"[DEBUG _is_buy] {sym} BLOCKED: session return "
                f"{session_return:.2%} <= {float(BUY_SESSION_RETURN_FLOOR):.2%}"
            )
            return False
        if preds.get(sym, 0.0) < threshold:
            print(
                f"[DEBUG _is_buy] {sym} BLOCKED: prob={preds.get(sym,0):.3f} < threshold={threshold}"
            )
            return False

        if _block_buy_on_weak_volume(sym):
            print(f"[DEBUG _is_buy] {sym} BLOCKED: weak volume guard")
            return False

        if _block_buy_overbought(sym):
            print(f"[DEBUG _is_buy] {sym} BLOCKED: overbought guard")  # ðŸ†•
            return False

        extended, detail = _momentum_entry_is_extended(_diag(sym))
        if extended:
            print(f"[BLOCK] {sym}: entry blocked - chase conditions ({detail})")
            return False

        # Same-day re-entry uses the effective BUY/pyramid threshold plus the
        # sell/stop cooldowns; no separate REBUY_THRESHOLD buffer applies.
        if sym in _session_state["buys"]:
            allowed, reason = _rebuy_allowed(sym, preds.get(sym, 0.0))
            if not allowed:
                print(f"[DEBUG _is_buy] {sym} BLOCKED: {reason}")
                return False
            else:
                print(f"[DEBUG _is_buy] {sym} REBUY PASSED: {reason}")

        print(f"[DEBUG _is_buy] {sym} PASSED all guards: prob={preds.get(sym,0):.3f}")
        return True

    # Default decisions
    decisions = {s: make_decision("hold", 0, f"{s}: default HOLD") for s in symbols}

    # ---------------------------------------------------------
    # Fetch live state + prices (for stop/tp + funding calcs)
    # ---------------------------------------------------------

    # Fetch account state ONCE
    account_cache.invalidate()  # Fresh data for this strategy cycle
    account_state = account_cache.get_account()
    starting_cash = max(
        0.0, float((account_state or {}).get("cash", 0.0) or 0.0)
    )
    initialize_cash_cap_starting_cash(starting_cash)

    pms = {}
    prices = {}
    for sym in symbols:
        pm = PortfolioManager(sym)
        try:
            pm.refresh_live()
        except:
            pass

        pms[sym] = pm
        d = diagnostics.get(sym.upper()) or {}
        prices[sym] = float(d.get("price") or 0.0) or (fetch_latest_price(sym) or 0.0)

    # Ensure SPY state exists even if not in symbols (safe)
    if spy_sym not in pms:
        pm = PortfolioManager(spy_sym)
        try:
            pm.refresh_live()
        except:
            pass
        pms[spy_sym] = pm
        prices[spy_sym] = fetch_latest_price(spy_sym) or 0.0

    if qqq_sym not in pms:
        pm = PortfolioManager(qqq_sym)
        try:
            pm.refresh_live()
        except Exception:
            pass
        pms[qqq_sym] = pm
        prices[qqq_sym] = fetch_latest_price(qqq_sym) or 0.0

    def spy_shares() -> float:
        return float(pms[spy_sym].data.get("shares", 0.0))

    def spy_price() -> float:
        return float(prices.get(spy_sym, 0.0) or 0.0)

    # ---------------------------------------------------------
    # 1) STOP-LOSS / TAKE-PROFIT always first (including SPY)
    # ---------------------------------------------------------
    sl_tp_decisions = {}
    for sym in symbols:
        price = prices.get(sym, 0.0) or 0.0
        if price > 0:
            d = check_stop_tp(sym, price, pms[sym])
            if d:
                sl_tp_decisions[sym] = d

    if sl_tp_decisions:
        for sym in symbols:
            if sym in sl_tp_decisions:
                decisions[sym] = sl_tp_decisions[sym]
            else:
                decisions[sym] = make_decision(
                    "hold", 0, f"{sym}: HOLD during SL/TP event."
                )
        return decisions

    # ---------------------------------------------------------
    # 2) SPY candidate. Existing positions always get their exit check, while
    # new SPY entries remain restricted to weak markets.
    # ---------------------------------------------------------
    market_is_weak = _weak_market(symbols, preds, diagnostics)
    spy_prob = preds.get(spy_sym)
    spy_shares_now = float(pms[spy_sym].data.get("shares", 0.0) or 0.0)
    spy_candidate = _spy_held_position_exit(
        spy_prob, spy_shares_now, diagnostics
    )
    qqq_candidate = None
    qqq_prob = preds.get(qqq_sym)

    if spy_prob is not None:
        if market_is_weak and spy_candidate is None:
            sh = spy_shares()
            cash = float(pms[spy_sym].data.get("cash", 0.0))
            px = spy_price()

            if px > 0:
                if (diagnostics.get(spy_sym) or {}).get(
                    "movement_expected"
                ) is False and sh <= 0:
                    spy_candidate = make_decision(
                        "hold",
                        0,
                        f"{spy_sym}: SPY fallback HOLD - two-stage movement gate "
                        "expects no meaningful move.",
                    )
                    px = 0.0

            if px > 0:
                spy_entry_threshold = _effective_spy_entry_threshold(diagnostics)
                spy_exit_threshold = _effective_spy_exit_threshold(diagnostics)
                if spy_prob >= spy_entry_threshold:
                    qty = int((cash * SPY_RISK_FRACTION) // px)
                    spy_candidate = make_decision(
                        "buy",
                        max(qty, 0),
                        f"{spy_sym}: SPY fallback BUY - market weak and spy_prob={spy_prob:.3f} >= {spy_entry_threshold}",
                    )
                elif spy_prob <= spy_exit_threshold and sh > 0:
                    spy_candidate = make_decision(
                        "sell",
                        int(sh),
                        f"{spy_sym}: SPY fallback SELL - spy_prob={spy_prob:.3f} <= {spy_exit_threshold}",
                    )
                else:
                    spy_candidate = make_decision(
                        "hold",
                        0,
                        f"{spy_sym}: SPY fallback HOLD - spy_prob={spy_prob:.3f}",
                    )

        # QQQ is considered only when the weak-market gate is on and SPY did
        # not qualify for a positive-size BUY. The final selector preserves
        # SPY priority and all existing ETF exits.
        if market_is_weak and qqq_prob is not None and not (
            spy_candidate is not None
            and spy_candidate.get("action") == "buy"
            and int(spy_candidate.get("qty", 0)) > 0
        ):
            qqq_px = float(prices.get(qqq_sym, 0.0) or 0.0)
            qqq_shares = float(pms[qqq_sym].data.get("shares", 0.0) or 0.0)
            qqq_cash = float(pms[qqq_sym].data.get("cash", 0.0) or 0.0)
            qqq_buy_threshold = max(
                float(QQQ_ENTRY_THRESHOLD),
                _effective_buy_threshold(qqq_sym, diagnostics),
            )
            qqq_sell_threshold = min(
                float(QQQ_EXIT_THRESHOLD),
                _effective_sell_threshold(qqq_sym, diagnostics),
            )
            movement_ok = (
                qqq_shares > 0
                or (diagnostics.get(qqq_sym) or {}).get("movement_expected") is not False
            )
            if qqq_px > 0 and qqq_prob >= qqq_buy_threshold and movement_ok:
                qqq_qty = int((qqq_cash * QQQ_RISK_FRACTION) // qqq_px)
                qqq_candidate = make_decision(
                    "buy", max(qqq_qty, 0),
                    f"{qqq_sym}: second-priority weak-market ETF BUY; SPY did not qualify; "
                    f"prob={qqq_prob:.3f} >= {qqq_buy_threshold:.3f}.",
                )
            elif qqq_prob <= qqq_sell_threshold and qqq_shares > 0:
                qqq_candidate = make_decision(
                    "sell", int(qqq_shares),
                    f"{qqq_sym}: weak-market ETF SELL; prob={qqq_prob:.3f} "
                    f"<= {qqq_sell_threshold:.3f}.",
                )
            else:
                qqq_candidate = make_decision(
                    "hold", 0,
                    f"{qqq_sym}: second-priority ETF HOLD; SPY did not qualify; "
                    f"prob={qqq_prob:.3f}.",
                )

    # ---------------------------------------------------------
    # 3) GLOBAL SELL (core only)
    # ---------------------------------------------------------
    valid_core_preds = [preds[s] for s in core_symbols if s in preds]
    if valid_core_preds and all(p <= SELL_THRESHOLD for p in valid_core_preds):
        for sym in symbols:
            sh = float(pms[sym].data.get("shares", 0.0))
            if sh > 0:
                decisions[sym] = make_decision(
                    "sell", int(sh), f"{sym}: Global SELL - liquidating."
                )
            else:
                decisions[sym] = make_decision(
                    "hold", 0, f"{sym}: Global SELL - no position."
                )
        return decisions

    # Evaluate all ordinary signals before selection or funding. Potential
    # proceeds are used only to size candidates, never treated as filled cash.
    cash_now = max(0.0, float((account_state or {}).get("cash", 0.0) or 0.0))
    shares_now = {sym: float(pm.data.get("shares", 0.0) or 0.0) for sym, pm in pms.items()}
    concurrent_buys = sum(1 for sym in core_symbols if _is_buy(sym))
    for sym in core_symbols:
        decisions[sym] = should_trade(
            sym, preds.get(sym, 0.0), len(core_symbols), concurrent_buys,
            available_cash=cash_now, diagnostics=diagnostics,
        )

    # Independent SELLs retain their own reason and are never funding-only.
    independent_proceeds = sum(
        int((decisions.get(sym) or {}).get("qty", 0)) * float(prices.get(sym, 0.0) or 0.0)
        for sym in core_symbols if (decisions.get(sym) or {}).get("action") == "sell"
    )

    def funding_sources(target):
        # Keep AAPL when it independently qualifies as a BUY. Other BUYs are
        # protected too. SPY is the first funding source, as in the old flow.
        sources = []
        for source in [spy_sym] + [sym for sym in core_symbols if sym != spy_sym]:
            if source == target or shares_now.get(source, 0.0) <= 0:
                continue
            decision = decisions.get(source) or {}
            if decision.get("action") == "sell":
                continue  # Already counted as an independent exit.
            protected = decision.get("action") == "buy" or (source == "AAPL" and _is_buy(source))
            if source != spy_sym and target != "NVDA":
                # Preserve the existing AAPL -> stronger ABBV rotation rule.
                if not (target == "ABBV" and source == "AAPL" and
                        preds.get("ABBV", 0.0) >= preds.get("AAPL", 0.0) + ROTATION_MIN_EDGE):
                    continue
            sources.append(dict(symbol=source, shares=shares_now[source],
                                price=prices.get(source, 0.0), independently_buying=protected))
        return sources

    def candidate_cash(target):
        return cash_now + independent_proceeds + sum(
            int(source["shares"]) * float(source["price"] or 0.0)
            for source in funding_sources(target) if not source["independently_buying"]
        )

    # Resize validated entries with potential proceeds without evaluating the
    # signal twice (mean-reversion confirmation counts are cycle-based).
    for sym in core_symbols:
        decision = decisions[sym]
        if shares_now.get(sym, 0.0) > 0 or not is_new_entry_allowed(sym):
            continue
        if decision.get("action") != "buy" and not decision.get("entry_candidate"):
            continue
        capital = candidate_cash(sym)
        price = float(prices.get(sym, 0.0) or 0.0)
        fraction = (1.0 if sym == "NVDA" else
                    float(RISK_FRACTION) if (len(core_symbols) > 2 or
                    (len(core_symbols) == 2 and concurrent_buys == 2)) else 1.0)
        qty = apply_position_limits(
            int(capital * fraction // price) if price > 0 else 0, price, capital, sym,
            is_confirmed_rebuy=bool(decision.get("confirmed_rebuy")),
            initial_exposure_pct=decision.get("initial_exposure_pct"),
        )
        if qty > 0:
            decisions[sym] = dict(decision, action="buy", qty=qty,
                                  explain=f"{sym}: validated entry sized with potential funding.")

    # ---------------------------------------------------------
    # 4.5) BUY CONFIRMATION GUARDRAIL
    # ---------------------------------------------------------
    def _safe_f(x, default=None):
        try:
            return float(x)
        except Exception:
            return default

    for sym in core_symbols:
        d = decisions.get(sym) or {}
        if d.get("action") == "buy":
            if _block_buy_on_weak_volume(sym):
                decisions[sym] = make_decision(
                    "hold",
                    0,
                    f"{sym}: BUY blocked by weak-volume guardrail.",
                )
                continue

            if _block_buy_overbought(sym):
                decisions[sym] = make_decision(
                    "hold",
                    0,
                    f"{sym}: BUY blocked by overbought RSI guardrail.",
                )
                continue

            extended, detail = _momentum_entry_is_extended(_diag(sym))
            if extended:
                decisions[sym] = make_decision(
                    "hold",
                    0,
                    f"{sym}: BUY blocked by chase guardrail ({detail}).",
                )

    # ============================================================
    # GUARDED RELATIVE-MOMENTUM ENTRY
    # ============================================================
    relative_candidates = []
    for sym in core_symbols if RELATIVE_MOMENTUM_ENTRY_ENABLED else []:
        if not is_new_entry_allowed(sym):
            continue
        qualifies, score, reason = check_relative_momentum_entry(
            sym, diagnostics, preds
        )
        if not qualifies:
            d = (diagnostics or {}).get(sym, {}) or {}
            if reason and (
                float(d.get("session_return", 0.0) or 0.0) >= 0.005
                or float(d.get("relative_session_return", 0.0) or 0.0) >= 0.005
            ):
                print(reason)
            continue
        if float(pms[sym].data.get("shares", 0.0) or 0.0) > 0:
            continue
        guarded_momentum = reason.startswith("[GUARDED MOMENTUM]")
        nvda_guarded_momentum = reason.startswith("[NVDA GUARDED MOMENTUM]")
        if (
            (
                not (guarded_momentum or nvda_guarded_momentum)
                and _block_buy_on_weak_volume(sym)
            )
            or _block_buy_overbought(sym)
        ):
            print(f"[RELATIVE MOMENTUM] {sym} blocked by existing entry guard")
            continue
        allowed, cooldown_reason = _rebuy_allowed(sym, preds.get(sym, 0.0), diagnostics)
        if not allowed:
            print(
                f"[RELATIVE MOMENTUM] {sym} blocked by session lock: "
                f"{cooldown_reason}"
            )
            continue
        size_multiplier = 1.0
        if guarded_momentum:
            volume_time_ratio = _safe_float(_diag(sym).get("volume_time_ratio"), 0.0)
            if volume_time_ratio < float(GUARDED_MOMENTUM_MIN_VOLUME_TIME_RATIO):
                size_multiplier = float(GUARDED_MOMENTUM_LOW_VOLUME_SIZE_MULTIPLIER)
        initial_exposure_pct = (
            float(NVDA_MOMENTUM_INITIAL_POSITION_EQUITY_PCT)
            if nvda_guarded_momentum
            else None
        )
        confirmed_rebuy = False
        if sym.upper() in _session_state["buys"]:
            rebuy_exposure_pct = confirmed_rebuy_exposure_pct(
                sym,
                preds.get(sym, 0.0),
                diagnostics,
            )
            if rebuy_exposure_pct > float(INITIAL_POSITION_EQUITY_PCT):
                initial_exposure_pct = rebuy_exposure_pct
                confirmed_rebuy = True
        relative_candidates.append(
            (
                score,
                sym,
                reason,
                size_multiplier,
                initial_exposure_pct,
                confirmed_rebuy,
            )
        )

    if relative_candidates:
        (
            _score,
            relative_symbol,
            relative_reason,
            size_multiplier,
            initial_exposure_pct,
            confirmed_rebuy,
        ) = max(relative_candidates, key=lambda item: (
            item[1] == "NVDA",
            item[0], item[1],
        ))
        cash = candidate_cash(relative_symbol)
        price = float(prices.get(relative_symbol, 0.0) or 0.0)
        buy_qty = (
            int((cash * float(RISK_FRACTION) * size_multiplier) // price)
            if price > 0
            else 0
        )
        buy_qty = apply_position_limits(
            buy_qty,
            price,
            cash,
            relative_symbol,
            is_confirmed_rebuy=confirmed_rebuy,
            initial_exposure_pct=(
                initial_exposure_pct
                if initial_exposure_pct is not None
                else exceptional_initial_exposure_pct(
                    relative_symbol, preds.get(relative_symbol, 0.0), diagnostics
                )
            ),
        )
        if buy_qty > 0:
            # NVDA retains entry priority; otherwise prefer the strongest
            # confirmed relative-momentum candidate over model-only entries.
            for sym in core_symbols:
                existing = decisions.get(sym) or {}
                if (
                    sym != relative_symbol
                    and existing.get("action") == "buy"
                    and float(pms[sym].data.get("shares", 0.0) or 0.0) <= 0
                ):
                    decisions[sym] = make_decision(
                        "hold",
                        0,
                        f"{sym}: BUY suppressed; stronger relative momentum in "
                        f"{relative_symbol}.",
                    )
            decisions[relative_symbol] = make_decision(
                "buy",
                buy_qty,
                relative_reason,
                relative_momentum=True,
                nvda_guarded_momentum=relative_reason.startswith(
                    "[NVDA GUARDED MOMENTUM]"
                ),
                initial_exposure_pct=initial_exposure_pct,
                confirmed_rebuy=confirmed_rebuy,
                size_multiplier=size_multiplier,
                priority_rank=1,
            )
            print(f"{relative_reason} -> BUY {buy_qty} shares")

    # ============================================================
    # MOMENTUM BREAKOUT OVERRIDE (before dip-buy)
    # ============================================================
    for sym in core_symbols:
        if not is_new_entry_allowed(sym):
            continue
        existing = decisions.get(sym) or {}
        # A later override must not replace guarded sizing or its provenance.
        if existing.get("action") == "buy":
            continue
        d = _diag(sym)
        session_return = _safe_float(d.get("session_return"), None)
        if (
            d.get("movement_expected") is False
            or (session_return is not None and session_return <= float(BUY_SESSION_RETURN_FLOOR)
                and not (_momentum_is_confirmed(d)
                         and (_safe_float(d.get("intraday_mom"), None) or 0.0) > 0))
            or _block_buy_on_weak_volume(sym)
            or _block_buy_overbought(sym)
            or _momentum_entry_is_extended(d)[0]
        ):
            continue
        allowed, _reason = _rebuy_allowed(sym, preds.get(sym, 0.0), diagnostics)
        if not allowed:
            continue
        force_buy, reason = check_momentum_breakout(sym, diagnostics, preds)

        if force_buy:
            # Check if we can afford it
            pm = pms[sym]
            shares = float(pm.data.get("shares", 0.0))

            if shares > 0:
                # Already holding - keep it
                print(reason + " - > HOLDING existing position")
                continue

            # Session rebuy guard
            if sym.upper() in _session_state["buys"]:
                allowed, rb_reason = _rebuy_allowed(sym, preds.get(sym, 0.0))
                if not allowed:
                    print(
                        f"[MOMENTUM BREAKOUT] {sym} blocked by session lock: {rb_reason}"
                    )
                    continue

            cash = float(account_state.get("cash", 0.0))
            price = float(prices.get(sym, 0.0))

            if price <= 0:
                continue

            # Allocate 80% of cash for breakout (aggressive)
            buy_qty = int((cash * 0.80) // price)
            buy_qty = apply_position_limits(buy_qty, price, cash, sym)

            if buy_qty > 0:
                decisions[sym] = make_decision(
                    "buy", buy_qty, reason, momentum_override=True, priority_rank=1
                )
                print(f"âœ… {reason} - > BUY {buy_qty} shares")

    # ============================================================
    # EXTREME MOMENTUM OVERRIDE (>1.5% hourly move)
    # ============================================================
    for sym in core_symbols:
        d = diagnostics.get(sym, {})
        mom = d.get("intraday_mom")
        prob = preds.get(sym, 0.0)
        pm = pms[sym]
        shares = float(pm.data.get("shares", 0.0))

        if (
            _momentum_is_confirmed(d)
            and mom is not None
            and float(mom) > 0.015
        ):  # >1.5% confirmed momentum
            # If not holding and model is negative, override to neutral/buy
            if shares <= 0 and prob < 0.50:
                # Session rebuy guard
                if sym.upper() in _session_state["buys"]:
                    allowed, rb_reason = _rebuy_allowed(sym, preds.get(sym, 0.0))
                    if not allowed:
                        print(
                            f"[EXTREME MOMENTUM] {sym} blocked by session lock: {rb_reason}"
                        )
                        continue
                    print(
                        f"âš¡ [EXTREME MOMENTUM] {sym} mom={float(mom):.2%} overriding prob {prob:.2%} - > treating as neutral"
                    )
                # Don't force sell on extreme upward momentum
                if decisions.get(sym, {}).get("action") == "sell":
                    decisions[sym] = make_decision(
                        "hold",
                        0,
                        f"{sym}: SELL blocked by extreme upward momentum (mom={float(mom):.2%})",
                    )

    # ============================================================
    # DIP-BUY OVERRIDE
    # ============================================================
    if DIP_BUY_ENABLED:
        for sym, decision in decisions.items():
            # Dip-buy may resize an existing BUY decision. It must never run
            # rebuy checks for HOLD/SELL decisions or reuse another symbol's
            # probability from a previous loop iteration.
            if decision.get("action") != "buy":
                continue
            if not is_new_entry_allowed(sym):
                continue
            if decision.get("relative_momentum") or decision.get("nvda_guarded_momentum"):
                continue

            prob = float(preds.get(sym, 0.0) or 0.0)

            # Session rebuy guard on dip-buy override
            if sym.upper() in _session_state["buys"]:
                allowed, rb_reason = _rebuy_allowed(sym, prob, diagnostics)
                if not allowed:
                    print(f"[DIP-BUY] {sym} blocked by session lock: {rb_reason}")
                    continue

            if prob >= DIP_BUY_MIN_PROB:
                if detect_afterhours_dip(sym, threshold=DIP_BUY_THRESHOLD):

                    print(
                        f"ðŸš€ [DIP-BUY] {sym} prob={prob:.2f} + dip - > 100% capital override!"
                    )

                    try:
                        price = prices.get(sym, 0.0) or fetch_latest_price(sym) or 0.0
                        if price > 0:
                            pm = pms.get(sym)
                            if pm:
                                cash = float(pm.data.get("cash", 0.0))
                                new_qty = apply_position_limits(
                                    int(cash * 0.98 / price), price, cash, sym,
                                    current_position_value=float(pm.data.get("shares", 0.0) or 0.0) * price,
                                    is_pyramid=bool(decision.get("pyramid")),
                                    is_confirmed_rebuy=bool(decision.get("confirmed_rebuy")),
                                    initial_exposure_pct=decision.get("initial_exposure_pct"),
                                )

                                if new_qty > decision.get("qty", 0):
                                    old_qty = decision.get("qty", 0)
                                    decision["qty"] = new_qty
                                    decision["explain"] = (
                                        f"{decision.get('explain', '')} [DIP-BUY 100%]"
                                    )
                                    print(f"   - > {old_qty} - > {new_qty} shares")
                    except Exception as e:
                        print(f"[ERROR] Dip-buy: {e}")

    # Finalize eligibility and capped quantities before creating funding SELLs.
    if market_is_weak:
        decisions = _apply_weak_market_buy_filter(
            decisions, core_symbols,
            equity=_safe_float((account_state or {}).get("equity"), 0.0) or 0.0,
            prices=prices,
        )

    # Enforce the secondary-entry count after every candidate/override exists.
    new_secondaries = [sym for sym in core_symbols if sym in ("AAPL", "ABBV", "PLTR")
                       and shares_now.get(sym, 0.0) <= 0
                       and (decisions.get(sym) or {}).get("action") == "buy"]
    nvda_new_buy = ((decisions.get("NVDA") or {}).get("action") == "buy"
                    and shares_now.get("NVDA", 0.0) <= 0)
    secondary_limit = max(0, int(MAX_NEW_SECONDARY_BUYS_WITH_NVDA if nvda_new_buy
                                 else MAX_NEW_SECONDARY_BUYS_PER_CYCLE))
    new_secondaries.sort(key=lambda sym: (preds.get(sym, 0.0), sym), reverse=True)
    for sym in new_secondaries[secondary_limit:]:
        decisions[sym] = make_decision("hold", 0, f"{sym}: secondary-entry cycle limit.")

    # Reserve one shared budget, NVDA first. Only whole-share funding actually
    # needed for each capped purchase is planned; no placeholders or all-in flags.
    budget = cash_now + independent_proceeds
    targets = [sym for sym in core_symbols if (decisions.get(sym) or {}).get("action") == "buy"]
    targets.sort(key=lambda sym: (sym != "NVDA", -preds.get(sym, 0.0), sym))
    reserved_sources = set()
    for rank, sym in enumerate(targets, 1):
        decision = decisions[sym]
        price = float(prices.get(sym, 0.0) or 0.0)
        current_value = max(0.0, shares_now.get(sym, 0.0)) * price
        sources = [source for source in funding_sources(sym)
                   if source["symbol"] not in reserved_sources]
        potential_cash = budget + sum(int(source["shares"]) * float(source["price"] or 0.0)
                                      for source in sources if not source["independently_buying"])
        if current_value > 0:
            potential_cash = budget
            sources = []  # Never liquidate another position for a pyramid.
        qty = apply_position_limits(
            int(decision.get("qty", 0)), price, potential_cash, sym,
            current_position_value=current_value,
            is_pyramid=bool(decision.get("pyramid")),
            is_confirmed_rebuy=bool(decision.get("confirmed_rebuy")),
            initial_exposure_pct=decision.get("initial_exposure_pct"),
        )
        if qty <= 0 or price <= 0 or not is_new_entry_allowed(sym):
            decisions[sym] = make_decision("hold", 0, f"{sym}: final sizing or entry policy blocked BUY.")
            continue
        plan = plan_entry_funding(target=sym, target_qty=qty, target_price=price,
                                  cash=budget, sources=sources, target_validated=True,
                                  cash_fraction=float(MAX_POSITION_SIZE_PCT))
        # If full funding is unavailable, use only existing shared cash.
        if not plan["funded"]:
            qty = min(qty, int(max(0.0, budget) // price))
        if qty <= 0:
            decisions[sym] = make_decision("hold", 0, f"{sym}: insufficient funding.")
            continue
        for sale in plan["sales"]:
            source = sale["symbol"]
            reserved_sources.add(source)
            decisions[source] = make_decision(
                "sell", sale["qty"], f"{source}: Sold to fund {sym} capped BUY.",
                funding_sell=True, funding_target=sym, priority_rank=0,
            )
            budget += sale["qty"] * float(prices[source])
        decision.update(qty=qty, max_buy_qty=qty, priority_rank=rank,
                        funding_sources=[sale["symbol"] for sale in plan["sales"]])
        budget = max(0.0, budget - qty * price)

    # SPY sees the final core decisions, including weak-market rejections.
    if spy_candidate is not None and not (decisions.get(spy_sym) or {}).get("funding_sell"):
        if spy_candidate.get("action") == "sell":
            decisions[spy_sym] = spy_candidate
        elif not SPY_MUTUAL_EXCLUSIVE or not _any_stock_trade(decisions, core_symbols):
            decisions[spy_sym] = spy_candidate
        else:
            decisions[spy_sym] = make_decision("hold", 0, f"{spy_sym}: mutual-exclusive core trade.")
    if qqq_candidate is not None and not (decisions.get(qqq_sym) or {}).get("funding_sell"):
        spy_selected_buy = (decisions.get(spy_sym) or {}).get("action") == "buy"
        if not spy_selected_buy and not _any_stock_trade(decisions, core_symbols):
            decisions[qqq_sym] = qqq_candidate
        else:
            decisions[qqq_sym] = make_decision(
                "hold", 0,
                f"{qqq_sym}: lower-priority ETF blocked because SPY or a core trade has priority.",
            )
    return cancel_orphaned_funding_sells(decisions)
