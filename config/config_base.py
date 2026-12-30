import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


# ============================================================
# Raw Alpaca credentials
# ============================================================

# Paper account
PAPER_API_KEY = os.getenv("ALPACA_API_KEY")
PAPER_API_SECRET = os.getenv("ALPACA_SECRET_KEY")
PAPER_BASE_URL = os.getenv(
    "ALPACA_BASE_URL",
    "https://paper-api.alpaca.markets",
)

# Primary live account
LIVE_API_KEY = os.getenv("ALPACA_MARKET_API_KEY")
LIVE_API_SECRET = os.getenv("ALPACA_MARKET_SECRET_KEY")
LIVE_BASE_URL = os.getenv(
    "ALPACA_MARKET_BASE_URL",
    "https://api.alpaca.markets",
)

# Secondary live account
LIVE2_API_KEY = os.getenv("ALPACA_LIVE2_MARKET_API_KEY")
LIVE2_API_SECRET = os.getenv("ALPACA_LIVE2_MARKET_SECRET_KEY")
LIVE2_BASE_URL = os.getenv(
    "ALPACA_LIVE2_MARKET_BASE_URL",
    "https://api.alpaca.markets",
)

# Third live account. It uses the shared model directory while keeping its
# credentials and account data isolated from the other live accounts.
LIVE3_API_KEY = os.getenv("ALPACA_LIVE3_MARKET_API_KEY")
LIVE3_API_SECRET = os.getenv("ALPACA_LIVE3_MARKET_SECRET_KEY")
LIVE3_BASE_URL = os.getenv(
    "ALPACA_LIVE3_MARKET_BASE_URL",
    "https://api.alpaca.markets",
)

# ============================================================
# Email
# ============================================================

EMAIL_SENDER = os.getenv("EMAIL")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER")


# ============================================================
# Trading Strategy
# ============================================================

SYMBOL = ["NVDA", "AAPL", "ABBV", "PLTR"]
PAPER_TRADE_SYMBOLS = []
PAPER_TRADE_NOTES = {}

# Keep the complete universe monitored while limiting which symbols may open
# new positions in each environment. SELL and risk-exit eligibility is not
# controlled by these lists.
LIVE_ENTRY_SYMBOLS = ["NVDA", "AAPL", "ABBV", "PLTR", "SPY", "QQQ"]
PAPER_ENTRY_SYMBOLS = list(SYMBOL) + ["SPY", "QQQ"]

BUY_THRESHOLD = 0.55
SELL_THRESHOLD = 0.45
PYRAMID_THRESHOLD = 0.65
MAX_PYRAMID_ADDITIONS = 3
POST_STOP_REBUY_COOLDOWN_MINUTES = 120
ORDER_FILL_TIMEOUT_SECONDS = 30
EXTENDED_HOURS_TRADING_ENABLED = True
EXTENDED_HOURS_MAX_SPREAD_PCT = 0.01
EXTENDED_HOURS_MAX_QUOTE_AGE_SECONDS = 60
# Latest Yahoo 1-minute bar may provide a bounded limit-price reference when
# Alpaca has no usable extended-hours quote. The bar close remains the limit.
EXTENDED_HOURS_MAX_FALLBACK_PRICE_AGE_SECONDS = 90
EXTENDED_HOURS_MAX_INTRADAY_BAR_AGE_MINUTES = 30
EXTENDED_HOURS_MIN_MOMENTUM_BARS = 5
# Retrain intraday challengers before the active model reaches its age limit.
# Use the same artifact-age limit across regular and extended sessions. The
# separate extended-hours training/validation gate still controls eligibility.
INTRADAY_MODEL_RETRAIN_AGE_DAYS = 21
INTRADAY_MODEL_RETRAIN_RETRY_DAYS = 7
# If challenger promotion continues to fail, independently revalidate the
# frozen champion with recent post-training data before it reaches hard expiry.
INTRADAY_MODEL_REVALIDATE_AGE_DAYS = 60
INTRADAY_MODEL_REVALIDATE_RETRY_DAYS = 7
INTRADAY_MODEL_MAX_AGE_DAYS = 90
EXTENDED_HOURS_MAX_INTRADAY_MODEL_AGE_DAYS = INTRADAY_MODEL_MAX_AGE_DAYS
# The fallback uses a chronological train/calibration/test split, so its
# calibration data can predate artifact creation. Keep it fresh across the
# weekly validation refresh while retaining a bounded expiry.
INTRADAY_METRICS_FALLBACK_MAX_AGE_DAYS = 28
INTRADAY_METRICS_FALLBACK_MIN_TEST_SAMPLES = 100
INTRADAY_METRICS_FALLBACK_MIN_TEST_SESSIONS = 8
INTRADAY_METRICS_FALLBACK_MAX_BRIER = 0.27
INTRADAY_METRICS_FALLBACK_MIN_BRIER_IMPROVEMENT = 0.001
INTRADAY_METRICS_FALLBACK_MIN_ROC_AUC = 0.52
AAPL_BUY_THRESHOLD = 0.60
AAPL_SELL_THRESHOLD = 0.57
AAPL_MOMENTUM_INTRADAY_MIN_PROB = 0.58
# Whole-session performance versus SPY is informational for the guarded
# momentum path. A stock can lag SPY early and still establish a valid recent
# uptrend. Require positive recent relative strength instead of a large 0.50%
# lead over the preceding hour.
AAPL_MOMENTUM_MIN_RELATIVE_SESSION = None
AAPL_MOMENTUM_MIN_RELATIVE_60M = 0.0
AAPL_MOMENTUM_MIN_VOLUME_TIME_RATIO = 0.80
AAPL_MOMENTUM_LOW_VOLUME_SIZE_MULTIPLIER = 0.50
GUARDED_MOMENTUM_SYMBOLS = ("NVDA", "AAPL", "ABBV", "PLTR")
GUARDED_MOMENTUM_MIN_PROBABILITY_FLOOR = 0.56
GUARDED_MOMENTUM_AAPL_MIN_PROBABILITY = AAPL_MOMENTUM_INTRADAY_MIN_PROB
GUARDED_MOMENTUM_MIN_RELATIVE_SESSION = AAPL_MOMENTUM_MIN_RELATIVE_SESSION
GUARDED_MOMENTUM_MIN_RELATIVE_60M = AAPL_MOMENTUM_MIN_RELATIVE_60M
GUARDED_MOMENTUM_MIN_VOLUME_TIME_RATIO = AAPL_MOMENTUM_MIN_VOLUME_TIME_RATIO
GUARDED_MOMENTUM_LOW_VOLUME_SIZE_MULTIPLIER = (
    AAPL_MOMENTUM_LOW_VOLUME_SIZE_MULTIPLIER
)

# Daily RSI alone must not veto an otherwise confirmed trend. It becomes a
# late-entry guard only when price is also stretched intraday.
OVERBOUGHT_RSI_THRESHOLD = 70.0
OVERBOUGHT_MAX_VWAP_DISTANCE = 0.020

# Permit NVDA momentum entries from 0.53, below the ordinary 0.55 floor,
# when the remaining momentum confirmations pass.
NVDA_GUARDED_MOMENTUM_ENTRY_ENABLED = True
NVDA_MOMENTUM_FINAL_PROB_MIN = 0.53
NVDA_MOMENTUM_MIN_RELATIVE_SESSION = 0.0
NVDA_MOMENTUM_MIN_RELATIVE_60M = 0.0
NVDA_MOMENTUM_MIN_VOLUME_TIME_RATIO = 0.20
NVDA_MOMENTUM_INITIAL_POSITION_EQUITY_PCT = 0.30

USE_ARTIFACT_THRESHOLDS = True
ARTIFACT_THRESHOLD_FALLBACK = 0.55

MODEL_ENTRY_BUFFER = 0.02
MODEL_EXIT_BUFFER = 0.02
# Cost-aware thresholds may relax the legacy entry floor, but keep a wider
# neutral band to limit churn between six-minute decision cycles.
COST_AWARE_BUY_FLOOR = 0.55
COST_AWARE_SELL_CEILING = 0.52
COST_AWARE_MIN_HYSTERESIS = 0.03
# A small confidence edge permits a half-size addition; stronger confidence
# is still required for a full-size pyramid addition.
MODEL_PYRAMID_BUFFER = 0.005
MODEL_FULL_PYRAMID_BUFFER = 0.025
# Daily-only pyramids use the effective entry floor when no intraday blend is
# available. Require an independently fresh price and confirmed price momentum.
# Existing sizing tiers, cash/exposure caps and risk exits remain unchanged.
DAILY_ONLY_PYRAMID_ENABLED = True
DAILY_ONLY_PYRAMID_MAX_PRICE_AGE_SECONDS = 90
# A trained, cost-aware artifact may lower the legacy entry floor, but never
# below a neutral class boundary. AAPL retains a slightly higher safety floor.
MODEL_MIN_CLASS_BOUNDARY = 0.50
AAPL_MODEL_MIN_CLASS_BOUNDARY = 0.55
# Below this session-return level, a fresh entry needs positive intraday
# momentum or the confirmed mean-reversion reversal path.
BUY_SESSION_RETURN_FLOOR = -0.01
# Core-entry volume must be compared with the expected cumulative volume at
# the same time of day. A partial-session/full-day ratio is structurally low
# near the open and incorrectly rejects early trends.
CORE_ENTRY_MIN_VOLUME_TIME_RATIO = 0.30

# A mean-reversion entry may begin before the one-hour momentum measure crosses
# above zero, but only after shorter-horizon market evidence confirms a turn.
MR_REVERSAL_ENTRY_ENABLED = True
MR_REVERSAL_PROB_BUFFER = 0.05
MR_REVERSAL_MIN_MOMENTUM = -0.0035
MR_REVERSAL_MIN_RELATIVE_ACCEL = 0.0010
MR_REVERSAL_MIN_RELATIVE_60M = 0.0
MR_REVERSAL_MIN_VOLUME_TIME_RATIO = 0.30
MR_REVERSAL_CONFIRM_CYCLES = 2
MR_REVERSAL_INITIAL_POSITION_EQUITY_PCT = 0.15

SPY_USE_ARTIFACT_THRESHOLDS = True
SPY_MODEL_ENTRY_BUFFER = 0.03
SPY_MODEL_EXIT_BUFFER = 0.02

REBUY_COOLDOWN_MINUTES = 30
ALLOW_SAME_DAY_REBUY = True

INTRADAY_WEIGHT = 0.65
MIN_INTRADAY_BARS_FOR_FEATURES = 40
RS_MARGIN = 0.05
USE_MULTICLASS_MODELS = False
# Train a meaningful-move gate followed by conditional direction. Existing
# binary and multiclass artifacts remain loadable for champion comparison.
USE_TWO_STAGE_TARGETS = True

SPY_SYMBOL = "SPY"
QQQ_SYMBOL = "QQQ"
WEAK_MARKET_ETF_SYMBOLS = (SPY_SYMBOL, QQQ_SYMBOL)
PRICE_WEAK_THRESHOLD = -0.01 
WEAK_PROB_THRESHOLD = 0.50
# With the four-symbol core universe, three weak model probabilities meet this
# inclusive threshold and block new core entries.
WEAK_RATIO_THRESHOLD = 0.50
PRICE_WEAK_RATIO_THRESHOLD = 0.50
LAST_HOUR_BUY_BUFFER = 0.04
FINAL_15_MIN_BUY_BUFFER = 0.06
SPY_ENTRY_THRESHOLD = 0.65
SPY_EXIT_THRESHOLD = 0.55
SPY_RISK_FRACTION = 1.0
SPY_MUTUAL_EXCLUSIVE = True
QQQ_ENTRY_THRESHOLD = 0.65
QQQ_EXIT_THRESHOLD = 0.50
QQQ_RISK_FRACTION = 1.0

INTRADAY_MOM_TRIG = 0.0030
INTRADAY_VOL_TRIG = 0.0030

INTRADAY_REGIME_OVERRIDES = {
    "NVDA": {"mom_trig": 0.0035, "vol_trig": 0.0032},
    "PLTR": {},
    "SPY": {"mom_trig": 0.0030, "vol_trig": 0.0020},
}

MOM_HOLD = 0.003
VOL_HOLD = 0.0035

TRAIN_SYMBOLS = ["NVDA", "AAPL", "SPY", "QQQ", "ABBV", "PLTR"]
SHAP_TOP_N = 40

# Leakage-aware evaluation and promotion assumptions.
MODEL_EVAL_WALK_FORWARD_FOLDS = 4
MODEL_EVAL_GAP_BARS = 1
MODEL_EVAL_TRANSACTION_COST_BPS = 10.0
# Keep training responsive on the small VM. Models are trained sequentially,
# so one worker avoids CPU saturation and calibration process duplication.
MODEL_TRAIN_N_JOBS = 1

# Guarded entries remain independently confirmed and use reduced sizing when
# broad market conditions are weak. An environment may still disable the path
# explicitly for operational rollback.
RELATIVE_MOMENTUM_ENTRY_ENABLED = os.getenv(
    "RELATIVE_MOMENTUM_ENTRY_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}

# A fully confirmed guarded-momentum entry may proceed during broad market
# weakness, but at half the normal initial allocation.
WEAK_MARKET_GUARDED_ENTRY_EQUITY_PCT = 0.125

# Earnings-gap continuation path. Environment-specific configuration controls
# activation; provider dates are admitted only through the confirmed cache.
EARNINGS_OPENING_CONTINUATION_ENABLED = False
EARNINGS_OPENING_EVENT_DATES = {
    "ABBV": ["2026-10-30"],
}
EARNINGS_CALENDAR_SYMBOLS = ["AAPL", "ABBV", "PLTR"]
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
EARNINGS_CALENDAR_CACHE_FILE = (
    Path(__file__).resolve().parent.parent / "data" / "earnings_calendar.json"
)
EARNINGS_CALENDAR_MAX_AGE_HOURS = 36
EARNINGS_CALENDAR_REQUIRE_CONFIRMATION = True
EARNINGS_OPENING_WINDOW_END = "10:30"
EARNINGS_OPENING_MIN_GAP = 0.02
EARNINGS_OPENING_MIN_VOLUME_PACE = 1.50
EARNINGS_OPENING_MIN_RELATIVE_RETURN = 0.0
EARNINGS_OPENING_INITIAL_POSITION_EQUITY_PCT = 0.25

STOP_LOSS = 0.97
TAKE_PROFIT = None
TRAIL_STOP = 0.985
TRAIL_ACTIVATE = 1.02
RISK_FRACTION = 0.5
# Dynamic per-position risk cap: use the smaller of 0.5% of current account
# equity and 1.5% of the position's average-cost value.
MAX_LOSS_PER_TRADE = None
MAX_LOSS_ACCOUNT_EQUITY_PCT = 0.005
MAX_LOSS_PER_POSITION_PCT = 0.015
PROFIT_TRIGGER_PCT = 0.03  # +3% one-time intraday profit trim trigger
# Once a position reaches +1%, protect the remainder with a trailing floor.
PROFIT_FLOOR_ACTIVATE_PCT = 0.01
PROFIT_FLOOR_MIN_LOCK_PCT = 0.002
PROFIT_FLOOR_TRAIL_PCT = 0.0075

MAX_POSITION_SIZE_PCT = 0.90
# Fraction of the existing cash allowance available to the bot during a
# trading day. 0.50 permits up to 50% of the 90% allowance (45% of starting
# cash), keeping the remaining 55% available for manual use. Set to 1.0 for
# the full existing cash allowance.
CASH_CAP = 1.0
MAX_POSITION_SIZE_DOLLARS = None
# New positions start small enough to leave room for confirmation-based adds.
INITIAL_POSITION_EQUITY_PCT = 0.30
EXCEPTIONAL_INITIAL_POSITION_EQUITY_PCT = 0.30
EXCEPTIONAL_ENTRY_MIN_VOLUME_TIME_RATIO = 0.80
# Ordinary entries and re-entries start at 30%. A confirmed, non-stop same-day
# re-entry may reach 50%; pyramid position ceilings remain separate.
CONFIRMED_REBUY_POSITION_EQUITY_PCT = 0.50
CONFIRMED_REBUY_MIN_VOLUME_TIME_RATIO = 0.80
CORE_CONFIRMED_POSITION_EQUITY_PCT = 0.85
OTHER_CONFIRMED_POSITION_EQUITY_PCT = 0.75
CORE_CONFIRMED_POSITION_SYMBOLS = ["NVDA", "AAPL"]
CONFIRMED_PYRAMID_MIN_VOLUME_TIME_RATIO = 0.30

# A model-driven minimum holding period must never delay a confirmed loss exit.
# Measure the loss from the broker average entry and require deteriorating
# model or price evidence before exiting at this tighter threshold.
CONFIRMED_LOSS_EXIT_PCT = -0.005

# Exit near breakeven after persistent, multi-indicator deterioration.
EARLY_WARNING_EXIT_MIN_RETURN_PCT = -0.0025
EARLY_WARNING_EXIT_REQUIRED_SIGNALS = 2
EARLY_WARNING_EXIT_CONFIRM_CYCLES = 2

# Defer an ordinary model SELL while an already-profitable position continues
# to trend upward. Risk exits are evaluated first and always take precedence.
TREND_PROTECTED_SELL_ENABLED = True
TREND_PROTECTED_SELL_MIN_PROBABILITY = 0.50
MIN_RETURN_THRESHOLD = 0.002

DIP_BUY_ENABLED = True
DIP_BUY_MIN_PROB = 0.75
DIP_BUY_THRESHOLD = 0.015

MARGIN_TIERING_ENABLED = True
MARGIN_SAMEDAY_STOP_BLOCK = 0.020
MARGIN_EMERGENCY_STOP = None
MARGIN_EMERGENCY_MAX_PER_DAY = 1
MARGIN_EMERGENCY_PROB_THRESH = 0.40

ROTATION_MIN_EDGE = 0.03
# Allow two independently guarded, flat secondary symbols to enter in one
# cycle. Each entry remains subject to its normal per-position allocation cap.
MAX_NEW_SECONDARY_BUYS_PER_CYCLE = 2
# When NVDA opens its initial priority position, allow the strongest one of
# AAPL/ABBV/PLTR to open alongside it. This keeps total new exposure near 50%.
MAX_NEW_SECONDARY_BUYS_WITH_NVDA = 1

PRE_MARKET_ENABLED = True
PRE_MARKET_MIN_PROB = 0.55
PRE_MARKET_MAX_ALLOCATION = 1.0
PRE_MARKET_LIMIT_BUFFER = 0.002
PRE_MARKET_SYMBOLS = SYMBOL
PRE_MARKET_ALLOW_SHORT_SELLING = True
PRE_MARKET_MIN_SELL_PROB = 0.30
PRE_MARKET_SHORT_ALLOCATION = 0.10

PRE_MARKET_SCAN_HOUR = 9
LIMIT_BUFFER_PCT = 0.01

# ============================================================
# Performance Fee
# ============================================================

# Performance fee applied to profit remaining after the resource fee
# and the 5% hurdle. The hurdle does not reduce the fee rate.
RESOURCE_FEE_PCT = 2.0
HURDLE_PCT = 5.0
PERFORMANCE_FEE_PCT = 15.0

TIMEZONE = "US/Eastern"
USE_LIVE_TRADING = True

# ============================================================
# Data Directory
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
MODEL_DIR = BASE_DIR / "models"

def get_model_path(symbol):
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, f"model_{symbol}.pkl")
