# broker.py
import os

from dotenv import load_dotenv
import alpaca_trade_api as tradeapi

load_dotenv()

# ============================================================
# PAPER ACCOUNT
# ============================================================

PAPER_API_KEY = os.getenv("ALPACA_API_KEY")
PAPER_API_SECRET = os.getenv("ALPACA_SECRET_KEY")
PAPER_BASE_URL = os.getenv("ALPACA_BASE_URL")


# ============================================================
# LIVE ACCOUNT #1
# ============================================================

LIVE_API_KEY = os.getenv("ALPACA_MARKET_API_KEY")
LIVE_API_SECRET = os.getenv("ALPACA_MARKET_SECRET_KEY")
LIVE_BASE_URL = os.getenv("ALPACA_MARKET_BASE_URL")


# ============================================================
# LIVE ACCOUNT #2
# ============================================================

LIVE2_API_KEY = os.getenv("ALPACA_LIVE2_MARKET_API_KEY")
LIVE2_API_SECRET = os.getenv("ALPACA_LIVE2_MARKET_SECRET_KEY")
LIVE2_BASE_URL = os.getenv("ALPACA_LIVE2_MARKET_BASE_URL")

# ============================================================
# LIVE ACCOUNT #3
# ============================================================

LIVE3_API_KEY = os.getenv("ALPACA_LIVE3_MARKET_API_KEY")
LIVE3_API_SECRET = os.getenv("ALPACA_LIVE3_MARKET_SECRET_KEY")
LIVE3_BASE_URL = os.getenv("ALPACA_LIVE3_MARKET_BASE_URL")

# ============================================================
# Expected Alpaca account IDs
# ============================================================

PAPER_ACCOUNT_ID = os.getenv("ALPACA_PAPER_ACCOUNT_ID")
LIVE_ACCOUNT_ID = os.getenv("ALPACA_LIVE_ACCOUNT_ID")
LIVE2_ACCOUNT_ID = os.getenv("ALPACA_LIVE2_ACCOUNT_ID")
LIVE3_ACCOUNT_ID = os.getenv("ALPACA_LIVE3_ACCOUNT_ID")

# API clients are created lazily for the selected environment. This lets a
# new account be configured independently without making existing accounts
# fail to start until that account's credentials have been added.
_API_CONFIGS = {
    "paper": (PAPER_API_KEY, PAPER_API_SECRET, PAPER_BASE_URL),
    "live": (LIVE_API_KEY, LIVE_API_SECRET, LIVE_BASE_URL),
    "live2": (LIVE2_API_KEY, LIVE2_API_SECRET, LIVE2_BASE_URL),
    "live3": (LIVE3_API_KEY, LIVE3_API_SECRET, LIVE3_BASE_URL),
}
_API_CLIENTS = {}


# ============================================================
# Active environment
# ============================================================

def get_active_env():
    """
    Returns:
        paper
        live
        live2
        live3
    """
    env = os.getenv("BOT_ENV", "live").strip().lower()

    if env not in ("paper", "live", "live2", "live3"):
        raise ValueError(
            f"Invalid BOT_ENV='{env}'. "
            "Expected: paper, live, live2, or live3."
        )

    return env


# ============================================================
# Active Alpaca API
# ============================================================

def get_trading_api():
    env = get_active_env()
    if env not in _API_CLIENTS:
        api_key, api_secret, base_url = _API_CONFIGS[env]
        if not (api_key and api_secret and base_url):
            raise RuntimeError(
                f"Missing Alpaca API key/secret/base URL for BOT_ENV={env}. "
                "Set that account's credentials in the environment/.env."
            )
        _API_CLIENTS[env] = tradeapi.REST(
            api_key,
            api_secret,
            base_url,
            api_version="v2",
        )
    return _API_CLIENTS[env]


# ============================================================
# Active account information
# ============================================================

def get_active_account():
    api = get_trading_api()
    return api.get_account()

def verify_active_account():
    """
    Verify that BOT_ENV is connected to the expected Alpaca account.

    Fails closed if the expected account ID is missing or mismatched.
    """
    env = get_active_env()
    api = get_trading_api()
    account = api.get_account()

    actual_id = str(account.id)

    expected_ids = {
        "paper": PAPER_ACCOUNT_ID,
        "live": LIVE_ACCOUNT_ID,
        "live2": LIVE2_ACCOUNT_ID,
        "live3": LIVE3_ACCOUNT_ID,
    }

    expected_id = expected_ids[env]

    if not expected_id:
        raise RuntimeError(
            f"Missing expected Alpaca account ID for BOT_ENV={env}. "
            f"Set the appropriate account ID in .env."
        )

    if actual_id != str(expected_id):
        raise RuntimeError(
            "ACCOUNT SAFETY CHECK FAILED: "
            f"BOT_ENV={env} is connected to account {actual_id}, "
            f"but expected account {expected_id}."
        )

    return account

# ============================================================
# Connection test
# ============================================================

def test_connection():
    env = get_active_env()
    api = get_trading_api()

    account = api.get_account()

    print("=" * 70)
    print(f"TRADING ENVIRONMENT : {env.upper()}")
    print(f"ALPACA ACCOUNT      : {account.id}")
    print(f"STATUS              : {account.status}")
    print(f"EQUITY              : ${float(account.equity):,.2f}")
    print(f"CASH                : ${float(account.cash):,.2f}")
    print("=" * 70)

    return account
