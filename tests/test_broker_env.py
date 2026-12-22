import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import broker


class BrokerEnvironmentTests(unittest.TestCase):
    def tearDown(self):
        broker._API_CLIENTS.pop("live3", None)

    @patch.dict(os.environ, {"BOT_ENV": "live3"})
    def test_live3_uses_its_own_client_credentials(self):
        with patch.dict(
            broker._API_CONFIGS,
            {"live3": ("key-3", "secret-3", "https://api.example")},
        ):
            broker._API_CLIENTS.pop("live3", None)
            with patch.object(broker.tradeapi, "REST") as rest:
                client = broker.get_trading_api()

        rest.assert_called_once_with(
            "key-3", "secret-3", "https://api.example", api_version="v2"
        )
        self.assertIs(client, rest.return_value)

    @patch.dict(
        os.environ,
        {"BOT_ENV": "live3", "ALPACA_LIVE3_ACCOUNT_ID": "expected-live3"},
    )
    def test_live3_account_identity_is_checked(self):
        client = SimpleNamespace(
            get_account=lambda: SimpleNamespace(id="expected-live3")
        )
        with patch.dict(broker._API_CLIENTS, {"live3": client}):
            with patch.object(broker, "LIVE3_ACCOUNT_ID", "expected-live3"):
                account = broker.verify_active_account()

        self.assertEqual(account.id, "expected-live3")

    @patch.dict(os.environ, {"BOT_ENV": "live3"})
    def test_live3_missing_credentials_fail_closed(self):
        with patch.dict(broker._API_CONFIGS, {"live3": (None, None, None)}):
            broker._API_CLIENTS.pop("live3", None)
            with self.assertRaisesRegex(RuntimeError, "BOT_ENV=live3"):
                broker.get_trading_api()


if __name__ == "__main__":
    unittest.main()
