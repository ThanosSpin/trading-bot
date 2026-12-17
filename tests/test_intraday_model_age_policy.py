import unittest

from config import (
    EXTENDED_HOURS_MAX_INTRADAY_MODEL_AGE_DAYS,
    INTRADAY_MODEL_MAX_AGE_DAYS,
)


class IntradayModelAgePolicyTests(unittest.TestCase):
    def test_extended_and_regular_model_age_limits_match(self):
        self.assertEqual(INTRADAY_MODEL_MAX_AGE_DAYS, 90)
        self.assertEqual(
            EXTENDED_HOURS_MAX_INTRADAY_MODEL_AGE_DAYS,
            INTRADAY_MODEL_MAX_AGE_DAYS,
        )


if __name__ == "__main__":
    unittest.main()
