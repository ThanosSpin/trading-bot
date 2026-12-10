import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import monthly_model_retrain as monthly
from prepare_intraday_research_data import validate_frame


class ResearchHistoryTests(unittest.TestCase):
    def test_long_history_requires_shadow_offline(self):
        for flags in [[], ['--shadow'], ['--offline-data-dir', '/tmp/example']]:
            with patch('sys.argv', ['monthly_model_retrain.py', '--intraday-history-days', '180', *flags]), redirect_stderr(io.StringIO()), patch.object(monthly, '_train_to_stage') as train:
                with self.assertRaises(SystemExit) as exc:
                    monthly.main()
                self.assertEqual(exc.exception.code, 2)
                train.assert_not_called()

    def test_180_day_filename_is_loaded_without_network(self):
        frame = pd.DataFrame({'Close': [100.]}, index=pd.date_range('2026-01-01', periods=1, tz='UTC'))
        with tempfile.TemporaryDirectory() as folder, patch.object(monthly, 'fetch_intraday_history') as fetch:
            frame.to_parquet(Path(folder)/'SPY_180d_15m.parquet')
            result = monthly._fetch_training_data('SPY', 'intraday', Path(folder), 180)
            self.assertEqual(len(result), 1)
            self.assertIn('180d_15m', result.attrs['training_snapshot']['path'])
            fetch.assert_not_called()

    def test_incomplete_download_cannot_be_used_for_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'manifest.json').write_text('{"status":"incomplete"}')
            child = root/'180d'
            child.mkdir()
            with self.assertRaisesRegex(ValueError, 'preparation is incomplete'):
                monthly._fetch_training_data('SPY', 'intraday', child, 180)

    def test_partial_or_regular_only_history_is_rejected(self):
        start = pd.Timestamp('2026-01-01', tz='UTC')
        end = start + pd.Timedelta(days=180)
        index = pd.date_range(start, end-pd.Timedelta(hours=1), freq='h')
        frame = pd.DataFrame({'Open': 100., 'High': 101., 'Low': 99., 'Close': 100., 'Volume': 10.}, index=index)
        valid = validate_frame(frame, start, end)
        self.assertGreater(len(valid), 1000)
        with self.assertRaisesRegex(ValueError, 'date range'):
            validate_frame(frame.iloc[-100:], start, end)
        regular = frame.loc[(frame.index.tz_convert('America/New_York').hour >= 10) & (frame.index.tz_convert('America/New_York').hour < 15)]
        with self.assertRaisesRegex(ValueError, 'premarket or after-hours'):
            validate_frame(regular, start, end)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_frame(pd.concat([frame,frame.iloc[:1]]), start, end)
