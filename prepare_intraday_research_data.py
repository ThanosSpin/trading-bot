#!/usr/bin/env python3
"""Prepare paired SIP history snapshots for shadow research; never place orders."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from alpaca_trade_api.rest import Sort
from predictive_model.time_features import intraday_session_types


def normalize_bars(bars, start, end):
    frame = pd.DataFrame([{'timestamp': bar.t, 'Open': bar.o, 'High': bar.h,
                           'Low': bar.l, 'Close': bar.c, 'Volume': bar.v} for bar in bars])
    if frame.empty:
        raise ValueError('No SIP bars returned; refusing a provider fallback')
    frame.index = pd.to_datetime(frame.pop('timestamp'), utc=True)
    return validate_frame(frame, start, end)


def validate_frame(frame, start, end):
    frame = frame.sort_index()
    if not frame.index.is_unique:
        raise ValueError('Duplicate bar timestamps')
    frame = frame.loc[(frame.index >= start) & (frame.index < end)]
    frame = frame.loc[intraday_session_types(frame.index).isin(['premarket', 'regular', 'after_hours']).to_numpy()]
    if frame.empty or frame.isna().any().any():
        raise ValueError('Empty or missing OHLCV history')
    if (frame[['Open', 'High', 'Low', 'Close']] <= 0).any().any() or (frame.Volume < 0).any():
        raise ValueError('Invalid OHLCV history')
    if ((frame.High < frame[['Open', 'Close', 'Low']].max(axis=1)) |
            (frame.Low > frame[['Open', 'Close', 'High']].min(axis=1))).any():
        raise ValueError('Inconsistent OHLC prices')
    if frame.index.min() > start + pd.Timedelta(days=7) or frame.index.max() < end - pd.Timedelta(days=7):
        raise ValueError('Returned history does not cover the requested date range')
    sessions = intraday_session_types(frame.index)
    if not sessions.eq('premarket').any() or not sessions.eq('after_hours').any():
        raise ValueError('Missing premarket or after-hours coverage')
    return frame


def save_snapshot(frame, path):
    frame.to_parquet(path)
    sessions = intraday_session_types(frame.index) if frame.index.tz is not None else None
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'rows': len(frame), 'first_bar': str(frame.index.min()), 'last_bar': str(frame.index.max()),
            'sessions': sessions.value_counts().to_dict() if sessions is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--history-days', type=int, default=180)
    parser.add_argument('--symbols', nargs='+', default=['NVDA', 'AAPL', 'SPY', 'ABBV', 'PLTR'])
    parser.add_argument('--daily-data-dir', type=Path, default=Path('predictive_model/data_cache'))
    parser.add_argument('--end-date', help='Exclusive New York date; default today (completed sessions only)')
    args = parser.parse_args()
    if args.history_days <= 60:
        parser.error('--history-days must exceed 60')
    end = (pd.Timestamp(args.end_date).tz_localize('America/New_York') if args.end_date
           else pd.Timestamp.now(tz='America/New_York').normalize()).tz_convert('UTC')
    if end > pd.Timestamp.now(tz='UTC'):
        parser.error('--end-date must not be in the future')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    from broker import get_trading_api
    api = get_trading_api()
    # Bound read-only requests and avoid long SDK retry waits.
    import functools
    api._session.request = functools.partial(api._session.request, timeout=30)
    manifest = {'status': 'incomplete', 'source': 'alpaca_sip', 'adjustment': 'split',
                'end_exclusive': str(end), 'history_days': args.history_days,
                'note': 'Provider changes from Yahoo. Paired SIP windows share the cutoff, but proportional holdouts differ. Compare sample feasibility; performance requires matching evaluation dates. No independent performance claim.',
                'snapshots': {}}
    manifest_path = args.output_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        for symbol in dict.fromkeys([s.upper() for s in args.symbols] + ['SPY']):
            start = end - pd.Timedelta(days=args.history_days)
            print(f'[DOWNLOAD] {symbol}: SIP {start} through {end} (exclusive)', flush=True)
            # get_bars_iter follows API page tokens with no overall result cap.
            bars = api.get_bars_iter(symbol, '15Min', start=start.isoformat(),
                                     end=(end-pd.Timedelta(nanoseconds=1)).isoformat(),
                                     adjustment='split', feed='sip', limit=None, sort=Sort.Asc)
            frame = normalize_bars(bars, start, end)
            daily_path = args.daily_data_dir / f'{symbol}_3y_1d.parquet'
            daily = pd.read_parquet(daily_path)
            daily = daily.loc[pd.to_datetime(daily.index).date < end.tz_convert('America/New_York').date()]
            if daily.empty:
                raise ValueError(f'No daily snapshot: {daily_path}')
            for days in [60, args.history_days]:
                folder = args.output_dir / f'{days}d'
                folder.mkdir(exist_ok=True)
                window = validate_frame(frame, end-pd.Timedelta(days=days), end)
                key = f'{symbol}/{days}d'
                manifest['snapshots'][key] = save_snapshot(window, folder/f'{symbol}_{days}d_15m.parquet')
                manifest['snapshots'][key]['daily'] = save_snapshot(daily, folder/f'{symbol}_3y_1d.parquet')
                print(f'[SNAPSHOT] {key}: {len(window)} bars', flush=True)
            manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        manifest['status'] = 'complete'
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'[READY] {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
