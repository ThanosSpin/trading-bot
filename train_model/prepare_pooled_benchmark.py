"""Build a frozen five-versus-forty panel from cached or explicitly downloaded bars."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from train_model.pooled_research_data import (
    BROAD_SYMBOLS,
    EVALUATION_SYMBOLS,
    SECTORS,
    fetch_bars,
    prepare_symbol,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", required=True, help="Timezone-aware UTC start")
    parser.add_argument(
        "--end", required=True, help="Timezone-aware UTC end; use a completed session"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["daily", "intraday"],
        default=["daily", "intraday"],
    )
    parser.add_argument("--feed", choices=["sip", "iex"], default="sip")
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing files from Alpaca"
    )
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("Start and end must be ordered timezone-aware timestamps")
    if args.output.exists():
        raise ValueError("Output already exists; choose a fresh panel path")
    request = dict(
        start=start.isoformat(),
        end=end.isoformat(),
        feed=args.feed,
        symbols=list(BROAD_SYMBOLS),
        modes=sorted(set(args.modes)),
        adjustment="all",
    )
    manifest = args.raw_dir / "request.json"
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if json.loads(manifest.read_text()) != request:
            raise ValueError(
                "Cached history request differs; use a fresh raw directory"
            )
    elif any(args.raw_dir.iterdir()):
        raise ValueError("Raw cache has no request manifest; use a fresh directory")
    else:
        manifest.write_text(json.dumps(request, indent=2) + "\n")
    api = None
    if args.download:
        from broker import get_trading_api

        api = get_trading_api()
    panels, schemas, coverage = {}, {}, {}
    required = list(dict.fromkeys((*BROAD_SYMBOLS, *SECTORS.values())))
    for mode in request["modes"]:
        cache = {}
        for symbol in required:
            path = args.raw_dir / f"{symbol}_{mode}.joblib"
            if path.exists():
                cache[symbol] = joblib.load(path)
            elif args.download:
                cache[symbol] = fetch_bars(symbol, mode, start, end, args.feed, api)
                joblib.dump(cache[symbol], path)
            else:
                raise ValueError(
                    f"Missing cached bars: {path}; --download enables fetching"
                )
            print(
                f"[POOLED RAW] {symbol}/{mode}: rows={len(cache[symbol])}", flush=True
            )
        frames = []
        for symbol in BROAD_SYMBOLS:
            panel, features = prepare_symbol(
                symbol, mode, cache[symbol], cache["SPY"], cache[SECTORS[symbol]]
            )
            panel = panel.loc[panel.timestamp.ge(start) & panel.label_end.le(end)]
            if panel.empty:
                raise ValueError(f"No eligible {mode} rows for {symbol}")
            schemas.setdefault(mode, features)
            if schemas[mode] != features:
                raise ValueError("Feature schemas do not match")
            frames.append(panel)
            print(f"[POOLED ROWS] {symbol}/{mode}: eligible={len(panel)}", flush=True)
        panels[mode] = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["timestamp", "symbol"])
            .reset_index(drop=True)
        )
        coverage[mode] = panels[mode].groupby("symbol").size().to_dict()
        del cache
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            dataset_contract_version=4,
            panels=panels,
            features=schemas,
            training_symbols=list(BROAD_SYMBOLS),
            evaluation_symbols=list(EVALUATION_SYMBOLS),
            cost_bps=10.0,
            request=request,
            coverage=coverage,
        ),
        args.output,
    )
    print(f"[POOLED PANEL] {args.output.resolve()}")


if __name__ == "__main__":
    main()
