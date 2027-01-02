"""Incremental SIP raw/feature cache; immutable output snapshots for campaigns."""

import fcntl
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from predictive_model.pooled_calendar import intraday_session_types
from train_model.pooled_research_data import (
    BROAD_SYMBOLS,
    EVALUATION_SYMBOLS,
    SECTORS,
    fetch_bars,
    prepare_symbol,
    clean_daily,
)
from train_model.test_pooled_holdout import write_json, digest


def save_pickle(path, value):
    temporary = path.with_suffix(".tmp")
    joblib.dump(value, temporary)
    temporary.replace(path)


def merge_raw(old, new):
    if old is None or old.empty:
        return new.sort_index(), new.index.min() if len(new) else None
    if new.empty:
        return old, None
    overlap = old.index.intersection(new.index)
    changed = overlap[
        (old.loc[overlap].to_numpy() != new.loc[overlap].to_numpy()).any(axis=1)
    ]
    added = new.index.difference(old.index)
    dirty = changed.union(added)
    combined = pd.concat([old, new])
    combined = combined.loc[~combined.index.duplicated(keep="last")].sort_index()
    return combined, dirty.min() if len(dirty) else None


def warmup_start(frames, dirty, mode):
    """Retain all prior observations needed by finite rolling/session features."""
    if mode == "daily":
        starts = []
        for frame in frames:
            index = frame.index[frame.index < dirty]
            starts.append(
                index[max(0, len(index) - 65)] if len(index) else frame.index.min()
            )
        return min(starts) - pd.Timedelta(days=7)
    asset = frames[0]
    clock = asset.index.tz_convert("America/New_York")
    types = intraday_session_types(asset.index).to_numpy()
    slots = np.asarray(clock.hour * 60 + clock.minute)
    needed = set(zip(types[asset.index >= dirty], slots[asset.index >= dirty]))
    start = dirty - pd.Timedelta(hours=4)
    for session, slot in needed:
        prior = asset.index[
            (types == session) & (slots == slot) & (asset.index < dirty)
        ]
        # 20 observations are the complete volume baseline; use their whole
        # sessions so cumulative volume remains exactly equal to a full rebuild.
        if len(prior):
            start = min(start, prior[max(0, len(prior) - 20)])
        else:
            start = min(start, asset.index.min())
    return start.tz_convert("America/New_York").normalize().tz_convert(
        "UTC"
    ) - pd.Timedelta(days=7)


def refresh(root, end, seed_raw_dir=None, api=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp(end)
    if end.tzinfo is None:
        raise ValueError("Cache cutoff must be timezone aware")
    if api is None:
        from broker import get_trading_api

        api = get_trading_api()
    with (root / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = root / "cache.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if end < pd.Timestamp(manifest["end"]):
                raise ValueError("Cache cannot move backward in time")
        else:
            if seed_raw_dir is not None:
                request = json.loads((Path(seed_raw_dir) / "request.json").read_text())
                if (
                    request["feed"] != "sip"
                    or request["adjustment"] != "all"
                    or set(request["modes"]) != {"daily", "intraday"}
                ):
                    raise ValueError(
                        "Seed must contain daily/intraday SIP all-adjusted history"
                    )
                if pd.Timestamp(request["end"]) > end:
                    raise ValueError("Seed contains history after requested cutoff")
                start = pd.Timestamp(request["start"])
                seed_end = pd.Timestamp(request["end"])
            else:
                start = end - pd.Timedelta(days=730)
                seed_end = start
            manifest = dict(
                version=1,
                start=start.isoformat(),
                end=seed_end.isoformat(),
                feed="sip",
                adjustment="all",
            )
        previous_end = pd.Timestamp(manifest["end"])
        start = pd.Timestamp(manifest["start"])
        required = list(
            dict.fromkeys(
                (*BROAD_SYMBOLS, *(SECTORS[symbol] for symbol in BROAD_SYMBOLS))
            )
        )
        panels, schemas, coverage = {}, {}, {}
        code_root = Path(__file__).resolve().parents[1]
        feature_code = {
            name: digest(code_root / name)
            for name in (
                "train_model/pooled_research_data.py",
                "train_model/research_universe.py",
                "predictive_model/pooled_calendar.py",
            )
        }
        for mode in ("daily", "intraday"):
            histories = {}
            changes = {}
            revisions = {}
            raw_root = root / "raw" / mode
            raw_root.mkdir(parents=True, exist_ok=True)
            for symbol in required:
                path = raw_root / f"{symbol}.joblib"
                if path.exists():
                    old = joblib.load(path)
                elif (
                    seed_raw_dir is not None
                    and (Path(seed_raw_dir) / f"{symbol}_{mode}.joblib").exists()
                ):
                    old = joblib.load(Path(seed_raw_dir) / f"{symbol}_{mode}.joblib")
                else:
                    old = None
                new = old.iloc[0:0].copy() if old is not None else pd.DataFrame()
                if old is None or end > previous_end:
                    request_start = (
                        start
                        if old is None
                        else max(start, previous_end - pd.Timedelta(days=7))
                    )
                    new = fetch_bars(symbol, mode, request_start, end, "sip", api)
                    # Changed adjusted OHLCV may indicate a corporate-action
                    # revision of all history. Refetch rather than splice scales.
                    overlap = (
                        old.index.intersection(new.index) if old is not None else []
                    )
                    revised = bool(
                        len(overlap)
                        and (
                            old.loc[overlap].to_numpy() != new.loc[overlap].to_numpy()
                        ).any()
                    )
                    if old is not None:
                        old_window = old.index[
                            (old.index >= request_start) & (old.index < end)
                        ]
                        revised = revised or bool(len(old_window.difference(new.index)))
                    if revised:
                        new = fetch_bars(symbol, mode, start, end, "sip", api)
                    revisions[symbol] = revised
                combined, dirty = merge_raw(old, new)
                if revisions.get(symbol):
                    combined = new.sort_index()
                if old is None or revisions.get(symbol):
                    dirty = combined.index.min()
                histories[symbol] = combined
                changes[symbol] = dirty
                save_pickle(path, combined)
                print(
                    f"[POOLED CACHE RAW] {symbol}/{mode}: rows={len(combined)} dirty={dirty}",
                    flush=True,
                )
            feature_root = root / "features" / mode
            feature_root.mkdir(parents=True, exist_ok=True)
            frames = []
            for symbol in BROAD_SYMBOLS:
                path = feature_root / f"{symbol}.joblib"
                old = joblib.load(path) if path.exists() else None
                refs = (symbol, "SPY", SECTORS[symbol])
                dependencies = {
                    name: digest(raw_root / f"{name}.joblib") for name in set(refs)
                }
                dirty_values = [
                    changes[name] for name in refs if changes[name] is not None
                ]
                invalid = old is not None and (
                    old.get("feature_code") != feature_code
                    or (old.get("dependencies") != dependencies and not dirty_values)
                )
                if invalid:
                    old = None  # Recovery after a crash/revision cannot reuse stale features.
                if old is not None and not dirty_values:
                    panel, features = old["panel"], old["features"]
                    action = "unchanged"
                else:
                    source = [histories[name] for name in refs]
                    dirty = min(dirty_values) if dirty_values else source[0].index.min()
                    if mode == "daily":
                        # Recompute the previous SPY session's label too.
                        earlier = source[1].index[source[1].index < dirty]
                        dirty = min(dirty, earlier[-1]) if len(earlier) else dirty
                        splice = dirty.tz_convert(
                            "America/New_York"
                        ).normalize() + pd.Timedelta(hours=16)
                    else:
                        dirty -= pd.Timedelta(minutes=60)
                        splice = dirty + pd.Timedelta(minutes=15)
                    warm = (
                        source[0].index.min()
                        if old is None
                        else warmup_start(source, dirty, mode)
                    )
                    tail, features = prepare_symbol(
                        symbol,
                        mode,
                        *(frame.loc[frame.index >= warm] for frame in source),
                    )
                    if old is None:
                        panel = tail
                        action = "full"
                    else:
                        panel = pd.concat(
                            [
                                old["panel"].loc[old["panel"].timestamp < splice],
                                tail.loc[tail.timestamp >= splice],
                            ],
                            ignore_index=True,
                        )
                        action = "incremental"
                    panel = (
                        panel.loc[panel.label_end <= end]
                        .sort_values("timestamp")
                        .reset_index(drop=True)
                    )
                    save_pickle(
                        path,
                        dict(
                            panel=panel,
                            features=features,
                            dependencies=dependencies,
                            feature_code=feature_code,
                        ),
                    )
                if panel.empty:
                    raise ValueError(f"No eligible cached rows: {symbol}/{mode}")
                schemas.setdefault(mode, features)
                if schemas[mode] != features:
                    raise ValueError("Feature cache schema mismatch")
                frames.append(panel)
                print(
                    f"[POOLED CACHE FEATURES] {symbol}/{mode}: {action} rows={len(panel)}",
                    flush=True,
                )
            panels[mode] = (
                pd.concat(frames, ignore_index=True)
                .sort_values(["timestamp", "symbol"])
                .reset_index(drop=True)
            )
            coverage[mode] = panels[mode].groupby("symbol").size().to_dict()
        manifest["end"] = end.isoformat()
        write_json(manifest_path, manifest)
        return dict(
            dataset_contract_version=4,
            panels=panels,
            features=schemas,
            training_symbols=list(BROAD_SYMBOLS),
            evaluation_symbols=list(EVALUATION_SYMBOLS),
            cost_bps=10.0,
            request=dict(
                start=start.isoformat(),
                end=end.isoformat(),
                feed="sip",
                adjustment="all",
                modes=["daily", "intraday"],
            ),
            coverage=coverage,
        )
