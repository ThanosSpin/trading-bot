"""Trade-cycle reconstruction and performance attribution helpers."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


ATTRIBUTION_COLUMNS = [
    "model_used",
    "regime",
    "entry_reason",
    "exit_reason",
    "decision_probability",
    "buy_threshold",
    "sell_threshold",
    "position_value_before",
]


def _text(value, default="unknown") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    value = str(value).strip()
    return value if value and value.lower() != "nan" else default


def _joined_unique(values: Iterable[object]) -> str:
    result = []
    for value in values:
        item = _text(value)
        if item != "unknown" and item not in result:
            result.append(item)
    return ", ".join(result) if result else "unknown"


def normalize_trade_log(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize old and enriched trade logs into one execution schema."""
    if frame is None or frame.empty:
        return pd.DataFrame()

    df = frame.copy()
    for column in ATTRIBUTION_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan

    df["timestamp"] = pd.to_datetime(df.get("timestamp"), utc=True, errors="coerce")
    df["action"] = df.get("action", "").astype(str).str.lower().str.strip()
    for column in ("price", "qty", "shares", "shares_before", "shares_after"):
        if column not in df.columns:
            df[column] = np.nan
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["timestamp", "price"]).sort_values("timestamp").copy()
    if df.empty:
        return df

    df["shares_after"] = df["shares_after"].fillna(df["shares"])
    inferred_before = df["shares_after"].shift(1).fillna(0.0)
    df["shares_before"] = df["shares_before"].fillna(inferred_before)

    buy_delta = (df["shares_after"] - df["shares_before"]).clip(lower=0.0)
    sell_delta = (df["shares_before"] - df["shares_after"]).clip(lower=0.0)
    logged_qty = df["qty"].fillna(0.0).clip(lower=0.0)
    df["exec_qty"] = np.where(
        df["action"].eq("buy"),
        np.where(buy_delta > 0.0, buy_delta, logged_qty),
        np.where(
            df["action"].eq("sell"),
            np.where(sell_delta > 0.0, sell_delta, logged_qty),
            0.0,
        ),
    )
    return df[df["exec_qty"] > 0.0].copy()


def build_trade_cycles(frame: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    """Return completed flat-to-flat position cycles with attribution metadata."""
    df = normalize_trade_log(frame)
    if df.empty:
        return pd.DataFrame()

    cycles = []
    rows = []
    epsilon = 1e-9

    for _, row in df.iterrows():
        before = float(row["shares_before"] or 0.0)
        after = float(row["shares_after"] or 0.0)
        was_flat = abs(before) <= epsilon
        now_flat = abs(after) <= epsilon

        if not rows and was_flat and not now_flat and row["action"] == "buy":
            rows = [row]
        elif rows:
            rows.append(row)
        else:
            # A historical log may begin in the middle of a position. Skip that
            # incomplete cycle rather than inventing its cost basis.
            continue

        if not (rows and row["action"] == "sell" and now_flat):
            continue

        cycle = pd.DataFrame(rows)
        buys = cycle[cycle["action"].eq("buy")]
        sells = cycle[cycle["action"].eq("sell")]
        invested = float((buys["exec_qty"] * buys["price"]).sum())
        proceeds = float((sells["exec_qty"] * sells["price"]).sum())
        pnl = proceeds - invested
        first = buys.iloc[0]
        last = sells.iloc[-1]

        cycles.append(
            {
                "symbol": _text(symbol or first.get("symbol"), "unknown").upper(),
                "entry_time": first["timestamp"],
                "exit_time": last["timestamp"],
                "holding_hours": (
                    last["timestamp"] - first["timestamp"]
                ).total_seconds()
                / 3600.0,
                "buy_count": int(len(buys)),
                "sell_count": int(len(sells)),
                "invested_capital": invested,
                "sale_proceeds": proceeds,
                "pnl_dollars": pnl,
                "return_pct": pnl / invested if invested > 0.0 else np.nan,
                "model_used": _text(first.get("model_used")),
                "regime": _text(first.get("regime")),
                "entry_reason": _text(first.get("entry_reason")),
                "entry_reasons": _joined_unique(buys["entry_reason"]),
                "exit_reason": _text(last.get("exit_reason")),
                "exit_reasons": _joined_unique(sells["exit_reason"]),
                "decision_probability": pd.to_numeric(
                    pd.Series([first.get("decision_probability")]), errors="coerce"
                ).iloc[0],
                "buy_threshold": pd.to_numeric(
                    pd.Series([first.get("buy_threshold")]), errors="coerce"
                ).iloc[0],
                "sell_threshold": pd.to_numeric(
                    pd.Series([first.get("sell_threshold")]), errors="coerce"
                ).iloc[0],
                "position_value_before": pd.to_numeric(
                    pd.Series([first.get("position_value_before")]), errors="coerce"
                ).iloc[0],
            }
        )
        rows = []

    return pd.DataFrame(cycles)


def attribution_summary(cycles: pd.DataFrame, group_columns=None) -> pd.DataFrame:
    """Aggregate completed cycles using both dollar and normalized returns."""
    if cycles is None or cycles.empty:
        return pd.DataFrame()
    group_columns = group_columns or [
        "symbol",
        "model_used",
        "regime",
        "entry_reason",
        "exit_reason",
    ]

    def summarize(group: pd.DataFrame) -> pd.Series:
        pnl = pd.to_numeric(group["pnl_dollars"], errors="coerce").dropna()
        returns = pd.to_numeric(group["return_pct"], errors="coerce").dropna()
        dollar_loss = float(-pnl[pnl < 0].sum())
        return_loss = float(-returns[returns < 0].sum())
        return pd.Series(
            {
                "cycles": int(len(group)),
                "win_rate_pct": float((pnl > 0).mean() * 100.0),
                "pnl_dollars": float(pnl.sum()),
                "avg_pnl_dollars": float(pnl.mean()),
                "avg_return_pct": float(returns.mean() * 100.0),
                "dollar_profit_factor": (
                    float(pnl[pnl > 0].sum()) / dollar_loss
                    if dollar_loss > 0.0
                    else np.inf
                ),
                "return_profit_factor": (
                    float(returns[returns > 0].sum()) / return_loss
                    if return_loss > 0.0
                    else np.inf
                ),
            }
        )

    rows = []
    for keys, group in cycles.groupby(group_columns, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, keys))
        row.update(summarize(group).to_dict())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["pnl_dollars", "cycles"], ascending=[False, False]
    )


def build_buy_lot_attribution(
    frame: pd.DataFrame, symbol: str | None = None
) -> pd.DataFrame:
    """Allocate realized P&L to each buy/add model using FIFO matching.

    Each returned row is a matched portion of a buy lot and a later sell fill.
    This avoids assigning a whole multi-entry position to only its first buy.
    Incomplete cycles and unmatched sell quantities are omitted.
    """
    df = normalize_trade_log(frame)
    if df.empty:
        return pd.DataFrame()

    allocations = []
    lots = []
    active_cycle = False
    epsilon = 1e-9

    for _, row in df.iterrows():
        before = float(row["shares_before"] or 0.0)
        after = float(row["shares_after"] or 0.0)
        if not active_cycle:
            if row["action"] != "buy" or abs(before) > epsilon or abs(after) <= epsilon:
                continue
            active_cycle = True

        if row["action"] == "buy":
            lots.append({"row": row, "remaining": float(row["exec_qty"])})
        elif row["action"] == "sell":
            remaining_sell = float(row["exec_qty"])
            while remaining_sell > epsilon and lots:
                lot = lots[0]
                matched = min(remaining_sell, lot["remaining"])
                buy = lot["row"]
                pnl = matched * (float(row["price"]) - float(buy["price"]))
                invested = matched * float(buy["price"])
                allocations.append(
                    {
                        "symbol": _text(symbol or buy.get("symbol"), "unknown").upper(),
                        "entry_time": buy["timestamp"],
                        "exit_time": row["timestamp"],
                        "holding_hours": (row["timestamp"] - buy["timestamp"]).total_seconds() / 3600.0,
                        "model_used": _text(buy.get("model_used")),
                        "regime": _text(buy.get("regime")),
                        "entry_reason": _text(buy.get("entry_reason")),
                        "exit_reason": _text(row.get("exit_reason")),
                        "exit_model_used": _text(row.get("model_used")),
                        "matched_shares": matched,
                        "invested_capital": invested,
                        "pnl_dollars": pnl,
                        "return_pct": pnl / invested if invested > 0 else np.nan,
                    }
                )
                remaining_sell -= matched
                lot["remaining"] -= matched
                if lot["remaining"] <= epsilon:
                    lots.pop(0)

        if row["action"] == "sell" and abs(after) <= epsilon:
            # Only keep allocations for complete flat-to-flat cycles. If the
            # trade log started mid-position, its initial cycle never begins.
            lots = []
            active_cycle = False

    return pd.DataFrame(allocations)


def buy_lot_attribution_summary(lots: pd.DataFrame) -> pd.DataFrame:
    """Summarize realized FIFO allocations by the model that opened each lot."""
    if lots is None or lots.empty:
        return pd.DataFrame()

    group_columns = ["symbol", "model_used", "regime", "entry_reason"]
    rows = []
    for keys, group in lots.groupby(group_columns, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        pnl = pd.to_numeric(group["pnl_dollars"], errors="coerce").dropna()
        returns = pd.to_numeric(group["return_pct"], errors="coerce").dropna()
        gross_loss = float(-pnl[pnl < 0].sum())
        gross_return_loss = float(-returns[returns < 0].sum())
        rows.append(
            {
                **dict(zip(group_columns, keys)),
                "matched_exits": int(len(group)),
                "matched_shares": float(group["matched_shares"].sum()),
                "pnl_dollars": float(pnl.sum()),
                "win_rate_pct": float((pnl > 0).mean() * 100.0),
                "avg_return_pct": float(returns.mean() * 100.0),
                "dollar_profit_factor": float(pnl[pnl > 0].sum()) / gross_loss if gross_loss else np.inf,
                "return_profit_factor": float(returns[returns > 0].sum()) / gross_return_loss if gross_return_loss else np.inf,
            }
        )
    return pd.DataFrame(rows).sort_values(["pnl_dollars", "matched_exits"], ascending=[False, False])
