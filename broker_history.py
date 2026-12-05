"""Read-only helpers for presenting broker-reported filled orders."""

from __future__ import annotations

import pandas as pd


def fetch_filled_order_history(api, *, page_size: int = 500, max_pages: int = 100):
    """Fetch all closed orders with at least one filled share from an API client.

    The returned rows contain broker execution summaries (one row per order),
    including manually submitted orders. This function never submits orders.
    """
    page_size = int(page_size)
    if page_size < 1 or page_size > 1000:
        raise ValueError("page_size must be between 1 and 1000")

    orders = []
    seen_ids = set()
    until = None

    for _ in range(max_pages):
        params = {
            "status": "closed",
            "limit": page_size,
            "nested": False,
            "direction": "desc",
        }
        if until:
            params["until"] = until

        page = api.list_orders(**params)
        if not page:
            break

        new_orders = []
        for order in page:
            order_id = str(getattr(order, "id", "") or "")
            if not order_id or order_id in seen_ids:
                continue
            seen_ids.add(order_id)
            new_orders.append(order)
        if not new_orders:
            break
        orders.extend(new_orders)

        if len(page) < page_size:
            break

        submitted_at = [
            pd.to_datetime(
                getattr(order, "submitted_at", None)
                or getattr(order, "created_at", None),
                utc=True,
                errors="coerce",
            )
            for order in page
        ]
        submitted_at = [value for value in submitted_at if not pd.isna(value)]
        if not submitted_at:
            break

        # Alpaca's `until` cursor filters by order submission time. Step just
        # before the oldest order on this page so same-time orders are retained.
        next_until = min(submitted_at) - pd.Timedelta(microseconds=1)
        until = next_until.isoformat().replace("+00:00", "Z")

    fills = []
    for order in orders:
        try:
            filled_qty = float(getattr(order, "filled_qty", 0) or 0)
            fill_price = float(
                getattr(order, "filled_avg_price", None)
                or getattr(order, "filled_avg", None)
                or 0
            )
        except (TypeError, ValueError):
            continue

        filled_at = pd.to_datetime(
            getattr(order, "filled_at", None), utc=True, errors="coerce"
        )
        if filled_qty <= 0 or fill_price <= 0 or pd.isna(filled_at):
            continue

        fills.append(
            {
                "order_id": str(getattr(order, "id", "")),
                "symbol": str(getattr(order, "symbol", "")).upper(),
                "side": str(getattr(order, "side", "")).lower(),
                "filled_qty": filled_qty,
                "filled_avg_price": fill_price,
                "filled_at": filled_at,
                "status": str(getattr(order, "status", "")),
                "order_type": str(
                    getattr(order, "order_type", None)
                    or getattr(order, "type", "")
                ),
            }
        )

    return sorted(fills, key=lambda fill: fill["filled_at"], reverse=True)


def summarize_filled_orders(fills):
    """Summarize account fills by symbol and calculate matched FIFO realized P&L.

    Alpaca order summaries provide average fill prices but not fees or each
    partial execution, so the resulting realized P&L is an estimate before
    fees. Sells without an earlier matched buy are reported separately.
    """
    by_symbol = {}
    for fill in fills or []:
        symbol = str(fill.get("symbol", "")).strip().upper()
        side = str(fill.get("side", "")).strip().lower()
        try:
            qty = float(fill.get("filled_qty", 0) or 0)
            price = float(fill.get("filled_avg_price", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not symbol or side not in {"buy", "sell"} or qty <= 0 or price <= 0:
            continue
        row = by_symbol.setdefault(
            symbol,
            {
                "symbol": symbol,
                "buy_qty": 0.0,
                "buy_notional": 0.0,
                "sell_qty": 0.0,
                "sell_notional": 0.0,
                "realized_pnl": 0.0,
                "matched_sell_qty": 0.0,
                "unmatched_sell_qty": 0.0,
                "open_qty": 0.0,
                "open_cost_basis": 0.0,
                "_fills": [],
            },
        )
        row["_fills"].append((fill.get("filled_at"), side, qty, price))

    for row in by_symbol.values():
        lots = []
        for _, side, qty, price in sorted(
            row.pop("_fills"), key=lambda item: pd.to_datetime(item[0], utc=True)
        ):
            if side == "buy":
                row["buy_qty"] += qty
                row["buy_notional"] += qty * price
                lots.append([qty, price])
                continue

            row["sell_qty"] += qty
            row["sell_notional"] += qty * price
            remaining = qty
            while remaining > 1e-9 and lots:
                lot_qty, lot_price = lots[0]
                matched = min(remaining, lot_qty)
                row["realized_pnl"] += matched * (price - lot_price)
                row["matched_sell_qty"] += matched
                remaining -= matched
                lot_qty -= matched
                if lot_qty <= 1e-9:
                    lots.pop(0)
                else:
                    lots[0][0] = lot_qty
            row["unmatched_sell_qty"] += remaining

        row["open_qty"] = sum(lot[0] for lot in lots)
        row["open_cost_basis"] = sum(lot[0] * lot[1] for lot in lots)

    return sorted(by_symbol.values(), key=lambda row: row["symbol"])
