"""Market regime tags for research skill retrieval."""

from __future__ import annotations

import statistics
from typing import Any, Dict, Mapping, Optional, Sequence


def _row_date(row: Mapping[str, Any]) -> str:
    return str(row.get("date") or row.get("Date"))


def _row_close(row: Mapping[str, Any]) -> float:
    close = row.get("close")
    if close is None:
        close = row.get("Close")
    return float(close)


def _find_index(price_rows: Sequence[Mapping[str, Any]], trade_date: str) -> Optional[int]:
    for idx, row in enumerate(price_rows):
        if _row_date(row) == str(trade_date):
            return idx
    return None


def compute_market_snapshot(
    ticker: str,
    price_rows: Sequence[Mapping[str, Any]],
    trade_date: str,
    lookback_days: int = 20,
) -> Dict[str, Any]:
    """Compute lightweight regime tags using closes up to and including T."""
    idx = _find_index(price_rows, trade_date)
    if idx is None:
        raise ValueError(f"No price row found for trade date {trade_date}")

    start = max(0, idx - int(lookback_days) + 1)
    window = price_rows[start : idx + 1]
    closes = [_row_close(row) for row in window]
    daily_returns = [
        (closes[pos] / closes[pos - 1]) - 1.0
        for pos in range(1, len(closes))
        if closes[pos - 1] != 0
    ]

    volatility_20d = statistics.pstdev(daily_returns) if daily_returns else 0.0
    mean_return_20d = statistics.fmean(daily_returns) if daily_returns else 0.0
    trend_20d = (closes[-1] / closes[0]) - 1.0 if len(closes) >= 2 and closes[0] else 0.0

    if volatility_20d < 0.015:
        volatility_tag = "low_vol"
    elif volatility_20d > 0.03:
        volatility_tag = "high_vol"
    else:
        volatility_tag = "mid_vol"

    if mean_return_20d > 0.0015:
        trend_tag = "uptrend"
    elif mean_return_20d < -0.0015:
        trend_tag = "downtrend"
    else:
        trend_tag = "sideways"

    return {
        "ticker": ticker,
        "trade_date": str(trade_date),
        "lookback_days": lookback_days,
        "volatility_20d": volatility_20d,
        "mean_return_20d": mean_return_20d,
        "trend_20d": trend_20d,
        "market_tags": [volatility_tag, trend_tag],
    }
