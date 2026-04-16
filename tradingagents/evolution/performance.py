"""Performance attribution for research team evolution."""

from __future__ import annotations

import re
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SIGNAL_EXPOSURE = {
    "BUY": 1.0,
    "OVERWEIGHT": 0.5,
    "HOLD": 0.0,
    "UNDERWEIGHT": -0.5,
    "SELL": -1.0,
}

DEFAULT_HORIZON_WEIGHTS = {"1d": 0.1, "5d": 0.4, "20d": 0.5}
DEFAULT_HORIZONS = (1, 5, 20)


def extract_signal(text: Any, default: str = "HOLD") -> str:
    """Extract a TradingAgents rating from free-form text."""
    if text is None:
        return default

    value = str(text).strip().upper()
    if value in SIGNAL_EXPOSURE:
        return value

    # Prefer explicit recommendation-style lines when present.
    line_patterns = (
        r"(?:RECOMMENDATION|RATING|DECISION|SIGNAL)\s*[:\-]\s*(BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL)\b",
        r"\b(BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL)\b\s+(?:RECOMMENDATION|RATING|DECISION|SIGNAL)\b",
    )
    for pattern in line_patterns:
        match = re.search(pattern, value)
        if match:
            return match.group(1)

    # Match longer terms before their shorter neighbors.
    for signal in ("UNDERWEIGHT", "OVERWEIGHT", "SELL", "BUY", "HOLD"):
        if re.search(rf"\b{signal}\b", value):
            return signal

    return default


def exposure_for_signal(signal: Any) -> float:
    """Return numeric exposure for a signal or signal-like text."""
    return SIGNAL_EXPOSURE[extract_signal(signal)]


def normalize_horizon_weights(
    returns: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
) -> Dict[str, float]:
    """Drop unavailable horizons and normalize remaining weights."""
    available = {
        horizon: float(weight)
        for horizon, weight in weights.items()
        if returns.get(horizon) is not None and float(weight) > 0
    }
    total = sum(available.values())
    if total <= 0:
        return {}
    return {horizon: weight / total for horizon, weight in available.items()}


def weighted_asset_return(
    returns: Mapping[str, Optional[float]],
    weights: Mapping[str, float] | None = None,
) -> Optional[float]:
    """Compute weighted return across available horizons."""
    weights = weights or DEFAULT_HORIZON_WEIGHTS
    normalized = normalize_horizon_weights(returns, weights)
    if not normalized:
        return None
    return sum(float(returns[horizon]) * weight for horizon, weight in normalized.items())


def _row_date(row: Mapping[str, Any]) -> str:
    return str(row.get("date") or row.get("Date"))


def _row_close(row: Mapping[str, Any]) -> float:
    close = row.get("close")
    if close is None:
        close = row.get("Close")
    return float(close)


def find_price_index(price_rows: Sequence[Mapping[str, Any]], trade_date: str) -> Optional[int]:
    """Find the price row index for an exact trading date."""
    target = str(trade_date)
    for idx, row in enumerate(price_rows):
        if _row_date(row) == target:
            return idx
    return None


def compute_asset_returns(
    price_rows: Sequence[Mapping[str, Any]],
    trade_date: str,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    holding_period_days: int = 5,
) -> Dict[str, Any]:
    """Compute close-to-close asset returns from T to T+N trading days."""
    idx = find_price_index(price_rows, trade_date)
    if idx is None:
        raise ValueError(f"No price row found for trade date {trade_date}")

    entry_close = _row_close(price_rows[idx])
    returns: Dict[str, Optional[float]] = {}
    exit_dates: Dict[str, Optional[str]] = {}

    for horizon in horizons:
        key = f"{int(horizon)}d"
        exit_idx = idx + int(horizon)
        if exit_idx < len(price_rows):
            exit_close = _row_close(price_rows[exit_idx])
            returns[key] = (exit_close / entry_close) - 1.0
            exit_dates[key] = _row_date(price_rows[exit_idx])
        else:
            returns[key] = None
            exit_dates[key] = None

    holding_idx = idx + int(holding_period_days)
    holding_period_return = None
    holding_exit_date = None
    holding_exit_close = None
    if holding_idx < len(price_rows):
        holding_exit_close = _row_close(price_rows[holding_idx])
        holding_period_return = (holding_exit_close / entry_close) - 1.0
        holding_exit_date = _row_date(price_rows[holding_idx])

    return {
        "entry_date": _row_date(price_rows[idx]),
        "entry_close": entry_close,
        "exit_date": holding_exit_date,
        "exit_close": holding_exit_close,
        "asset_returns": returns,
        "asset_return_1d": returns.get("1d"),
        "asset_return_5d": returns.get("5d"),
        "asset_return_20d": returns.get("20d"),
        "horizon_exit_dates": exit_dates,
        "holding_period_return": holding_period_return,
    }


def adoption_weight(
    manager_exposure: float,
    role_direction: float,
    aligned_weight: float = 1.0,
    opposed_weight: float = 0.3,
    hold_weight: float = 0.5,
) -> float:
    """Weight a debater's contribution by whether the manager adopted it."""
    if manager_exposure == 0:
        return hold_weight
    if manager_exposure * role_direction > 0:
        return aligned_weight
    return opposed_weight


def score_manager(
    manager_exposure: float,
    asset_return: float,
    hold_band: float = 0.002,
) -> float:
    """Score the research manager's investment plan."""
    if manager_exposure == 0:
        return hold_band - abs(asset_return)
    return manager_exposure * asset_return


def compute_research_role_scores(
    weighted_return: float,
    manager_signal: str,
    aligned_weight: float = 1.0,
    opposed_weight: float = 0.3,
    hold_weight: float = 0.5,
    hold_band: float = 0.002,
) -> Dict[str, Dict[str, float | str]]:
    """Compute Bull, Bear, and Research Manager attribution scores."""
    manager_signal = extract_signal(manager_signal)
    manager_exposure = SIGNAL_EXPOSURE[manager_signal]

    bull_weight = adoption_weight(
        manager_exposure,
        1.0,
        aligned_weight=aligned_weight,
        opposed_weight=opposed_weight,
        hold_weight=hold_weight,
    )
    bear_weight = adoption_weight(
        manager_exposure,
        -1.0,
        aligned_weight=aligned_weight,
        opposed_weight=opposed_weight,
        hold_weight=hold_weight,
    )

    return {
        "bull": {
            "role": "bull",
            "direction": 1.0,
            "adoption_weight": bull_weight,
            "score": bull_weight * weighted_return,
        },
        "bear": {
            "role": "bear",
            "direction": -1.0,
            "adoption_weight": bear_weight,
            "score": bear_weight * -weighted_return,
        },
        "research_manager": {
            "role": "research_manager",
            "direction": manager_exposure,
            "adoption_weight": 1.0,
            "score": score_manager(manager_exposure, weighted_return, hold_band=hold_band),
        },
    }


def classify_role_performance(
    scores: Sequence[float],
    high_threshold: float = 0.002,
    low_threshold: float = -0.002,
    volatility_threshold: float = 0.01,
) -> Optional[str]:
    """Classify a rolling role score series into a skill type."""
    if not scores:
        return None

    values = [float(score) for score in scores]
    if len(values) >= 3 and statistics.pstdev(values) > volatility_threshold:
        return "conditional"

    mean_score = statistics.fmean(values)
    if mean_score > high_threshold:
        return "positive"
    if mean_score < low_threshold:
        return "reflection"
    return None


def summarize_portfolio_metrics(trades: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Produce simple summary metrics for the research backtest output."""
    strategy_returns = [
        float(trade["strategy_return"])
        for trade in trades
        if trade.get("strategy_return") is not None
    ]
    holding_returns = [
        float(trade["holding_period_return"])
        for trade in trades
        if trade.get("holding_period_return") is not None
    ]

    cumulative_strategy_return = 1.0
    for value in strategy_returns:
        cumulative_strategy_return *= 1.0 + value

    return {
        "trade_count": len(trades),
        "mean_strategy_return": statistics.fmean(strategy_returns) if strategy_returns else None,
        "mean_holding_period_return": statistics.fmean(holding_returns) if holding_returns else None,
        "cumulative_strategy_return": cumulative_strategy_return - 1.0
        if strategy_returns
        else None,
        "positive_strategy_trades": sum(1 for value in strategy_returns if value > 0),
    }


def flatten_role_scores(role_scores: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Flatten role scores for CSV-friendly trade records."""
    flattened: Dict[str, Any] = {}
    for role, values in role_scores.items():
        flattened[f"{role}_score"] = values.get("score")
        flattened[f"{role}_adoption_weight"] = values.get("adoption_weight")
    return flattened
