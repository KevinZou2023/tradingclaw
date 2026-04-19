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


def _row_value(row: Mapping[str, Any], *keys: str, default: Optional[float] = None) -> Optional[float]:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return float(value)
    return default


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


def compute_trading_role_scores(
    strategy_return: float,
    weighted_return: float,
    final_signal: str,
    aligned_weight: float = 1.0,
    opposed_weight: float = 0.3,
    hold_weight: float = 0.5,
    hold_band: float = 0.002,
) -> Dict[str, Dict[str, float | str]]:
    """Compute attribution scores for the 5 trading-layer roles (v3).

    The trading team's reward signal is the *actual* strategy_return (signed PnL
    from the final_signal), not an abstract role-direction product. This gives
    a much cleaner gradient than the research team's attribution and is the
    core motivation for Plan C (moving evolution downstream).

    Score design per role:
      - trader / portfolio_manager: direct strategy_return (they *made* this call)
      - aggressive: rewarded when final exposure is long-biased AND market up
                    (captures upside advocacy success)
      - conservative: rewarded when final exposure is defensive AND market down
                      OR preserved capital in flat regimes
      - neutral: rewarded when realized move is moderate (low |weighted_return|
                 relative to hold_band); penalised when extreme moves catch the
                 position off-guard
    """
    signal = extract_signal(final_signal)
    final_exposure = SIGNAL_EXPOSURE[signal]
    scores: Dict[str, Dict[str, float | str]] = {}

    scores["trader"] = {
        "role": "trader",
        "direction": final_exposure,
        "adoption_weight": 1.0,
        "score": float(strategy_return),
    }
    scores["portfolio_manager"] = {
        "role": "portfolio_manager",
        "direction": final_exposure,
        "adoption_weight": 1.0,
        "score": float(strategy_return),
    }

    # Aggressive: advocates upside. Rewarded when exposure is long and market up,
    # penalised when its case was adopted but market went down.
    aggressive_weight = adoption_weight(
        final_exposure, 1.0,
        aligned_weight=aligned_weight, opposed_weight=opposed_weight, hold_weight=hold_weight,
    )
    scores["aggressive"] = {
        "role": "aggressive",
        "direction": 1.0,
        "adoption_weight": aggressive_weight,
        "score": aggressive_weight * float(weighted_return),
    }

    # Conservative: advocates defense. Rewarded when exposure is defensive and
    # market drops, or exposure is flat while market stays flat.
    conservative_weight = adoption_weight(
        final_exposure, -1.0,
        aligned_weight=aligned_weight, opposed_weight=opposed_weight, hold_weight=hold_weight,
    )
    scores["conservative"] = {
        "role": "conservative",
        "direction": -1.0,
        "adoption_weight": conservative_weight,
        "score": conservative_weight * (-float(weighted_return)),
    }

    # Neutral: advocates moderation / tail awareness. Rewarded when the
    # realized move is close to hold_band (neutral was "right to hedge");
    # penalised when a large move happened and the position did not capture it.
    realized_magnitude = abs(float(weighted_return))
    neutral_score = hold_band - realized_magnitude  # positive if move was small
    scores["neutral"] = {
        "role": "neutral",
        "direction": 0.0,
        "adoption_weight": 1.0,
        "score": float(neutral_score),
    }

    return scores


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


def summarize_return_series(
    returns: Sequence[float],
    periods_per_year: float = 252.0,
) -> Dict[str, Any]:
    """Summarize a sequence of strategy returns."""
    values = [float(value) for value in returns if value is not None]
    cumulative_return = 1.0
    equity_curve = [1.0]
    peak = 1.0
    max_drawdown = 0.0

    for value in values:
        cumulative_return *= 1.0 + value
        equity_curve.append(cumulative_return)
        peak = max(peak, cumulative_return)
        if peak > 0:
            max_drawdown = min(max_drawdown, (cumulative_return / peak) - 1.0)

    mean_return = statistics.fmean(values) if values else None
    volatility = statistics.pstdev(values) if len(values) > 1 else None
    sharpe_ratio = None
    if mean_return is not None and volatility and volatility > 0:
        sharpe_ratio = (mean_return / volatility) * (periods_per_year ** 0.5)

    annualized_return = None
    if values and cumulative_return > 0:
        annualized_return = cumulative_return ** (periods_per_year / len(values)) - 1.0

    return {
        "trade_count": len(values),
        "mean_strategy_return": mean_return,
        "cumulative_strategy_return": cumulative_return - 1.0 if values else None,
        "annualized_return": annualized_return,
        "annualized_volatility": volatility * (periods_per_year ** 0.5) if volatility is not None else None,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown if values else None,
        "max_drawdown_abs": abs(max_drawdown) if values else None,
        "positive_strategy_trades": sum(1 for value in values if value > 0),
        "periods_per_year": periods_per_year,
        "equity_final": cumulative_return if values else None,
    }


def summarize_portfolio_metrics(
    trades: Sequence[Mapping[str, Any]],
    holding_period_days: int = 1,
) -> Dict[str, Any]:
    """Produce summary metrics for the research backtest output."""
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
    periods_per_year = 252.0 / max(1, int(holding_period_days))
    metrics = summarize_return_series(strategy_returns, periods_per_year=periods_per_year)
    metrics["mean_holding_period_return"] = (
        statistics.fmean(holding_returns) if holding_returns else None
    )

    return metrics


def _sma(values: Sequence[float], idx: int, window: int) -> Optional[float]:
    if idx + 1 < window:
        return None
    return statistics.fmean(values[idx - window + 1 : idx + 1])


def _ema_series(values: Sequence[float], window: int) -> List[Optional[float]]:
    if not values:
        return []
    alpha = 2.0 / (window + 1.0)
    ema_values: List[Optional[float]] = []
    ema = float(values[0])
    for value in values:
        ema = alpha * float(value) + (1.0 - alpha) * ema
        ema_values.append(ema)
    return ema_values


def _rsi(values: Sequence[float], idx: int, period: int = 14) -> Optional[float]:
    if idx < period:
        return None
    gains = []
    losses = []
    for pos in range(idx - period + 1, idx + 1):
        change = values[pos] - values[pos - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = statistics.fmean(gains)
    avg_loss = statistics.fmean(losses)
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _kdj(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    idx: int,
    period: int = 9,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if idx + 1 < period:
        return None, None, None
    k = 50.0
    d = 50.0
    for pos in range(period - 1, idx + 1):
        high = max(highs[pos - period + 1 : pos + 1])
        low = min(lows[pos - period + 1 : pos + 1])
        rsv = 50.0 if high == low else ((closes[pos] - low) / (high - low)) * 100.0
        k = (2.0 / 3.0) * k + (1.0 / 3.0) * rsv
        d = (2.0 / 3.0) * d + (1.0 / 3.0) * k
    j = 3.0 * k - 2.0 * d
    return k, d, j


def _signal_from_exposure(exposure: float) -> str:
    if exposure >= 1.0:
        return "BUY"
    if exposure > 0:
        return "OVERWEIGHT"
    if exposure <= -1.0:
        return "SELL"
    if exposure < 0:
        return "UNDERWEIGHT"
    return "HOLD"


def technical_baseline_exposures(price_rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[float]]:
    """Generate simple technical baseline exposures from close/high/low history."""
    closes = [_row_close(row) for row in price_rows]
    highs = [
        _row_value(row, "high", "High", default=closes[idx]) or closes[idx]
        for idx, row in enumerate(price_rows)
    ]
    lows = [
        _row_value(row, "low", "Low", default=closes[idx]) or closes[idx]
        for idx, row in enumerate(price_rows)
    ]

    ema12 = _ema_series(closes, 12)
    ema26 = _ema_series(closes, 26)
    macd_line = [
        (ema12[idx] - ema26[idx]) if ema12[idx] is not None and ema26[idx] is not None else None
        for idx in range(len(closes))
    ]
    macd_values = [value if value is not None else 0.0 for value in macd_line]
    macd_signal = _ema_series(macd_values, 9)

    exposures = {
        "buy_and_hold": [],
        "macd": [],
        "kdj_rsi": [],
        "zmr": [],
        "sma": [],
    }

    for idx, close in enumerate(closes):
        exposures["buy_and_hold"].append(1.0)

        if idx >= 26 and macd_line[idx] is not None and macd_signal[idx] is not None:
            exposures["macd"].append(1.0 if macd_line[idx] > macd_signal[idx] else -1.0)
        else:
            exposures["macd"].append(0.0)

        k, d, _j = _kdj(highs, lows, closes, idx)
        rsi_value = _rsi(closes, idx)
        if k is None or d is None or rsi_value is None:
            exposures["kdj_rsi"].append(0.0)
        elif k > d and 50.0 <= rsi_value <= 75.0:
            exposures["kdj_rsi"].append(1.0)
        elif k < d and (rsi_value < 50.0 or rsi_value > 75.0):
            exposures["kdj_rsi"].append(-1.0)
        else:
            exposures["kdj_rsi"].append(0.0)

        mean20 = _sma(closes, idx, 20)
        if idx + 1 >= 20 and mean20 is not None:
            window = closes[idx - 19 : idx + 1]
            std20 = statistics.pstdev(window)
            zscore = 0.0 if std20 == 0 else (close - mean20) / std20
            if zscore <= -1.0:
                exposures["zmr"].append(1.0)
            elif zscore >= 1.0:
                exposures["zmr"].append(-1.0)
            else:
                exposures["zmr"].append(0.0)
        else:
            exposures["zmr"].append(0.0)

        sma20 = _sma(closes, idx, 20)
        sma50 = _sma(closes, idx, 50)
        if sma20 is not None and sma50 is not None:
            exposures["sma"].append(1.0 if sma20 > sma50 else -1.0)
        else:
            exposures["sma"].append(0.0)

    return exposures


def build_technical_baseline_rows(
    price_rows: Sequence[Mapping[str, Any]],
    trade_dates: Sequence[str],
    holding_period_days: int = 5,
) -> List[Dict[str, Any]]:
    """Create per-date returns for benchmark strategies under the same holding-period convention."""
    exposures_by_strategy = technical_baseline_exposures(price_rows)
    rows: List[Dict[str, Any]] = []
    for trade_date in trade_dates:
        idx = find_price_index(price_rows, trade_date)
        if idx is None:
            continue
        price_return = compute_asset_returns(
            price_rows,
            trade_date,
            horizons=(holding_period_days,),
            holding_period_days=holding_period_days,
        )
        holding_return = price_return.get("holding_period_return")
        if holding_return is None:
            continue
        for strategy, exposures in exposures_by_strategy.items():
            exposure = exposures[idx]
            rows.append(
                {
                    "strategy": strategy,
                    "analysis_date": trade_date,
                    "exit_date": price_return.get("exit_date"),
                    "exposure": exposure,
                    "signal": _signal_from_exposure(exposure),
                    "holding_period_return": holding_return,
                    "strategy_return": exposure * float(holding_return),
                }
            )
    return rows


def summarize_technical_baselines(
    baseline_rows: Sequence[Mapping[str, Any]],
    holding_period_days: int = 5,
) -> Dict[str, Any]:
    """Summarize each technical benchmark strategy."""
    periods_per_year = 252.0 / max(1, int(holding_period_days))
    grouped: Dict[str, List[float]] = {}
    for row in baseline_rows:
        grouped.setdefault(str(row["strategy"]), []).append(float(row["strategy_return"]))
    return {
        strategy: summarize_return_series(values, periods_per_year=periods_per_year)
        for strategy, values in sorted(grouped.items())
    }


def flatten_role_scores(role_scores: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Flatten role scores for CSV-friendly trade records."""
    flattened: Dict[str, Any] = {}
    for role, values in role_scores.items():
        flattened[f"{role}_score"] = values.get("score")
        flattened[f"{role}_adoption_weight"] = values.get("adoption_weight")
    return flattened
