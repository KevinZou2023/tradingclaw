"""Analyst tool registry for tool-grounded skills.

Tools are deterministic scalar computations over price history — no LLM, no
external API. Each skill in the library can list `tool_calls` by name; when
the skill is injected into an agent's prompt, the corresponding tool values
are looked up and rendered as verifiable facts, so the agent argues from
numbers rather than textual suggestion.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence


@dataclass
class ToolResult:
    value: float
    display: str
    detail: Optional[str] = None


ToolFn = Callable[[Sequence[Mapping[str, Any]], str], Optional[ToolResult]]


def _row_date(row: Mapping[str, Any]) -> str:
    return str(row.get("date") or row.get("Date"))


def _row_close(row: Mapping[str, Any]) -> float:
    close = row.get("close")
    if close is None:
        close = row.get("Close")
    return float(close)


def _row_field(row: Mapping[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _find_index(price_rows: Sequence[Mapping[str, Any]], trade_date: str) -> Optional[int]:
    for idx, row in enumerate(price_rows):
        if _row_date(row) == str(trade_date):
            return idx
    return None


def _window(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str, length: int
) -> Optional[List[Mapping[str, Any]]]:
    idx = _find_index(price_rows, trade_date)
    if idx is None:
        return None
    start = max(0, idx - length + 1)
    window = list(price_rows[start : idx + 1])
    if len(window) < 2:
        return None
    return window


# ---------------------------------------------------------------------- tools


def rsi_14(price_rows: Sequence[Mapping[str, Any]], trade_date: str) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 15)
    if window is None or len(window) < 15:
        return None
    closes = [_row_close(row) for row in window]
    gains: List[float] = []
    losses: List[float] = []
    for pos in range(1, len(closes)):
        diff = closes[pos] - closes[pos - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_gain = statistics.fmean(gains) if gains else 0.0
    avg_loss = statistics.fmean(losses) if losses else 0.0
    if avg_loss == 0:
        rsi = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
    zone = "oversold (<30)" if rsi < 30 else "overbought (>70)" if rsi > 70 else "neutral"
    return ToolResult(value=rsi, display=f"RSI-14 = {rsi:.1f} ({zone})")


def atr_14_pct(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 15)
    if window is None or len(window) < 15:
        return None
    true_ranges: List[float] = []
    prev_close = _row_close(window[0])
    for row in window[1:]:
        high = _row_field(row, "High", "high") or _row_close(row)
        low = _row_field(row, "Low", "low") or _row_close(row)
        close = _row_close(row)
        tr = max(
            high - low,
            abs(high - prev_close),
            abs(low - prev_close),
        )
        true_ranges.append(tr)
        prev_close = close
    atr = statistics.fmean(true_ranges) if true_ranges else 0.0
    latest_close = _row_close(window[-1])
    atr_pct = (atr / latest_close * 100.0) if latest_close else 0.0
    return ToolResult(
        value=atr_pct,
        display=f"ATR-14 = {atr_pct:.2f}% of price",
    )


def dist_from_52w_high_pct(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 252)
    if window is None:
        return None
    closes = [_row_close(row) for row in window]
    latest = closes[-1]
    high = max(closes)
    if high == 0:
        return None
    pct = (latest - high) / high * 100.0
    descriptor = "at 52w high" if pct > -1 else f"{-pct:.1f}% below 52w high"
    return ToolResult(value=pct, display=f"Dist from 52w high: {pct:+.2f}% ({descriptor})")


def dist_from_52w_low_pct(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 252)
    if window is None:
        return None
    closes = [_row_close(row) for row in window]
    latest = closes[-1]
    low = min(closes)
    if low == 0:
        return None
    pct = (latest - low) / low * 100.0
    descriptor = "near 52w low" if pct < 5 else f"{pct:.1f}% above 52w low"
    return ToolResult(value=pct, display=f"Dist from 52w low: {pct:+.2f}% ({descriptor})")


def sma_20_vs_50(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window_50 = _window(price_rows, trade_date, 50)
    if window_50 is None or len(window_50) < 50:
        return None
    closes_50 = [_row_close(row) for row in window_50]
    sma_20 = statistics.fmean(closes_50[-20:])
    sma_50 = statistics.fmean(closes_50)
    if sma_50 == 0:
        return None
    diff_pct = (sma_20 - sma_50) / sma_50 * 100.0
    stance = "bullish crossover" if diff_pct > 0 else "bearish crossover" if diff_pct < 0 else "flat"
    return ToolResult(
        value=diff_pct,
        display=f"SMA20 vs SMA50: {diff_pct:+.2f}% ({stance})",
    )


def price_zscore_20d(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 20)
    if window is None or len(window) < 5:
        return None
    closes = [_row_close(row) for row in window]
    latest = closes[-1]
    mean = statistics.fmean(closes)
    std = statistics.pstdev(closes)
    if std == 0:
        return None
    z = (latest - mean) / std
    descriptor = "stretched above 20d mean" if z > 2 else "stretched below 20d mean" if z < -2 else "near 20d mean"
    return ToolResult(value=z, display=f"Price z-score vs 20d = {z:+.2f} ({descriptor})")


def return_20d_pct(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 21)
    if window is None or len(window) < 2:
        return None
    closes = [_row_close(row) for row in window]
    first, last = closes[0], closes[-1]
    if first == 0:
        return None
    ret = (last / first - 1.0) * 100.0
    return ToolResult(value=ret, display=f"20-day return: {ret:+.2f}%")


def volume_ratio_20d(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    window = _window(price_rows, trade_date, 21)
    if window is None or len(window) < 2:
        return None
    volumes = [
        _row_field(row, "Volume", "volume")
        for row in window
    ]
    volumes = [v for v in volumes if v is not None and v > 0]
    if len(volumes) < 5:
        return None
    latest = volumes[-1]
    avg = statistics.fmean(volumes[:-1])
    if avg == 0:
        return None
    ratio = latest / avg
    descriptor = "unusual spike" if ratio > 2 else "unusually low" if ratio < 0.5 else "normal"
    return ToolResult(value=ratio, display=f"Volume vs 20d avg: {ratio:.2f}x ({descriptor})")


def volatility_zscore(
    price_rows: Sequence[Mapping[str, Any]], trade_date: str
) -> Optional[ToolResult]:
    """Current 20d realized vol vs its own 252d distribution — Minsky moment proxy."""
    window = _window(price_rows, trade_date, 252)
    if window is None or len(window) < 252:
        return None
    closes = [_row_close(row) for row in window]
    vols: List[float] = []
    for end in range(20, len(closes)):
        segment = closes[end - 20 : end + 1]
        rets = [segment[pos] / segment[pos - 1] - 1.0 for pos in range(1, len(segment)) if segment[pos - 1]]
        if rets:
            vols.append(statistics.pstdev(rets))
    if len(vols) < 30:
        return None
    latest_vol = vols[-1]
    mean_vol = statistics.fmean(vols)
    std_vol = statistics.pstdev(vols)
    if std_vol == 0:
        return None
    z = (latest_vol - mean_vol) / std_vol
    descriptor = (
        "unusually calm (Minsky risk: stability breeds fragility)"
        if z < -1.5
        else "unusually turbulent"
        if z > 1.5
        else "typical volatility regime"
    )
    return ToolResult(
        value=z,
        display=f"Realized vol z-score vs 1y = {z:+.2f} ({descriptor})",
    )


# ------------------------------------------------------------------- registry

TOOL_REGISTRY: Dict[str, ToolFn] = {
    "rsi_14": rsi_14,
    "atr_14_pct": atr_14_pct,
    "dist_from_52w_high_pct": dist_from_52w_high_pct,
    "dist_from_52w_low_pct": dist_from_52w_low_pct,
    "sma_20_vs_50": sma_20_vs_50,
    "price_zscore_20d": price_zscore_20d,
    "return_20d_pct": return_20d_pct,
    "volume_ratio_20d": volume_ratio_20d,
    "volatility_zscore": volatility_zscore,
}


def compute_tool_signals(
    price_rows: Sequence[Mapping[str, Any]],
    trade_date: str,
    tool_names: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run a subset (or all) of registered tools and return a JSON-friendly dict."""
    names = list(tool_names) if tool_names is not None else list(TOOL_REGISTRY.keys())
    out: Dict[str, Dict[str, Any]] = {}
    for name in names:
        fn = TOOL_REGISTRY.get(name)
        if fn is None:
            continue
        try:
            result = fn(price_rows, trade_date)
        except Exception:
            result = None
        if result is None:
            continue
        out[name] = {
            "value": _finite(result.value),
            "display": result.display,
            "detail": result.detail,
        }
    return out


def format_tool_snippet(
    tool_signals: Mapping[str, Mapping[str, Any]],
    tool_calls: Sequence[str],
    indent: str = "    ",
) -> str:
    """Render a compact 'Current facts:' block for skills that reference tools."""
    lines: List[str] = []
    for name in tool_calls:
        sig = tool_signals.get(name)
        if not sig:
            continue
        display = sig.get("display") or f"{name} = {sig.get('value')}"
        lines.append(f"{indent}• {display}")
    if not lines:
        return ""
    return "  Current facts:\n" + "\n".join(lines)


def _finite(value: float) -> Optional[float]:
    try:
        if not math.isfinite(float(value)):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
