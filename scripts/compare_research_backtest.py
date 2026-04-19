"""Compare baseline (no-evolution) vs evolution research team backtests."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


STRATEGY_LABELS = {
    "buy_and_hold": "Buy and Hold",
    "macd": "MACD",
    "kdj_rsi": "KDJ+RSI",
    "zmr": "ZMR",
    "sma": "SMA",
}

STRATEGY_ORDER = ("buy_and_hold", "macd", "kdj_rsi", "zmr", "sma")

AGENT_METRIC_KEYS = (
    "trade_count",
    "cumulative_strategy_return",
    "annualized_return",
    "sharpe_ratio",
    "max_drawdown",
    "annualized_volatility",
    "positive_strategy_trades",
    "mean_strategy_return",
    "equity_final",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a comparison report across baseline and evolution research backtests."
    )
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--evolution-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ticker", default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--holding-period-days", type=int, default=None)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_trades(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = dict(raw)
            for key in (
                "strategy_return",
                "holding_period_return",
                "weighted_asset_return",
                "asset_return_1d",
                "asset_return_5d",
                "asset_return_20d",
                "bull_score",
                "bear_score",
                "research_manager_score",
                "bull_adoption_weight",
                "bear_adoption_weight",
            ):
                value = row.get(key)
                if value in (None, ""):
                    row[key] = None
                else:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        pass
            rows.append(row)
    return rows


def agent_row(label: str, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    row = {"strategy": label, "type": "agent"}
    for key in AGENT_METRIC_KEYS:
        row[key] = metrics.get(key)
    return row


def baseline_row(label: str, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    row = {"strategy": label, "type": "baseline"}
    for key in AGENT_METRIC_KEYS:
        row[key] = metrics.get(key)
    return row


def collect_benchmark_rows(metrics: Mapping[str, Any]) -> List[Dict[str, Any]]:
    benchmarks = metrics.get("benchmark_strategies") or {}
    rows: List[Dict[str, Any]] = []
    for key in STRATEGY_ORDER:
        block = benchmarks.get(key)
        if not block:
            continue
        rows.append(baseline_row(STRATEGY_LABELS[key], block))
    return rows


def signal_counts(trades: List[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for trade in trades:
        signal = trade.get("final_signal") or "HOLD"
        counter[str(signal)] += 1
    return dict(sorted(counter.items()))


def skillbank_summary(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    data = load_json(path)
    skills = data.get("skills", [])
    by_role: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    hit_total = 0
    success_total = 0
    for skill in skills:
        by_role[str(skill.get("role", ""))] += 1
        by_kind[str(skill.get("kind", ""))] += 1
        hit_total += int(skill.get("hit_count", 0))
        success_total += int(skill.get("success_count", 0))
    success_rate = (success_total / hit_total) if hit_total > 0 else 0.0
    return {
        "skill_count": len(skills),
        "by_role": dict(sorted(by_role.items())),
        "by_kind": dict(sorted(by_kind.items())),
        "hit_count": hit_total,
        "success_count": success_total,
        "success_rate": success_rate,
    }


def compute_delta(baseline: Mapping[str, Any], evolution: Mapping[str, Any]) -> Dict[str, Any]:
    delta = {}
    for key in (
        "cumulative_strategy_return",
        "annualized_return",
        "sharpe_ratio",
        "max_drawdown",
    ):
        base = baseline.get(key)
        evo = evolution.get(key)
        delta[key] = None if base is None or evo is None else evo - base
    base_pos = baseline.get("positive_strategy_trades") or 0
    evo_pos = evolution.get("positive_strategy_trades") or 0
    delta["positive_strategy_trades"] = int(evo_pos) - int(base_pos)
    return delta


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> None:
    args = parse_args()
    baseline_dir = Path(args.baseline_dir)
    evolution_dir = Path(args.evolution_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_metrics = load_json(baseline_dir / "portfolio_metrics.json")
    evolution_metrics = load_json(evolution_dir / "portfolio_metrics.json")
    baseline_run = load_json(baseline_dir / "run_config.json")
    evolution_run = load_json(evolution_dir / "run_config.json")

    baseline_trades = load_trades(baseline_dir / "trades.csv")
    evolution_trades = load_trades(evolution_dir / "trades.csv")

    baseline_dates = {str(trade.get("analysis_date")) for trade in baseline_trades}
    evolution_dates = {str(trade.get("analysis_date")) for trade in evolution_trades}
    common_dates = sorted(baseline_dates & evolution_dates)
    baseline_missing = sorted(evolution_dates - baseline_dates)
    evolution_missing = sorted(baseline_dates - evolution_dates)

    baseline_by_date = {str(trade.get("analysis_date")): trade for trade in baseline_trades}
    evolution_by_date = {str(trade.get("analysis_date")): trade for trade in evolution_trades}

    trade_delta_rows: List[Dict[str, Any]] = []
    delta_returns: List[float] = []
    for date in common_dates:
        base_trade = baseline_by_date[date]
        evo_trade = evolution_by_date[date]
        base_ret = base_trade.get("strategy_return")
        evo_ret = evo_trade.get("strategy_return")
        diff = None
        if isinstance(base_ret, (int, float)) and isinstance(evo_ret, (int, float)):
            diff = evo_ret - base_ret
            delta_returns.append(diff)
        trade_delta_rows.append(
            {
                "analysis_date": date,
                "baseline_strategy_return": base_ret,
                "evolution_strategy_return": evo_ret,
                "delta": diff,
                "baseline_signal": base_trade.get("final_signal"),
                "evolution_signal": evo_trade.get("final_signal"),
            }
        )

    agent_delta = compute_delta(baseline_metrics, evolution_metrics)
    mean_trade_delta = (
        sum(delta_returns) / len(delta_returns) if delta_returns else None
    )
    sum_trade_delta = sum(delta_returns) if delta_returns else None
    agent_delta.update(
        {
            "mean_trade_delta_on_common_dates": mean_trade_delta,
            "sum_trade_delta_on_common_dates": sum_trade_delta,
        }
    )

    strategies: List[Dict[str, Any]] = [
        agent_row("Research Team - no evolution", baseline_metrics),
        agent_row("Research Team - evolution", evolution_metrics),
    ]
    strategies.extend(collect_benchmark_rows(evolution_metrics))

    ticker = args.ticker or evolution_run.get("ticker") or baseline_run.get("ticker")
    start_date = args.start_date or evolution_run.get("start_date") or baseline_run.get("start_date")
    end_date = args.end_date or evolution_run.get("end_date") or baseline_run.get("end_date")
    holding_period_days = (
        args.holding_period_days
        or evolution_run.get("holding_period_days")
        or baseline_run.get("holding_period_days")
    )

    skillbank_path_value = evolution_run.get("skillbank_path")
    skillbank_path = Path(skillbank_path_value) if skillbank_path_value else evolution_dir / "research_skillbank.json"
    evolution_skillbank = skillbank_summary(skillbank_path)

    summary = {
        "ticker": ticker,
        "period": {
            "start_date": start_date,
            "end_date": end_date,
            "holding_period_days": holding_period_days,
        },
        "model": {
            "provider": (evolution_run.get("llm_provider") or baseline_run.get("llm_provider")),
            "quick_model": (evolution_run.get("quick_think_llm") or baseline_run.get("quick_think_llm")),
            "deep_model": (evolution_run.get("deep_think_llm") or baseline_run.get("deep_think_llm")),
        },
        "data_source": "Yahoo Finance cache / Yahoo chart endpoint",
        "coverage": {
            "baseline_trade_count": len(baseline_trades),
            "evolution_trade_count": len(evolution_trades),
            "common_trade_count": len(common_dates),
            "baseline_missing_dates": baseline_missing,
            "evolution_missing_dates": evolution_missing,
        },
        "agent_delta_evolution_minus_baseline": agent_delta,
        "strategies": strategies,
        "signals": {
            "baseline": signal_counts(baseline_trades),
            "evolution": signal_counts(evolution_trades),
        },
        "evolution_skillbank": evolution_skillbank,
        "files": {
            "baseline_dir": str(baseline_dir),
            "evolution_dir": str(evolution_dir),
            "evolution_skillbank": str(skillbank_path) if skillbank_path.exists() else None,
            "comparison_dir": str(output_dir),
        },
    }

    with (output_dir / "comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_csv(output_dir / "strategy_comparison.csv", strategies)
    write_csv(output_dir / "trade_delta.csv", trade_delta_rows)

    print(f"Wrote comparison outputs to {output_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
