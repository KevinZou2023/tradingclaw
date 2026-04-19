"""Backtest Research Team performance attribution and skill evolution."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.evolution import (
    DEFAULT_HORIZON_WEIGHTS,
    ResearchSkillBank,
    ResearchTeamEvolution,
    build_technical_baseline_rows,
    compute_asset_returns,
    compute_market_snapshot,
    compute_research_role_scores,
    compute_trading_role_scores,
    extract_signal,
    summarize_portfolio_metrics,
    summarize_technical_baselines,
    weighted_asset_return,
)
from tradingagents.evolution.distillation import (
    BatchSkillDistiller,
    SkillDistiller,
    create_distillation_llms,
)
from tradingagents.evolution.skillbank import DEFAULT_GENERAL_SKILLS_PATH
from tradingagents.evolution.analyst_tools import compute_tool_signals
from tradingagents.evolution.analyst_cache import (
    AnalystCache,
    build_state_overrides,
    extract_reports_for_cache,
)


ANALYST_ORDER = ["market", "social", "news", "fundamentals"]


def parse_horizon_weights(raw: str | None) -> Dict[str, float]:
    if not raw:
        return dict(DEFAULT_HORIZON_WEIGHTS)
    raw = raw.strip()
    if raw.startswith("{"):
        return {str(k): float(v) for k, v in json.loads(raw).items()}
    weights = {}
    for item in raw.split(","):
        key, value = item.split("=", 1)
        weights[key.strip()] = float(value)
    return weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Research Team performance attribution and skill evolution."
    )
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--holding-period-days", type=int, default=5)
    parser.add_argument("--horizon-weights", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replay-log-dir", default=None)
    parser.add_argument("--llm-provider", default=None)
    parser.add_argument("--quick-model", default=None)
    parser.add_argument("--deep-model", default=None)
    parser.add_argument("--backend-url", default=None)
    parser.add_argument("--llm-timeout", type=float, default=None)
    parser.add_argument("--llm-max-retries", type=int, default=None)
    parser.add_argument("--max-debate-rounds", type=int, default=None)
    parser.add_argument("--skill-retrieval-k", type=int, default=None)
    parser.add_argument("--skill-probation-min-hits", type=int, default=None)
    parser.add_argument("--skill-min-success-rate", type=float, default=None)
    parser.add_argument("--skill-regime-decay-factor", type=float, default=None)
    parser.add_argument("--general-skills-path", default=None, help="Override path to general_skills.json; empty string disables the general layer.")
    parser.add_argument("--no-general-skills", action="store_true", help="Disable the frozen general-skills layer.")
    parser.add_argument("--batch-flush-every", type=int, default=None, help="Distill every N trades (0 = only at end).")
    parser.add_argument("--batch-min-samples", type=int, default=None, help="Minimum trades per (role, regime) to trigger distillation.")
    parser.add_argument("--batch-exemplar-count", type=int, default=None, help="Exemplars sampled per distillation call.")
    parser.add_argument("--analyst-cache-dir", default=None, help="Override path to analyst-output cache directory.")
    parser.add_argument("--no-analyst-cache", action="store_true", help="Disable analyst-output cache (force fresh LLM calls for all 4 analysts).")
    parser.add_argument("--research-team-skills", choices=["enabled", "disabled"], default=None, help="Whether Bull/Bear/Research-Manager read the skillbank (v3 default: disabled).")
    parser.add_argument("--trading-team-skills", choices=["enabled", "disabled"], default=None, help="Whether Trader/Risk/Portfolio-Manager read the skillbank (v3 default: enabled).")
    parser.add_argument("--evolving-roles", default=None, help="Comma-separated subset of roles to distill (default: all 8). e.g. 'trader,aggressive,neutral,conservative,portfolio_manager'.")
    parser.add_argument(
        "--selected-analysts",
        default="market,social,news,fundamentals",
        help="Comma-separated analyst keys.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace, output_dir: Path, weights: Mapping[str, float]) -> Dict[str, Any]:
    config = deepcopy(DEFAULT_CONFIG)
    config["results_dir"] = str(output_dir / "agent_logs")
    config["research_skillbank_path"] = str(output_dir / "research_skillbank.json")
    config["research_horizon_weights"] = dict(weights)
    config["research_evolution_enabled"] = not args.dry_run

    if args.llm_provider:
        config["llm_provider"] = args.llm_provider
    if args.quick_model:
        config["quick_think_llm"] = args.quick_model
    if args.deep_model:
        config["deep_think_llm"] = args.deep_model
    if args.backend_url:
        config["backend_url"] = args.backend_url
    if args.llm_timeout is not None:
        config["llm_timeout"] = args.llm_timeout
    if args.llm_max_retries is not None:
        config["llm_max_retries"] = args.llm_max_retries
    if args.max_debate_rounds is not None:
        config["max_debate_rounds"] = args.max_debate_rounds
    if args.skill_retrieval_k is not None:
        config["research_skill_retrieval_k"] = args.skill_retrieval_k
    if args.skill_probation_min_hits is not None:
        config["research_skill_probation_min_hits"] = args.skill_probation_min_hits
    if args.skill_min_success_rate is not None:
        config["research_skill_min_success_rate"] = args.skill_min_success_rate
    if args.skill_regime_decay_factor is not None:
        config["research_skill_regime_decay_factor"] = args.skill_regime_decay_factor
    if args.no_general_skills:
        config["research_general_skills_enabled"] = False
    if args.general_skills_path is not None:
        config["research_general_skills_path"] = args.general_skills_path or None
    if args.batch_flush_every is not None:
        config["research_batch_flush_every"] = args.batch_flush_every
    if args.batch_min_samples is not None:
        config["research_batch_min_samples"] = args.batch_min_samples
    if args.batch_exemplar_count is not None:
        config["research_batch_exemplar_count"] = args.batch_exemplar_count
    if args.no_analyst_cache:
        config["analyst_cache_enabled"] = False
    if args.analyst_cache_dir is not None:
        config["analyst_cache_dir"] = args.analyst_cache_dir
    if args.research_team_skills is not None:
        config["research_team_skills_enabled"] = (args.research_team_skills == "enabled")
    if args.trading_team_skills is not None:
        config["trading_team_skills_enabled"] = (args.trading_team_skills == "enabled")
    if args.evolving_roles is not None:
        config["evolving_roles"] = tuple(r.strip() for r in args.evolving_roles.split(",") if r.strip())

    return config


def _price_window(start_date: str, end_date: str, max_forward_days: int) -> tuple[datetime, datetime]:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=80)
    end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=max_forward_days * 3 + 20)
    return start_dt, end_dt


def _load_cached_price_rows(
    ticker: str,
    start_date: str,
    end_date: str,
    max_forward_days: int,
) -> Optional[List[Dict[str, Any]]]:
    cache_dir = Path(DEFAULT_CONFIG.get("data_cache_dir", Path.home() / ".tradingagents" / "cache"))
    if not cache_dir.exists():
        return None

    start_dt, end_dt = _price_window(start_date, end_date, max_forward_days)
    start_key = start_dt.strftime("%Y-%m-%d")
    end_key = end_dt.strftime("%Y-%m-%d")
    candidates = sorted(cache_dir.glob(f"{ticker.upper()}-YFin-data-*.csv"))

    for path in candidates:
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                date_value = raw.get("Date") or raw.get("date")
                close_value = raw.get("Close") or raw.get("close")
                if not date_value or close_value in (None, ""):
                    continue
                try:
                    row = {"date": str(date_value)[:10], "close": float(close_value)}
                    for source, target_key in (
                        ("Open", "open"),
                        ("High", "high"),
                        ("Low", "low"),
                        ("Volume", "volume"),
                    ):
                        value = raw.get(source) or raw.get(target_key)
                        if value not in (None, ""):
                            row[target_key] = float(value)
                    rows.append(row)
                except ValueError:
                    continue

        if not rows:
            continue

        dates = [row["date"] for row in rows]
        if min(dates) <= start_key and max(dates) >= end_key:
            return [row for row in rows if start_key <= row["date"] <= end_key]

    return None


def fetch_price_rows(
    ticker: str,
    start_date: str,
    end_date: str,
    max_forward_days: int,
) -> List[Dict[str, Any]]:
    cached_rows = _load_cached_price_rows(ticker, start_date, end_date, max_forward_days)
    if cached_rows:
        return cached_rows

    import yfinance as yf

    start_dt, end_dt = _price_window(start_date, end_date, max_forward_days)
    data = yf.download(
        ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    if data.empty:
        raise RuntimeError(f"No price data returned for {ticker}")

    data = data.reset_index()
    rows = []
    for _, row in data.iterrows():
        rows.append(
            {
                "date": row["Date"].strftime("%Y-%m-%d"),
                "close": float(row["Close"]),
                "open": float(row["Open"]) if "Open" in row and row["Open"] == row["Open"] else None,
                "high": float(row["High"]) if "High" in row and row["High"] == row["High"] else None,
                "low": float(row["Low"]) if "Low" in row and row["Low"] == row["Low"] else None,
                "volume": float(row["Volume"]) if "Volume" in row and row["Volume"] == row["Volume"] else None,
            }
        )
    return rows


def selected_trade_dates(price_rows: Iterable[Mapping[str, Any]], start_date: str, end_date: str) -> List[str]:
    return [
        str(row["date"])
        for row in price_rows
        if start_date <= str(row["date"]) <= end_date
    ]


def load_replay_state(replay_log_dir: str | Path, trade_date: str) -> Optional[Dict[str, Any]]:
    path = Path(replay_log_dir) / f"full_states_log_{trade_date}.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        state = json.load(f)
    state.setdefault("investment_debate_state", {})
    state.setdefault("risk_debate_state", {})
    state.setdefault("research_skill_ids", {})
    state.setdefault("trading_skill_ids", {})
    state.setdefault("market_snapshot", {})
    return state


def normalize_replay_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Map logged state keys back to graph final-state names."""
    normalized = dict(state)
    if "trader_investment_decision" in normalized and "trader_investment_plan" not in normalized:
        normalized["trader_investment_plan"] = normalized["trader_investment_decision"]
    return normalized


def sanitize_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def build_trade_record(
    ticker: str,
    trade_date: str,
    final_state: Mapping[str, Any],
    market_snapshot: Mapping[str, Any],
    price_returns: Mapping[str, Any],
    weights: Mapping[str, float],
    config: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    weighted_return = weighted_asset_return(price_returns["asset_returns"], weights)
    if weighted_return is None or price_returns.get("holding_period_return") is None:
        return None

    manager_signal = extract_signal(final_state.get("investment_plan", ""))
    final_signal = extract_signal(final_state.get("final_trade_decision", ""))
    research_scores = compute_research_role_scores(
        weighted_return,
        manager_signal,
        aligned_weight=float(config.get("research_adoption_aligned_weight", 1.0)),
        opposed_weight=float(config.get("research_adoption_opposed_weight", 0.3)),
        hold_weight=float(config.get("research_adoption_hold_weight", 0.5)),
        hold_band=float(config.get("research_hold_band", 0.002)),
    )
    final_exposure = {
        "BUY": 1.0,
        "OVERWEIGHT": 0.5,
        "HOLD": 0.0,
        "UNDERWEIGHT": -0.5,
        "SELL": -1.0,
    }[final_signal]
    strategy_return = final_exposure * float(price_returns["holding_period_return"])

    trading_scores = compute_trading_role_scores(
        strategy_return=strategy_return,
        weighted_return=weighted_return,
        final_signal=final_signal,
        aligned_weight=float(config.get("research_adoption_aligned_weight", 1.0)),
        opposed_weight=float(config.get("research_adoption_opposed_weight", 0.3)),
        hold_weight=float(config.get("research_adoption_hold_weight", 0.5)),
        hold_band=float(config.get("research_hold_band", 0.002)),
    )

    trade_id = sanitize_id(f"{ticker}_{trade_date}")
    merged_skill_ids = dict(final_state.get("research_skill_ids", {}) or {})
    merged_skill_ids.update(dict(final_state.get("trading_skill_ids", {}) or {}))

    return {
        "trade_id": trade_id,
        "ticker": ticker,
        "analysis_date": trade_date,
        "exit_date": price_returns.get("exit_date"),
        "entry_close": price_returns.get("entry_close"),
        "exit_close": price_returns.get("exit_close"),
        "asset_return_1d": price_returns.get("asset_return_1d"),
        "asset_return_5d": price_returns.get("asset_return_5d"),
        "asset_return_20d": price_returns.get("asset_return_20d"),
        "weighted_asset_return": weighted_return,
        "holding_period_return": price_returns.get("holding_period_return"),
        "strategy_return": strategy_return,
        "manager_signal": manager_signal,
        "final_signal": final_signal,
        # Research team (v2 targets)
        "bull_score": research_scores["bull"]["score"],
        "bear_score": research_scores["bear"]["score"],
        "research_manager_score": research_scores["research_manager"]["score"],
        "bull_adoption_weight": research_scores["bull"]["adoption_weight"],
        "bear_adoption_weight": research_scores["bear"]["adoption_weight"],
        # Trading team (v3 targets)
        "trader_score": trading_scores["trader"]["score"],
        "aggressive_score": trading_scores["aggressive"]["score"],
        "neutral_score": trading_scores["neutral"]["score"],
        "conservative_score": trading_scores["conservative"]["score"],
        "portfolio_manager_score": trading_scores["portfolio_manager"]["score"],
        "aggressive_adoption_weight": trading_scores["aggressive"]["adoption_weight"],
        "conservative_adoption_weight": trading_scores["conservative"]["adoption_weight"],
        "market_tags": list(market_snapshot.get("market_tags", [])),
        "market_snapshot": dict(market_snapshot),
        "retrieved_skill_ids": merged_skill_ids,
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_csv(path: Path, rows: List[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_safe(row.get(key)) for key in fieldnames})


def main() -> None:
    args = parse_args()
    weights = parse_horizon_weights(args.horizon_weights)
    output_dir = Path(args.results_dir or Path.cwd() / "research_team_backtests" / f"{args.ticker}_{args.start_date}_{args.end_date}")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args, output_dir, weights)
    baseline_warmup_days = 60
    max_horizon = max(
        [int(key.rstrip("d")) for key in weights]
        + [args.holding_period_days, baseline_warmup_days]
    )
    price_rows = fetch_price_rows(args.ticker, args.start_date, args.end_date, max_horizon)
    trade_dates = selected_trade_dates(price_rows, args.start_date, args.end_date)

    skillbank_path = config["research_skillbank_path"]
    graph = None
    general_skills_path = None
    if config.get("research_general_skills_enabled", True):
        general_skills_path = (
            config.get("research_general_skills_path") or DEFAULT_GENERAL_SKILLS_PATH
        )

    if args.replay_log_dir:
        skillbank = ResearchSkillBank(
            skillbank_path,
            retrieval_k=config.get("research_skill_retrieval_k", 3),
            probation_min_hits=config.get("research_skill_probation_min_hits", 5),
            min_success_rate=config.get("research_skill_min_success_rate", 0.35),
            regime_decay_factor=config.get("research_skill_regime_decay_factor", 0.97),
            general_skills_path=general_skills_path,
        )
    else:
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        selected_analysts = [
            analyst.strip()
            for analyst in args.selected_analysts.split(",")
            if analyst.strip()
        ]
        selected_analysts = [analyst for analyst in ANALYST_ORDER if analyst in selected_analysts]
        graph = TradingAgentsGraph(
            selected_analysts,
            config=config,
            debug=False,
        )
        skillbank = graph.research_skillbank or ResearchSkillBank(
            skillbank_path,
            retrieval_k=config.get("research_skill_retrieval_k", 3),
            probation_min_hits=config.get("research_skill_probation_min_hits", 5),
            min_success_rate=config.get("research_skill_min_success_rate", 0.35),
            regime_decay_factor=config.get("research_skill_regime_decay_factor", 0.97),
            general_skills_path=general_skills_path,
        )

    distiller = None
    batch_distiller = None
    temperature_supported = None
    if not args.dry_run:
        llm, fallback_llm, temperature_supported = create_distillation_llms(config)
        distiller = SkillDistiller(
            llm,
            fallback_llm=fallback_llm,
            rejected_dir=output_dir / "rejected_skills",
        )
        batch_distiller = BatchSkillDistiller(
            llm,
            fallback_llm=fallback_llm,
            rejected_dir=output_dir / "rejected_skills",
        )

    evolution = ResearchTeamEvolution(
        skillbank, distiller, config, batch_distiller=batch_distiller
    )

    analyst_cache: Optional[AnalystCache] = None
    if config.get("analyst_cache_enabled", True) and not args.replay_log_dir:
        analyst_cache_dir = config.get("analyst_cache_dir")
        if analyst_cache_dir:
            analyst_cache = AnalystCache(
                cache_dir=analyst_cache_dir,
                model_slug=config.get("quick_think_llm") or "default",
                language=config.get("output_language", "English"),
            )
    trades: List[Dict[str, Any]] = []
    role_rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    for trade_date in trade_dates:
        try:
            market_snapshot = compute_market_snapshot(args.ticker, price_rows, trade_date)
            market_snapshot["tool_signals"] = compute_tool_signals(price_rows, trade_date)
            price_returns = compute_asset_returns(
                price_rows,
                trade_date,
                horizons=[int(key.rstrip("d")) for key in weights],
                holding_period_days=args.holding_period_days,
            )
            if price_returns.get("holding_period_return") is None:
                skipped.append({"date": trade_date, "reason": "missing holding period exit price"})
                continue

            if args.replay_log_dir:
                replay_state = load_replay_state(args.replay_log_dir, trade_date)
                if replay_state is None:
                    skipped.append({"date": trade_date, "reason": "missing replay log"})
                    continue
                final_state = normalize_replay_state(replay_state)
                final_state["market_snapshot"] = market_snapshot
            else:
                cached_reports = None
                if analyst_cache is not None:
                    cached_reports = analyst_cache.get(args.ticker, trade_date)
                base_overrides = {"market_snapshot": market_snapshot}
                state_overrides = build_state_overrides(cached_reports, base_overrides)
                final_state, _ = graph.propagate(
                    args.ticker,
                    trade_date,
                    state_overrides=state_overrides,
                )
                if analyst_cache is not None and not cached_reports:
                    analyst_cache.set(
                        args.ticker,
                        trade_date,
                        extract_reports_for_cache(final_state),
                    )

            trade_record = build_trade_record(
                args.ticker,
                trade_date,
                final_state,
                market_snapshot,
                price_returns,
                weights,
                config,
            )
            if trade_record is None:
                skipped.append({"date": trade_date, "reason": "missing weighted return"})
                continue

            classifications = evolution.process_closed_trade(
                trade_record,
                final_state,
                dry_run=args.dry_run,
            )
            trade_record["classifications"] = classifications
            trades.append(trade_record)

            for role in (
                "bull", "bear", "research_manager",
                "trader", "aggressive", "neutral", "conservative", "portfolio_manager",
            ):
                role_rows.append(
                    {
                        "trade_id": trade_record["trade_id"],
                        "analysis_date": trade_date,
                        "role": role,
                        "score": trade_record[f"{role}_score"],
                        "classification": classifications.get(role),
                        "market_tags": trade_record["market_tags"],
                    }
                )
        except Exception as exc:
            skipped.append({"date": trade_date, "reason": str(exc)})

    # Final validation-epoch flush: batch-distill any remaining buffered trades.
    distillation_events: List[Dict[str, Any]] = []
    if not args.dry_run:
        distillation_events = evolution.flush_validation_epoch(force=True)
        with (output_dir / "distillation_events.json").open("w", encoding="utf-8") as f:
            json.dump(distillation_events, f, indent=2, ensure_ascii=False)

    write_csv(output_dir / "trades.csv", trades)
    write_csv(output_dir / "role_performance.csv", role_rows)

    metrics = summarize_portfolio_metrics(trades, holding_period_days=args.holding_period_days)
    baseline_rows = build_technical_baseline_rows(
        price_rows,
        trade_dates,
        holding_period_days=args.holding_period_days,
    )
    baseline_metrics = summarize_technical_baselines(
        baseline_rows,
        holding_period_days=args.holding_period_days,
    )
    metrics["benchmark_strategies"] = baseline_metrics
    write_csv(output_dir / "benchmark_strategy_returns.csv", baseline_rows)
    with (output_dir / "portfolio_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with (output_dir / "benchmark_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(baseline_metrics, f, indent=2, ensure_ascii=False)

    run_config = {
        "ticker": args.ticker,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "holding_period_days": args.holding_period_days,
        "horizon_weights": weights,
        "dry_run": args.dry_run,
        "replay_log_dir": args.replay_log_dir,
        "skipped": skipped,
        "retrieval_backend_used": skillbank.retrieval_backend_used,
        "distillation_temperature_supported": (
            None
            if args.dry_run
            else bool(temperature_supported and not getattr(distiller, "fallback_used", False))
        ),
        "distillation_temperature_fallback_used": (
            None if args.dry_run else bool(getattr(distiller, "fallback_used", False))
        ),
        "skillbank_path": None if args.dry_run else str(skillbank.path),
        "llm_provider": config.get("llm_provider"),
        "quick_think_llm": config.get("quick_think_llm"),
        "deep_think_llm": config.get("deep_think_llm"),
        "max_debate_rounds": config.get("max_debate_rounds"),
        "research_skill_retrieval_k": config.get("research_skill_retrieval_k"),
        "research_skill_probation_min_hits": config.get("research_skill_probation_min_hits"),
        "research_skill_min_success_rate": config.get("research_skill_min_success_rate"),
        "research_skill_regime_decay_factor": config.get("research_skill_regime_decay_factor"),
        "research_general_skills_enabled": config.get("research_general_skills_enabled"),
        "research_general_skills_path": str(general_skills_path) if general_skills_path else None,
        "research_batch_flush_every": config.get("research_batch_flush_every"),
        "research_batch_min_samples": config.get("research_batch_min_samples"),
        "research_batch_exemplar_count": config.get("research_batch_exemplar_count"),
        "distillation_events_count": len(distillation_events) if not args.dry_run else None,
        "analyst_cache_enabled": config.get("analyst_cache_enabled", True)
        and analyst_cache is not None,
        "analyst_cache_dir": str(analyst_cache.cache_dir) if analyst_cache else None,
        "analyst_cache_stats": analyst_cache.stats if analyst_cache else None,
        "research_team_skills_enabled": config.get("research_team_skills_enabled", True),
        "trading_team_skills_enabled": config.get("trading_team_skills_enabled", False),
        "evolving_roles": list(config.get("evolving_roles") or ()),
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    print(f"Wrote research team backtest outputs to {output_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
