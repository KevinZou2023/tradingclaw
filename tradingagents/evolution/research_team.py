"""Agent evolution orchestration (v3-capable).

V3 extends the v2 architecture by adding 5 trading-layer roles
(trader / aggressive / neutral / conservative / portfolio_manager) alongside
the original 3 research-layer roles (bull / bear / research_manager). The
controller runs the same buffer → validation-epoch → batch-distill flow for
every enabled role.

Role subset used on any given run is driven by `evolving_roles` config
(defaults to all 8). In v3 experiments, research-team skills are disabled at
the graph level but role scoring still happens for observability.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .skillbank import ResearchSkillBank


RESEARCH_ROLES = ("bull", "bear", "research_manager")
TRADING_ROLES = ("trader", "aggressive", "neutral", "conservative", "portfolio_manager")
ALL_ROLES = RESEARCH_ROLES + TRADING_ROLES


def extract_role_outputs(final_state: Mapping[str, Any]) -> Dict[str, str]:
    """Pull the textual output of every agent role from the graph's final state."""
    debate = final_state.get("investment_debate_state", {}) or {}
    risk = final_state.get("risk_debate_state", {}) or {}
    return {
        # research team
        "bull": str(debate.get("bull_history", "")),
        "bear": str(debate.get("bear_history", "")),
        "research_manager": str(
            debate.get("judge_decision", "") or final_state.get("investment_plan", "")
        ),
        # trading team
        "trader": str(final_state.get("trader_investment_plan", "")),
        "aggressive": str(risk.get("aggressive_history", "")),
        "neutral": str(risk.get("neutral_history", "")),
        "conservative": str(risk.get("conservative_history", "")),
        "portfolio_manager": str(
            final_state.get("final_trade_decision", "")
            or risk.get("judge_decision", "")
        ),
    }


def extract_retrieved_skill_ids(final_state: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Combine research_skill_ids + trading_skill_ids from state into one dict keyed by role."""
    research_ids = final_state.get("research_skill_ids", {}) or {}
    trading_ids = final_state.get("trading_skill_ids", {}) or {}
    out: Dict[str, List[str]] = {}
    for role in ALL_ROLES:
        ids = research_ids.get(role) if role in RESEARCH_ROLES else trading_ids.get(role)
        out[role] = list(ids or [])
    return out


def _tag_key(market_tags: Iterable[str] | None) -> str:
    if not market_tags:
        return "_untagged_"
    cleaned = sorted({str(tag).strip() for tag in market_tags if str(tag).strip()})
    return "+".join(cleaned) if cleaned else "_untagged_"


class ResearchTeamEvolution:
    """Buffer trades during rollout; batch-distill at validation epochs."""

    def __init__(
        self,
        skillbank: ResearchSkillBank,
        distiller: Any | None,
        config: Mapping[str, Any],
        batch_distiller: Any | None = None,
    ):
        self.skillbank = skillbank
        self.distiller = distiller
        self.batch_distiller = batch_distiller
        self.config = dict(config)
        self.role_score_history: Dict[str, List[float]] = defaultdict(list)
        self.trade_buffer: List[Dict[str, Any]] = []
        self.distillation_log: List[Dict[str, Any]] = []

    def _evolving_roles(self) -> tuple:
        raw = self.config.get("evolving_roles")
        if not raw:
            return ALL_ROLES
        if isinstance(raw, str):
            return tuple(r.strip() for r in raw.split(",") if r.strip())
        return tuple(raw)

    def process_closed_trade(
        self,
        trade_record: Mapping[str, Any],
        final_state: Mapping[str, Any],
        dry_run: bool = False,
    ) -> Dict[str, Optional[str]]:
        """Buffer the closed trade; record per-regime stats on retrieved skills."""
        role_outputs = extract_role_outputs(final_state)
        retrieved_ids = extract_retrieved_skill_ids(final_state)
        role_scores: Dict[str, float] = {}
        for role in ALL_ROLES:
            role_scores[role] = float(trade_record.get(f"{role}_score", 0.0))

        for role in ALL_ROLES:
            self.role_score_history[role].append(role_scores[role])

        if dry_run:
            return {role: None for role in ALL_ROLES}

        market_tags = list((trade_record.get("market_snapshot") or {}).get("market_tags", []))
        self.skillbank.record_skill_results(retrieved_ids, role_scores, market_tags=market_tags)

        self.trade_buffer.append(
            {
                "trade_id": trade_record.get("trade_id"),
                "analysis_date": trade_record.get("analysis_date"),
                "market_tags": market_tags,
                "tag_key": _tag_key(market_tags),
                "trade_record": dict(trade_record),
                "role_outputs": dict(role_outputs),
                "role_scores": dict(role_scores),
            }
        )

        flush_every = int(self.config.get("research_batch_flush_every", 0) or 0)
        if flush_every > 0 and len(self.trade_buffer) >= flush_every:
            self.flush_validation_epoch(force=False)

        self.skillbank.save()
        return {role: None for role in ALL_ROLES}

    def flush_validation_epoch(self, force: bool = False) -> List[Dict[str, Any]]:
        """Batch-distill skills for every enabled (role, tag_key) group."""
        events: List[Dict[str, Any]] = []
        if not self.trade_buffer:
            return events
        if self.batch_distiller is None:
            self.trade_buffer.clear()
            return events

        evolving = self._evolving_roles()
        min_samples = int(self.config.get("research_batch_min_samples", 3))
        exemplar_count = int(self.config.get("research_batch_exemplar_count", 3))
        high_threshold = float(self.config.get("research_high_score_threshold", 0.002))
        low_threshold = float(self.config.get("research_low_score_threshold", -0.002))
        volatility_threshold = float(self.config.get("research_volatility_threshold", 0.01))

        groups: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for example in self.trade_buffer:
            tag_key = example["tag_key"]
            for role in evolving:
                if role not in ALL_ROLES:
                    continue
                groups[(role, tag_key)].append(
                    {
                        **example,
                        "role": role,
                        "role_score": example["role_scores"][role],
                        "role_output": example["role_outputs"][role],
                    }
                )

        for (role, tag_key), group_examples in groups.items():
            if len(group_examples) < min_samples:
                continue

            scores = [float(e["role_score"]) for e in group_examples]
            mean_score = statistics.fmean(scores)
            std_score = statistics.pstdev(scores) if len(scores) >= 2 else 0.0
            success_rate = sum(1 for s in scores if s > 0) / len(scores)
            group_stats = {
                "mean": mean_score,
                "std": std_score,
                "success_rate": success_rate,
                "n": len(group_examples),
            }

            kind = self._decide_kind(
                mean_score=mean_score,
                std_score=std_score,
                high_threshold=high_threshold,
                low_threshold=low_threshold,
                volatility_threshold=volatility_threshold,
            )
            if kind is None:
                events.append(
                    {"role": role, "tag_key": tag_key, "decision": "skip", "stats": group_stats}
                )
                continue

            exemplars = self._select_exemplars(group_examples, kind, exemplar_count)

            existing_context, _ = self.skillbank.format_prompt_context(
                role,
                "\n".join(str(e["role_output"]) for e in exemplars)[:2000],
                market_tags=[t for t in tag_key.split("+") if t and t != "_untagged_"],
                k=3,
            )

            skill = self.batch_distiller.distill(
                role=role,
                kind=kind,
                tag_key=tag_key,
                exemplars=exemplars,
                group_stats=group_stats,
                existing_skill_context=existing_context,
            )
            event = {
                "role": role,
                "tag_key": tag_key,
                "kind": kind,
                "stats": group_stats,
                "exemplar_trade_ids": [
                    (e.get("trade_record") or {}).get("trade_id") for e in exemplars
                ],
                "added": bool(skill),
            }
            if skill is not None:
                self.skillbank.add_or_update_skill(skill)
                event["skill_id"] = skill.get("id") or skill.get("name")
            events.append(event)

        self.distillation_log.extend(events)
        self.trade_buffer.clear()
        self.skillbank.save()
        return events

    @staticmethod
    def _decide_kind(
        mean_score: float,
        std_score: float,
        high_threshold: float,
        low_threshold: float,
        volatility_threshold: float,
    ) -> Optional[str]:
        if std_score > volatility_threshold:
            return "conditional"
        if mean_score > high_threshold:
            return "positive"
        if mean_score < low_threshold:
            return "reflection"
        return None

    @staticmethod
    def _select_exemplars(
        group_examples: List[Dict[str, Any]], kind: str, exemplar_count: int
    ) -> List[Dict[str, Any]]:
        sorted_by_score = sorted(
            group_examples, key=lambda e: float(e["role_score"]), reverse=True
        )
        if kind == "positive":
            return sorted_by_score[:exemplar_count]
        if kind == "reflection":
            return sorted_by_score[-exemplar_count:]
        half = max(1, exemplar_count // 2)
        tops = sorted_by_score[:half]
        bottoms = sorted_by_score[-(exemplar_count - half):]
        return tops + bottoms
