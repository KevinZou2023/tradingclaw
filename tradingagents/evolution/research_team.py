"""Research Team evolution orchestration."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, Mapping, Optional

from .performance import classify_role_performance
from .skillbank import ResearchSkillBank


RESEARCH_ROLES = ("bull", "bear", "research_manager")


def extract_role_outputs(final_state: Mapping[str, Any]) -> Dict[str, str]:
    debate_state = final_state.get("investment_debate_state", {}) or {}
    return {
        "bull": str(debate_state.get("bull_history", "")),
        "bear": str(debate_state.get("bear_history", "")),
        "research_manager": str(debate_state.get("judge_decision", "") or final_state.get("investment_plan", "")),
    }


def extract_retrieved_skill_ids(final_state: Mapping[str, Any]) -> Dict[str, Iterable[str]]:
    ids = final_state.get("research_skill_ids", {}) or {}
    return {
        role: list(ids.get(role, []))
        for role in RESEARCH_ROLES
    }


class ResearchTeamEvolution:
    """Evaluate closed trades and update the Research SkillBank."""

    def __init__(
        self,
        skillbank: ResearchSkillBank,
        distiller: Any | None,
        config: Mapping[str, Any],
    ):
        self.skillbank = skillbank
        self.distiller = distiller
        self.config = dict(config)
        self.role_score_history: Dict[str, list[float]] = defaultdict(list)

    def process_closed_trade(
        self,
        trade_record: Mapping[str, Any],
        final_state: Mapping[str, Any],
        dry_run: bool = False,
    ) -> Dict[str, Optional[str]]:
        """Classify role performance and optionally distill skills."""
        role_outputs = extract_role_outputs(final_state)
        retrieved_ids = extract_retrieved_skill_ids(final_state)
        role_scores = {
            "bull": float(trade_record.get("bull_score", 0.0)),
            "bear": float(trade_record.get("bear_score", 0.0)),
            "research_manager": float(trade_record.get("research_manager_score", 0.0)),
        }

        classifications: Dict[str, Optional[str]] = {}
        for role in RESEARCH_ROLES:
            self.role_score_history[role].append(role_scores[role])
            classifications[role] = classify_role_performance(
                self.role_score_history[role],
                high_threshold=float(self.config.get("research_high_score_threshold", 0.002)),
                low_threshold=float(self.config.get("research_low_score_threshold", -0.002)),
                volatility_threshold=float(self.config.get("research_volatility_threshold", 0.01)),
            )

        if dry_run:
            return classifications

        self.skillbank.record_skill_results(retrieved_ids, role_scores)

        for role, kind in classifications.items():
            if kind is None or self.distiller is None:
                continue
            query = role_outputs.get(role, "")
            existing_context, _ = self.skillbank.format_prompt_context(
                role,
                query,
                market_tags=(trade_record.get("market_snapshot") or {}).get("market_tags", []),
                k=3,
            )
            skill = self.distiller.distill(
                role=role,
                kind=kind,
                trade_record=trade_record,
                role_output=role_outputs.get(role, ""),
                market_snapshot=trade_record.get("market_snapshot") or {},
                role_score=role_scores[role],
                existing_skill_context=existing_context,
            )
            if skill is not None:
                self.skillbank.add_or_update_skill(skill)

        self.skillbank.save()
        return classifications
