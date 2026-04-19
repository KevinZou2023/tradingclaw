"""Research Team evolution orchestration.

V2 architecture: trades are buffered during rollout; skill distillation runs as
a batch operation at the validation epoch boundary, following SkillRL's
differential processing (positive from top-K winners, reflection from bottom-K
losers, conditional from high-variance groups).
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional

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
        # Buffered trade examples for batch distillation.
        self.trade_buffer: List[Dict[str, Any]] = []
        self.distillation_log: List[Dict[str, Any]] = []

    def process_closed_trade(
        self,
        trade_record: Mapping[str, Any],
        final_state: Mapping[str, Any],
        dry_run: bool = False,
    ) -> Dict[str, Optional[str]]:
        """Record per-regime stats on retrieved skills and buffer the trade.

        In v2 this does NOT distill per-trade. Distillation runs in
        `flush_validation_epoch` at batch boundaries or end-of-run.
        """
        role_outputs = extract_role_outputs(final_state)
        retrieved_ids = extract_retrieved_skill_ids(final_state)
        role_scores = {
            "bull": float(trade_record.get("bull_score", 0.0)),
            "bear": float(trade_record.get("bear_score", 0.0)),
            "research_manager": float(trade_record.get("research_manager_score", 0.0)),
        }

        # Legacy: track role score history for observability; classifications in v2 are computed per-batch.
        for role in RESEARCH_ROLES:
            self.role_score_history[role].append(role_scores[role])

        if dry_run:
            return {role: None for role in RESEARCH_ROLES}

        market_tags = list((trade_record.get("market_snapshot") or {}).get("market_tags", []))
        self.skillbank.record_skill_results(retrieved_ids, role_scores, market_tags=market_tags)

        # Buffer the trade for the next validation epoch.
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

        # Periodic flush if configured.
        flush_every = int(self.config.get("research_batch_flush_every", 0) or 0)
        if flush_every > 0 and len(self.trade_buffer) >= flush_every:
            self.flush_validation_epoch(force=False)

        self.skillbank.save()
        return {role: None for role in RESEARCH_ROLES}

    # ------------------------------------------------------------------ batch

    def flush_validation_epoch(self, force: bool = False) -> List[Dict[str, Any]]:
        """Analyse buffered trades and trigger batch distillation per (role, tag_key).

        Returns a list of distillation events (for logging/inspection).
        """
        events: List[Dict[str, Any]] = []
        if not self.trade_buffer:
            return events
        if self.batch_distiller is None:
            # Nothing to distill with; clear buffer to avoid unbounded growth.
            self.trade_buffer.clear()
            return events

        min_samples = int(self.config.get("research_batch_min_samples", 3))
        exemplar_count = int(self.config.get("research_batch_exemplar_count", 3))
        high_threshold = float(self.config.get("research_high_score_threshold", 0.002))
        low_threshold = float(self.config.get("research_low_score_threshold", -0.002))
        volatility_threshold = float(self.config.get("research_volatility_threshold", 0.01))

        # Group by (role, tag_key).
        groups: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for example in self.trade_buffer:
            tag_key = example["tag_key"]
            for role in RESEARCH_ROLES:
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
        """Map group stats to a skill kind.

        Priority:
          - high variance → conditional (surface the regime-splitting condition)
          - consistent wins → positive
          - consistent losses → reflection
          - otherwise no distillation (signal too weak)
        """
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
        # Conditional: mix top and bottom to surface the regime boundary.
        half = max(1, exemplar_count // 2)
        tops = sorted_by_score[:half]
        bottoms = sorted_by_score[-(exemplar_count - half):]
        return tops + bottoms
