"""Persistent skill library for Research Team evolution."""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SKILL_KINDS = {"positive", "reflection", "conditional", "general"}
ROLE_LABELS = {
    # Research team (v2 evolution target)
    "bull": "Bull Researcher",
    "bear": "Bear Researcher",
    "research_manager": "Research Manager",
    # Trading team (v3 evolution target)
    "trader": "Trader",
    "aggressive": "Aggressive Risk Analyst",
    "neutral": "Neutral Risk Analyst",
    "conservative": "Conservative Risk Analyst",
    "portfolio_manager": "Portfolio Manager",
}

DEFAULT_GENERAL_SKILLS_PATH = Path(__file__).resolve().parent / "general_skills.json"

try:
    from .analyst_tools import format_tool_snippet
except Exception:  # pragma: no cover - analyst_tools is optional at import time
    format_tool_snippet = None  # type: ignore[assignment]

KEYWORD_EXPANSIONS = {
    "rsi": "relative strength index overbought oversold momentum",
    "relative": "rsi relative strength index",
    "macd": "moving average convergence divergence momentum crossover",
    "volatility": "vol std risk drawdown choppy range uncertainty",
    "valuation": "pe ratio price earnings multiple expensive cheap",
    "earnings": "revenue profit margin guidance eps fundamentals",
    "sentiment": "social media news market mood crowd investor",
    "trend": "uptrend downtrend momentum moving average",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> List[str]:
    expanded = text.lower()
    for key, extra in KEYWORD_EXPANSIONS.items():
        if key in expanded:
            expanded += " " + extra
    return re.findall(r"\b\w+\b", expanded)


def _skill_text(skill: Mapping[str, Any]) -> str:
    return " ".join(
        str(skill.get(key, ""))
        for key in ("name", "principle", "when_to_apply")
    )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _lexical_similarity(left: str, right: str) -> float:
    left_tokens = set(_tokenize(left))
    right_tokens = set(_tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


class _EmbeddingRetriever:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = self.model.encode(list(texts), normalize_embeddings=False)
        return [list(map(float, vector)) for vector in vectors]


class ResearchSkillBank:
    """JSON-backed role-specific skill library with retrieval and tracking."""

    def __init__(
        self,
        path: str | Path,
        retrieval_k: int = 3,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        prefer_embedding: bool = True,
        probation_min_hits: int = 5,
        min_success_rate: float = 0.35,
        regime_decay_factor: float = 0.97,
        general_skills_path: Optional[str | Path] = None,
    ):
        self.path = Path(path)
        self.retrieval_k = int(retrieval_k)
        self.embedding_model = embedding_model
        self.probation_min_hits = max(0, int(probation_min_hits))
        self.min_success_rate = float(min_success_rate)
        self.regime_decay_factor = float(regime_decay_factor)
        self.general_skills_path = (
            Path(general_skills_path) if general_skills_path else None
        )
        self.trade_index = 0
        self.skills: List[Dict[str, Any]] = []
        self._embedding_retriever = None
        self.retrieval_backend_used = "bm25"
        self.load()
        if self.general_skills_path is not None:
            self._seed_general_skills()
        if prefer_embedding:
            self._init_embedding_backend()

    def _seed_general_skills(self) -> None:
        """Merge frozen general skills from shipped JSON, dedup by id."""
        if self.general_skills_path is None or not self.general_skills_path.exists():
            return
        with self.general_skills_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        existing_ids = {str(s.get("id")) for s in self.skills if s.get("id")}
        now = _utc_now()
        for skill in data.get("skills", []):
            sid = str(skill.get("id", ""))
            if not sid or sid in existing_ids:
                continue
            normalized = dict(skill)
            normalized.setdefault("created_at", now)
            normalized["updated_at"] = normalized.get("updated_at") or now
            normalized.setdefault("hit_count", 0)
            normalized.setdefault("success_count", 0)
            normalized.setdefault("use_count", 0)
            normalized.setdefault("performance_by_tag", {})
            normalized.setdefault("market_tags", [])
            normalized.setdefault("frozen", True)
            normalized.setdefault("kind", "general")
            self.skills.append(normalized)
            existing_ids.add(sid)

    def _init_embedding_backend(self) -> None:
        try:
            self._embedding_retriever = _EmbeddingRetriever(self.embedding_model)
            self.retrieval_backend_used = "embedding"
        except Exception:
            self._embedding_retriever = None
            self.retrieval_backend_used = "bm25"

    def load(self) -> None:
        if not self.path.exists():
            self.skills = []
            self.trade_index = 0
            return
        with self.path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.skills = list(data.get("skills", []))
        self.trade_index = int(data.get("trade_index", 0))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 2,
            "retrieval_backend_used": self.retrieval_backend_used,
            "trade_index": int(self.trade_index),
            "skills": self.skills,
        }
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _role_skills(self, role: str) -> List[Dict[str, Any]]:
        return [skill for skill in self.skills if skill.get("role") == role]

    @staticmethod
    def _tag_key(tags: Optional[Iterable[str]]) -> str:
        """Deterministic key for a set of market tags (e.g. 'low_vol+uptrend')."""
        if not tags:
            return "_untagged_"
        cleaned = sorted({str(tag).strip() for tag in tags if str(tag).strip()})
        return "+".join(cleaned) if cleaned else "_untagged_"

    def _effective_bucket(
        self, bucket: Mapping[str, Any]
    ) -> Tuple[float, float]:
        """Apply age-based decay to a per-regime bucket's hit/success counts."""
        last_seen = int(bucket.get("last_trade_index", self.trade_index))
        age = max(0, int(self.trade_index) - last_seen)
        if age == 0:
            return float(bucket.get("hit", 0)), float(bucket.get("success", 0))
        factor = self.regime_decay_factor ** age
        return (
            float(bucket.get("hit", 0)) * factor,
            float(bucket.get("success", 0)) * factor,
        )

    def _is_eligible(
        self, skill: Mapping[str, Any], current_tags: Optional[Iterable[str]] = None
    ) -> bool:
        """Per-regime eligibility: probation for unseen/stale, else success-rate gate.

        Frozen general skills bypass the gate entirely.
        """
        if skill.get("frozen", False):
            return True
        tag_key = self._tag_key(current_tags)
        buckets = skill.get("performance_by_tag") or {}
        bucket = buckets.get(tag_key)
        if bucket is None:
            return True  # unseen regime → probation (allow)
        hit, success = self._effective_bucket(bucket)
        if hit < self.probation_min_hits:
            return True  # fresh or decayed back into probation
        success_rate = success / hit if hit > 0 else 0.0
        return success_rate >= self.min_success_rate

    def retrieve(
        self,
        role: str,
        query: str,
        market_tags: Optional[Iterable[str]] = None,
        k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve all general skills for this role, plus top-k specific skills."""
        k = int(k or self.retrieval_k)
        role_skills = self._role_skills(role)
        general = [s for s in role_skills if s.get("kind") == "general"]
        specific_candidates = [
            s
            for s in role_skills
            if s.get("kind") != "general" and self._is_eligible(s, market_tags)
        ]
        if not specific_candidates or k <= 0:
            return general
        candidates = specific_candidates

        pool_size = max(k * 3, k)
        if self._embedding_retriever is not None:
            scored = self._embedding_scores(candidates, query)
        else:
            scored = self._bm25_scores(candidates, query)

        scored = sorted(scored, key=lambda item: item[1], reverse=True)[:pool_size]
        current_tags = set(market_tags or [])

        reranked = []
        for skill, score in scored:
            skill_tags = set(skill.get("market_tags", []))
            tag_overlap = len(current_tags & skill_tags)
            tag_bonus = 0.15 * tag_overlap
            reranked.append((skill, score + tag_bonus))

        top_specific = [
            skill
            for skill, _ in sorted(reranked, key=lambda item: item[1], reverse=True)[:k]
        ]
        return general + top_specific

    def _embedding_scores(
        self,
        candidates: Sequence[Dict[str, Any]],
        query: str,
    ) -> List[Tuple[Dict[str, Any], float]]:
        texts = [_skill_text(skill) for skill in candidates]
        try:
            vectors = self._embedding_retriever.encode([query] + texts)
        except Exception:
            self._embedding_retriever = None
            self.retrieval_backend_used = "bm25"
            return self._bm25_scores(candidates, query)
        query_vector = vectors[0]
        return [
            (skill, _cosine(query_vector, vector))
            for skill, vector in zip(candidates, vectors[1:])
        ]

    def _bm25_scores(
        self,
        candidates: Sequence[Dict[str, Any]],
        query: str,
    ) -> List[Tuple[Dict[str, Any], float]]:
        texts = [_skill_text(skill) for skill in candidates]
        tokenized_docs = [_tokenize(text) for text in texts]
        query_tokens = _tokenize(query)

        try:
            from rank_bm25 import BM25Okapi

            bm25 = BM25Okapi(tokenized_docs)
            raw_scores = bm25.get_scores(query_tokens)
            return [
                (skill, float(score))
                for skill, score in zip(candidates, raw_scores)
            ]
        except Exception:
            query_set = set(query_tokens)
            scored = []
            for skill, doc_tokens in zip(candidates, tokenized_docs):
                doc_set = set(doc_tokens)
                if not doc_set or not query_set:
                    score = 0.0
                else:
                    score = len(query_set & doc_set) / math.sqrt(len(doc_set))
                scored.append((skill, score))
            return scored

    def format_prompt_context(
        self,
        role: str,
        query: str,
        market_tags: Optional[Iterable[str]] = None,
        k: Optional[int] = None,
        tool_signals: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Tuple[str, List[str]]:
        """Return grouped prompt text and injected skill ids.

        If `tool_signals` is provided and a skill lists `tool_calls`, the
        corresponding current-fact values are rendered under that skill so the
        agent argues from concrete numbers, not textual suggestion alone.
        """
        skills = self.retrieve(role, query, market_tags=market_tags, k=k)
        if not skills:
            return "", []

        grouped = {"general": [], "positive": [], "reflection": [], "conditional": []}
        for skill in skills:
            grouped.setdefault(skill.get("kind", "positive"), []).append(skill)

        headings = {
            "general": "Foundational principles (always apply)",
            "positive": "Positive skills to reuse",
            "reflection": "Reflection skills to avoid",
            "conditional": "Conditional skills to apply only when matching conditions hold",
        }
        lines = ["Skills from Research SkillBank:"]
        for kind in ("general", "positive", "reflection", "conditional"):
            if not grouped[kind]:
                continue
            lines.append(f"{headings[kind]}:")
            for skill in grouped[kind]:
                suffix = ""
                if kind == "general" and skill.get("source"):
                    suffix = f" (source: {skill.get('source')})"
                lines.append(
                    f"- [{skill['id']}] {skill.get('name', '')}: "
                    f"{skill.get('principle', '')} "
                    f"Apply when: {skill.get('when_to_apply', '')}{suffix}"
                )
                tool_calls = skill.get("tool_calls") or []
                if tool_calls and tool_signals and format_tool_snippet is not None:
                    snippet = format_tool_snippet(tool_signals, tool_calls)
                    if snippet:
                        lines.append(snippet)

        return "\n".join(lines), [str(skill["id"]) for skill in skills]

    def add_or_update_skill(self, skill: Mapping[str, Any]) -> Dict[str, Any]:
        """Add a skill or update a similar same-role, same-kind skill."""
        normalized = self._normalize_skill(skill)
        duplicate = self._find_duplicate(normalized)
        if duplicate is None:
            self.skills.append(normalized)
            return normalized

        duplicate["updated_at"] = _utc_now()
        # Keep original market_tags as provenance; per-regime stats are tracked
        # in performance_by_tag, so unioning tags would blur the applicability signal.
        if abs(float(normalized.get("score", 0.0))) >= abs(float(duplicate.get("score", 0.0))):
            for key in ("name", "principle", "when_to_apply", "evidence", "score"):
                duplicate[key] = normalized.get(key)
        return duplicate

    def _normalize_skill(self, skill: Mapping[str, Any]) -> Dict[str, Any]:
        role = str(skill.get("role", "")).strip()
        kind = str(skill.get("kind", "")).strip()
        if role not in ROLE_LABELS:
            raise ValueError(f"Unsupported research skill role: {role}")
        if kind not in SKILL_KINDS:
            raise ValueError(f"Unsupported research skill kind: {kind}")

        now = _utc_now()
        normalized = dict(skill)
        normalized.setdefault("id", f"{role}-{kind}-{uuid.uuid4().hex[:12]}")
        normalized.setdefault("created_at", now)
        normalized["updated_at"] = normalized.get("updated_at") or now
        normalized.setdefault("hit_count", 0)
        normalized.setdefault("success_count", 0)
        normalized.setdefault("use_count", 0)
        normalized.setdefault("performance_by_tag", {})
        normalized["market_tags"] = list(normalized.get("market_tags", []))
        normalized["role"] = role
        normalized["kind"] = kind
        return normalized

    def _find_duplicate(self, new_skill: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        new_text = _skill_text(new_skill)
        for existing in self.skills:
            if existing.get("frozen", False):
                continue
            if existing.get("role") != new_skill.get("role"):
                continue
            if existing.get("kind") != new_skill.get("kind"):
                continue
            similarity = _lexical_similarity(_skill_text(existing), new_text)
            if similarity >= 0.72:
                return existing
        return None

    def record_skill_results(
        self,
        retrieved_skill_ids_by_role: Mapping[str, Iterable[str]],
        role_scores: Mapping[str, float],
        market_tags: Optional[Iterable[str]] = None,
    ) -> None:
        """Record per-regime hit/success for skills injected into one trade."""
        self.trade_index += 1
        tag_key = self._tag_key(market_tags)
        id_to_skill = {str(skill.get("id")): skill for skill in self.skills}
        for role, skill_ids in retrieved_skill_ids_by_role.items():
            score = float(role_scores.get(role, 0.0))
            seen = set()
            for skill_id in skill_ids or []:
                if skill_id in seen:
                    continue
                seen.add(skill_id)
                skill = id_to_skill.get(str(skill_id))
                if skill is None:
                    continue
                perf = skill.setdefault("performance_by_tag", {})
                bucket = perf.setdefault(
                    tag_key,
                    {"hit": 0.0, "success": 0.0, "last_trade_index": self.trade_index},
                )
                bucket["hit"] = float(bucket.get("hit", 0)) + 1.0
                if score > 0:
                    bucket["success"] = float(bucket.get("success", 0)) + 1.0
                bucket["last_trade_index"] = self.trade_index
                skill["hit_count"] = int(skill.get("hit_count", 0)) + 1
                skill["use_count"] = int(skill.get("use_count", 0)) + 1
                if score > 0:
                    skill["success_count"] = int(skill.get("success_count", 0)) + 1
                skill["updated_at"] = _utc_now()
