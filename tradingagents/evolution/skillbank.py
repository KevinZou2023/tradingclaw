"""Persistent skill library for Research Team evolution."""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SKILL_KINDS = {"positive", "reflection", "conditional"}
ROLE_LABELS = {
    "bull": "Bull Researcher",
    "bear": "Bear Researcher",
    "research_manager": "Research Manager",
}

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
    ):
        self.path = Path(path)
        self.retrieval_k = int(retrieval_k)
        self.embedding_model = embedding_model
        self.skills: List[Dict[str, Any]] = []
        self._embedding_retriever = None
        self.retrieval_backend_used = "bm25"
        self.load()
        if prefer_embedding:
            self._init_embedding_backend()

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
            return
        with self.path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.skills = list(data.get("skills", []))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 1,
            "retrieval_backend_used": self.retrieval_backend_used,
            "skills": self.skills,
        }
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _role_skills(self, role: str) -> List[Dict[str, Any]]:
        return [skill for skill in self.skills if skill.get("role") == role]

    def retrieve(
        self,
        role: str,
        query: str,
        market_tags: Optional[Iterable[str]] = None,
        k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top skills for a role, reranked by market tag overlap."""
        k = int(k or self.retrieval_k)
        candidates = self._role_skills(role)
        if not candidates or k <= 0:
            return []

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

        return [
            skill
            for skill, _ in sorted(reranked, key=lambda item: item[1], reverse=True)[:k]
        ]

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
    ) -> Tuple[str, List[str]]:
        """Return grouped prompt text and injected skill ids."""
        skills = self.retrieve(role, query, market_tags=market_tags, k=k)
        if not skills:
            return "", []

        grouped = {"positive": [], "reflection": [], "conditional": []}
        for skill in skills:
            grouped.setdefault(skill.get("kind", "positive"), []).append(skill)

        headings = {
            "positive": "Positive skills to reuse",
            "reflection": "Reflection skills to avoid",
            "conditional": "Conditional skills to apply only when matching conditions hold",
        }
        lines = ["Skills from Research SkillBank:"]
        for kind in ("positive", "reflection", "conditional"):
            if not grouped[kind]:
                continue
            lines.append(f"{headings[kind]}:")
            for skill in grouped[kind]:
                lines.append(
                    f"- [{skill['id']}] {skill.get('name', '')}: "
                    f"{skill.get('principle', '')} "
                    f"Apply when: {skill.get('when_to_apply', '')}"
                )

        return "\n".join(lines), [str(skill["id"]) for skill in skills]

    def add_or_update_skill(self, skill: Mapping[str, Any]) -> Dict[str, Any]:
        """Add a skill or update a similar same-role, same-kind skill."""
        normalized = self._normalize_skill(skill)
        duplicate = self._find_duplicate(normalized)
        if duplicate is None:
            self.skills.append(normalized)
            return normalized

        duplicate["updated_at"] = _utc_now()
        duplicate["market_tags"] = sorted(
            set(duplicate.get("market_tags", [])) | set(normalized.get("market_tags", []))
        )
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
        normalized["market_tags"] = list(normalized.get("market_tags", []))
        normalized["role"] = role
        normalized["kind"] = kind
        return normalized

    def _find_duplicate(self, new_skill: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        new_text = _skill_text(new_skill)
        for existing in self.skills:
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
    ) -> None:
        """Increment hit/success counters for skills injected into a trade."""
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
                skill["hit_count"] = int(skill.get("hit_count", 0)) + 1
                skill["use_count"] = int(skill.get("use_count", 0)) + 1
                if score > 0:
                    skill["success_count"] = int(skill.get("success_count", 0)) + 1
                skill["updated_at"] = _utc_now()
