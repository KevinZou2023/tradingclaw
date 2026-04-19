"""Filesystem-backed cache of analyst reports, keyed by (ticker, date, model).

Analyst outputs (market/social/news/fundamentals reports) do not depend on
the research skillbank — only on ticker, date, underlying data, and the LLM
that produces them. Caching them lets the research team (Bull/Bear/Manager)
be re-run with different skillbank configurations without paying for all
four analysts' LLM calls each time. This turns an iteration from ~9h to
~2-3h on the AMZN Q1 window.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


# Maps a short analyst key to the corresponding state field name populated by the analyst node.
ANALYST_TO_REPORT = {
    "market": "market_report",
    "social": "sentiment_report",
    "news": "news_report",
    "fundamentals": "fundamentals_report",
}

REPORT_FIELDS = tuple(ANALYST_TO_REPORT.values())

# Research-team output fields that are ALSO deterministic given (ticker, date,
# model) when research-team skills are disabled (v3 mode). Caching these makes
# v3 iteration ~2-3h instead of ~9h because Bull/Bear/Research-Manager LLM
# calls are also skipped on cache hits.
RESEARCH_PLAN_FIELDS = ("investment_plan",)

ALL_CACHE_FIELDS = REPORT_FIELDS + RESEARCH_PLAN_FIELDS


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "default"))


class AnalystCache:
    """Key = (ticker, trade_date, model_slug, language).

    Stored as a single JSON file per (ticker, date, model, language). A miss
    returns None; a hit returns a dict of {report_field: text}. `set` persists
    only when at least one report is non-empty, so partial failures don't
    poison the cache.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        model_slug: str,
        language: str = "English",
    ):
        self.cache_dir = Path(cache_dir)
        self.model_slug = str(model_slug or "")
        self.language = str(language or "English")
        self._stats = {"hits": 0, "misses": 0, "writes": 0}

    def _cache_path(self, ticker: str, date: str) -> Path:
        return (
            self.cache_dir
            / _safe_slug(ticker).upper()
            / f"{_safe_slug(date)}__{_safe_slug(self.model_slug)}__{_safe_slug(self.language)}.json"
        )

    def get(self, ticker: str, date: str) -> Optional[Dict[str, str]]:
        path = self._cache_path(ticker, date)
        if not path.exists():
            self._stats["misses"] += 1
            return None
        try:
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError):
            self._stats["misses"] += 1
            return None

        reports = payload.get("reports") or {}
        # Require at least one non-empty analyst report to count as a valid hit
        # (research_plan alone is not sufficient to trust the cache).
        if not any(reports.get(field) for field in REPORT_FIELDS):
            self._stats["misses"] += 1
            return None
        self._stats["hits"] += 1
        return {field: str(reports.get(field, "") or "") for field in ALL_CACHE_FIELDS}

    def set(self, ticker: str, date: str, reports: Mapping[str, str]) -> bool:
        """Persist only if at least one report field is non-empty. Returns True if written."""
        cleaned = {
            field: str(reports.get(field, "") or "")
            for field in ALL_CACHE_FIELDS
        }
        if not any(cleaned.get(field) for field in REPORT_FIELDS):
            return False
        path = self._cache_path(ticker, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ticker": str(ticker),
            "date": str(date),
            "model": self.model_slug,
            "language": self.language,
            "reports": cleaned,
        }
        # Atomic write so parallel runs don't corrupt each other's cache entries.
        tmp_path = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
        self._stats["writes"] += 1
        return True

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


def build_state_overrides(
    cached_reports: Optional[Mapping[str, str]],
    base_overrides: Optional[Mapping[str, Any]] = None,
    include_research_plan: bool = True,
) -> Dict[str, Any]:
    """Merge cached reports into a state_overrides dict for graph.propagate.

    When include_research_plan=True (v3 mode with research-team skills disabled),
    also pre-populate investment_plan from cache so Bull/Bear/Research-Manager
    nodes can short-circuit the same way analysts do.
    """
    overrides: Dict[str, Any] = dict(base_overrides or {})
    if cached_reports:
        for field in REPORT_FIELDS:
            if cached_reports.get(field):
                overrides[field] = cached_reports[field]
        overrides["_use_cached_reports"] = True
        if include_research_plan:
            for field in RESEARCH_PLAN_FIELDS:
                if cached_reports.get(field):
                    overrides[field] = cached_reports[field]
            overrides["_use_cached_research_plan"] = any(
                cached_reports.get(f) for f in RESEARCH_PLAN_FIELDS
            )
    return overrides


def extract_reports_for_cache(final_state: Mapping[str, Any]) -> Dict[str, str]:
    """Pull analyst reports + research investment_plan out of final_state for caching."""
    return {field: str(final_state.get(field, "") or "") for field in ALL_CACHE_FIELDS}
