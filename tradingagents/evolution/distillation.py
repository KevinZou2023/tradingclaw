"""LLM-based skill distillation for research team trades."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from tradingagents.llm_clients import create_llm_client


def create_distillation_llms(config: Mapping[str, Any]) -> tuple[Any, Any | None, bool]:
    """Create primary low-temperature and fallback distillation LLMs."""
    provider = config.get("llm_provider", "openai")
    model = config.get("quick_think_llm")
    base_url = config.get("backend_url")
    temperature = config.get("research_distillation_temperature", 0.2)

    primary = None
    fallback = None
    temperature_supported = True

    llm_kwargs = {"temperature": temperature}
    if config.get("llm_timeout") is not None:
        llm_kwargs["timeout"] = config["llm_timeout"]
    if config.get("llm_max_retries") is not None:
        llm_kwargs["max_retries"] = config["llm_max_retries"]
    for key in (
        "google_thinking_level",
        "openai_reasoning_effort",
        "anthropic_effort",
    ):
        if config.get(key):
            mapped = {
                "google_thinking_level": "thinking_level",
                "openai_reasoning_effort": "reasoning_effort",
                "anthropic_effort": "effort",
            }[key]
            llm_kwargs[mapped] = config[key]

    try:
        primary = create_llm_client(
            provider=provider,
            model=model,
            base_url=base_url,
            **llm_kwargs,
        ).get_llm()
    except Exception:
        temperature_supported = False

    try:
        fallback_kwargs = dict(llm_kwargs)
        fallback_kwargs.pop("temperature", None)
        fallback = create_llm_client(
            provider=provider,
            model=model,
            base_url=base_url,
            **fallback_kwargs,
        ).get_llm()
    except Exception:
        fallback = None

    if primary is None and fallback is not None:
        primary = fallback

    return primary, fallback, temperature_supported


class SkillDistiller:
    """Distill one structured skill from a role's trade outcome."""

    def __init__(
        self,
        llm: Any,
        fallback_llm: Any | None = None,
        rejected_dir: str | Path | None = None,
    ):
        self.llm = llm
        self.fallback_llm = fallback_llm
        self.rejected_dir = Path(rejected_dir) if rejected_dir else None
        self.fallback_used = False

    def distill(
        self,
        role: str,
        kind: str,
        trade_record: Mapping[str, Any],
        role_output: str,
        market_snapshot: Mapping[str, Any],
        role_score: float,
        existing_skill_context: str = "",
    ) -> Optional[Dict[str, Any]]:
        if self.llm is None:
            return None

        prompt = self._build_prompt(
            role=role,
            kind=kind,
            trade_record=trade_record,
            role_output=role_output,
            market_snapshot=market_snapshot,
            role_score=role_score,
            existing_skill_context=existing_skill_context,
        )

        try:
            raw = self._invoke(prompt)
        except Exception as exc:
            self._write_rejected(role, kind, trade_record, "", str(exc))
            return None
        if raw is None:
            return None

        try:
            parsed = self._parse_json(raw)
        except Exception as exc:
            self._write_rejected(role, kind, trade_record, raw, str(exc))
            return None

        return self._normalize_skill(
            parsed,
            role=role,
            kind=kind,
            trade_record=trade_record,
            role_output=role_output,
            market_snapshot=market_snapshot,
            role_score=role_score,
        )

    def _invoke(self, prompt: str) -> Optional[str]:
        messages = [
            (
                "system",
                "You distill trading research trajectories into concise reusable skills. "
                "Return strict JSON only, with no markdown.",
            ),
            ("human", prompt),
        ]
        try:
            return str(self.llm.invoke(messages).content)
        except Exception:
            if self.fallback_llm is None or self.fallback_llm is self.llm:
                raise
            self.fallback_used = True
            return str(self.fallback_llm.invoke(messages).content)

    def _build_prompt(
        self,
        role: str,
        kind: str,
        trade_record: Mapping[str, Any],
        role_output: str,
        market_snapshot: Mapping[str, Any],
        role_score: float,
        existing_skill_context: str,
    ) -> str:
        kind_instruction = {
            "positive": (
                "Extract a positive reusable skill: explain what worked, why it worked, "
                "and when the same role should reuse it."
            ),
            "reflection": (
                "Extract a reflection skill: identify the flawed assumption or missing check, "
                "what should have been done, and when to avoid this mistake."
            ),
            "conditional": (
                "Extract a conditional skill: describe the market conditions where this role's "
                "reasoning is reliable versus unreliable."
            ),
        }[kind]

        return f"""
Role: {role}
Skill kind: {kind}
Instruction: {kind_instruction}

Trade:
{json.dumps(dict(trade_record), ensure_ascii=False, default=str)}

Market snapshot:
{json.dumps(dict(market_snapshot), ensure_ascii=False, default=str)}

Role score: {role_score}

Role output:
{role_output}

Existing related skills:
{existing_skill_context}

Return exactly this JSON object:
{{
  "name": "short skill title",
  "principle": "one concise actionable principle",
  "when_to_apply": "specific market or debate conditions where this skill applies"
}}
"""

    def _parse_json(self, raw: str) -> Dict[str, Any]:
        stripped = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL)
        if fence:
            stripped = fence.group(1).strip()
        return json.loads(stripped)

    def _normalize_skill(
        self,
        parsed: Mapping[str, Any],
        role: str,
        kind: str,
        trade_record: Mapping[str, Any],
        role_output: str,
        market_snapshot: Mapping[str, Any],
        role_score: float,
    ) -> Dict[str, Any]:
        for key in ("name", "principle", "when_to_apply"):
            if not str(parsed.get(key, "")).strip():
                raise ValueError(f"Distilled skill missing {key}")

        role_excerpt = " ".join(str(role_output).split())[:700]
        asset_returns = {
            "1d": trade_record.get("asset_return_1d"),
            "5d": trade_record.get("asset_return_5d"),
            "20d": trade_record.get("asset_return_20d"),
        }
        evidence = {
            "source_trade_id": trade_record.get("trade_id"),
            "market_snapshot": dict(market_snapshot),
            "role_output_excerpt": role_excerpt,
            "asset_returns": asset_returns,
            "weighted_asset_return": trade_record.get("weighted_asset_return"),
            "role_score": role_score,
        }

        return {
            "role": role,
            "kind": kind,
            "name": str(parsed["name"]).strip(),
            "principle": str(parsed["principle"]).strip(),
            "when_to_apply": str(parsed["when_to_apply"]).strip(),
            "market_tags": list(market_snapshot.get("market_tags", [])),
            "evidence": evidence,
            "score": role_score,
        }

    def _write_rejected(
        self,
        role: str,
        kind: str,
        trade_record: Mapping[str, Any],
        raw: str,
        error: str,
    ) -> None:
        if self.rejected_dir is None:
            return
        self.rejected_dir.mkdir(parents=True, exist_ok=True)
        trade_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(trade_record.get("trade_id", "unknown")))
        path = self.rejected_dir / f"{trade_id}_{role}_{kind}.json"
        payload = {
            "trade_id": trade_record.get("trade_id"),
            "role": role,
            "kind": kind,
            "error": error,
            "raw": raw,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
