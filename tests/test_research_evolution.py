import tempfile
import unittest
from pathlib import Path

from tradingagents.evolution.market_tags import compute_market_snapshot
from tradingagents.evolution.performance import (
    build_technical_baseline_rows,
    classify_role_performance,
    compute_asset_returns,
    compute_research_role_scores,
    compute_trading_role_scores,
    normalize_horizon_weights,
    summarize_portfolio_metrics,
    summarize_technical_baselines,
    weighted_asset_return,
)
from tradingagents.evolution.research_team import (
    ALL_ROLES,
    RESEARCH_ROLES,
    TRADING_ROLES,
    ResearchTeamEvolution,
    extract_retrieved_skill_ids,
    extract_role_outputs,
)
from tradingagents.evolution.skillbank import ResearchSkillBank


class ResearchEvolutionPerformanceTests(unittest.TestCase):
    def test_multi_horizon_returns_and_weight_normalization(self):
        rows = [
            {"date": "2024-01-01", "close": 100.0},
            {"date": "2024-01-02", "close": 102.0},
            {"date": "2024-01-03", "close": 104.0},
            {"date": "2024-01-04", "close": 105.0},
            {"date": "2024-01-05", "close": 110.0},
            {"date": "2024-01-08", "close": 120.0},
        ]

        result = compute_asset_returns(rows, "2024-01-01", horizons=[1, 5, 20], holding_period_days=5)

        self.assertAlmostEqual(result["asset_return_1d"], 0.02)
        self.assertAlmostEqual(result["asset_return_5d"], 0.20)
        self.assertIsNone(result["asset_return_20d"])
        weights = normalize_horizon_weights(result["asset_returns"], {"1d": 0.1, "5d": 0.4, "20d": 0.5})
        self.assertAlmostEqual(weights["1d"], 0.2)
        self.assertAlmostEqual(weights["5d"], 0.8)
        self.assertAlmostEqual(
            weighted_asset_return(result["asset_returns"], {"1d": 0.1, "5d": 0.4, "20d": 0.5}),
            0.164,
        )

    def test_role_scores_include_adoption_weight(self):
        scores = compute_research_role_scores(0.10, "BUY")
        self.assertAlmostEqual(scores["bull"]["score"], 0.10)
        self.assertAlmostEqual(scores["bear"]["score"], -0.03)
        self.assertAlmostEqual(scores["research_manager"]["score"], 0.10)

        hold_scores = compute_research_role_scores(0.03, "HOLD", hold_band=0.002)
        self.assertAlmostEqual(hold_scores["bull"]["score"], 0.015)
        self.assertAlmostEqual(hold_scores["bear"]["score"], -0.015)
        self.assertAlmostEqual(hold_scores["research_manager"]["score"], -0.028)

    def test_classifies_positive_reflection_and_conditional(self):
        self.assertEqual(classify_role_performance([0.003]), "positive")
        self.assertEqual(classify_role_performance([-0.004]), "reflection")
        self.assertEqual(classify_role_performance([0.03, -0.03, 0.03]), "conditional")
        self.assertIsNone(classify_role_performance([0.0001, -0.0001]))

    def test_portfolio_metrics_include_annualized_sharpe_and_drawdown(self):
        metrics = summarize_portfolio_metrics(
            [
                {"strategy_return": 0.10, "holding_period_return": 0.10},
                {"strategy_return": -0.05, "holding_period_return": -0.05},
                {"strategy_return": 0.02, "holding_period_return": 0.02},
            ],
            holding_period_days=5,
        )

        self.assertAlmostEqual(metrics["cumulative_strategy_return"], 0.0659)
        self.assertIsNotNone(metrics["annualized_return"])
        self.assertIsNotNone(metrics["sharpe_ratio"])
        self.assertLess(metrics["max_drawdown"], 0)
        self.assertAlmostEqual(metrics["max_drawdown_abs"], 0.05)

    def test_technical_baseline_rows_and_metrics(self):
        rows = []
        for idx in range(70):
            close = 100.0 + idx
            rows.append(
                {
                    "date": f"2024-03-{idx + 1:02d}",
                    "open": close - 0.5,
                    "high": close + 1.0,
                    "low": close - 1.0,
                    "close": close,
                    "volume": 1000,
                }
            )
        trade_dates = [row["date"] for row in rows[50:55]]

        baseline_rows = build_technical_baseline_rows(rows, trade_dates, holding_period_days=5)
        metrics = summarize_technical_baselines(baseline_rows, holding_period_days=5)

        self.assertEqual(len(baseline_rows), len(trade_dates) * 5)
        self.assertIn("buy_and_hold", metrics)
        self.assertIn("macd", metrics)
        self.assertIn("kdj_rsi", metrics)
        self.assertIn("zmr", metrics)
        self.assertIn("sma", metrics)
        self.assertGreater(metrics["buy_and_hold"]["cumulative_strategy_return"], 0)


class ResearchEvolutionMarketTagTests(unittest.TestCase):
    def test_market_snapshot_tags_trend_and_volatility(self):
        rows = []
        close = 100.0
        for day in range(25):
            close *= 1.003
            rows.append({"date": f"2024-01-{day + 1:02d}", "close": close})

        snapshot = compute_market_snapshot("AAPL", rows, "2024-01-25")

        self.assertIn("low_vol", snapshot["market_tags"])
        self.assertIn("uptrend", snapshot["market_tags"])
        self.assertGreater(snapshot["trend_20d"], 0)


class ResearchSkillBankTests(unittest.TestCase):
    def test_role_internal_dedup_and_cross_role_coexistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(Path(tmp) / "skills.json", prefer_embedding=False)
            base = {
                "role": "bull",
                "kind": "positive",
                "name": "RSI continuation",
                "principle": "Stay bullish when RSI remains elevated in a strong trend.",
                "when_to_apply": "Use in low volatility uptrends.",
                "market_tags": ["low_vol", "uptrend"],
                "evidence": {},
                "score": 0.01,
            }
            bank.add_or_update_skill(base)
            bank.add_or_update_skill({**base, "principle": "Stay bullish when RSI is elevated in a strong trend.", "score": 0.02})
            bank.add_or_update_skill({**base, "role": "bear", "principle": "Fade elevated RSI when buyers are exhausted."})

            self.assertEqual(len(bank.skills), 2)
            self.assertEqual(len([skill for skill in bank.skills if skill["role"] == "bull"]), 1)
            self.assertEqual(len([skill for skill in bank.skills if skill["role"] == "bear"]), 1)

    def test_fallback_retrieval_and_hit_success_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(Path(tmp) / "skills.json", prefer_embedding=True)
            skill = bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "RSI trend confirmation",
                    "principle": "Use relative strength index confirmation before staying bullish.",
                    "when_to_apply": "When the market is in an uptrend.",
                    "market_tags": ["uptrend"],
                    "evidence": {},
                    "score": 0.01,
                }
            )

            results = bank.retrieve("bull", "RSI is overbought but trend is strong", market_tags=["uptrend"], k=1)
            self.assertEqual(results[0]["id"], skill["id"])

            bank.record_skill_results({"bull": [skill["id"]]}, {"bull": 0.01})
            self.assertEqual(bank.skills[0]["hit_count"], 1)
            self.assertEqual(bank.skills[0]["success_count"], 1)

    def test_per_regime_buckets_isolate_hit_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                probation_min_hits=3,
                min_success_rate=0.5,
            )
            skill = bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "trend follow",
                    "principle": "Ride the uptrend.",
                    "when_to_apply": "Any uptrend.",
                    "market_tags": ["low_vol", "uptrend"],
                    "evidence": {},
                    "score": 0.01,
                }
            )

            # 4 hits in uptrend, all succeed.
            for _ in range(4):
                bank.record_skill_results(
                    {"bull": [skill["id"]]},
                    {"bull": 0.01},
                    market_tags=["low_vol", "uptrend"],
                )
            # 4 hits in sideways, all fail.
            for _ in range(4):
                bank.record_skill_results(
                    {"bull": [skill["id"]]},
                    {"bull": -0.01},
                    market_tags=["low_vol", "sideways"],
                )

            # Still retrievable in uptrend (4/4 success).
            uptrend_ids = {
                s["id"]
                for s in bank.retrieve(
                    "bull", "uptrend momentum", market_tags=["low_vol", "uptrend"], k=5
                )
            }
            self.assertIn(skill["id"], uptrend_ids)

            # Dropped in sideways (0/4 success, past probation_min_hits=3).
            sideways_ids = {
                s["id"]
                for s in bank.retrieve(
                    "bull", "uptrend momentum", market_tags=["low_vol", "sideways"], k=5
                )
            }
            self.assertNotIn(skill["id"], sideways_ids)

    def test_decay_re_probations_stale_skill(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                probation_min_hits=3,
                min_success_rate=0.5,
                regime_decay_factor=0.5,  # aggressive for test
            )
            skill = bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "trend follow",
                    "principle": "Ride the uptrend.",
                    "when_to_apply": "Any uptrend.",
                    "market_tags": ["low_vol", "uptrend"],
                    "evidence": {},
                    "score": 0.01,
                }
            )
            # Saturate uptrend bucket with failures.
            for _ in range(4):
                bank.record_skill_results(
                    {"bull": [skill["id"]]},
                    {"bull": -0.01},
                    market_tags=["low_vol", "uptrend"],
                )
            self.assertNotIn(
                skill["id"],
                {
                    s["id"]
                    for s in bank.retrieve(
                        "bull", "uptrend", market_tags=["low_vol", "uptrend"], k=5
                    )
                },
            )
            # Advance trade_index in a different regime so the uptrend bucket decays.
            for _ in range(10):
                bank.record_skill_results(
                    {"bull": []}, {"bull": 0.0}, market_tags=["mid_vol", "sideways"]
                )
            # Effective hits in uptrend: 4 * 0.5^10 ≈ 0.004 → back in probation → eligible.
            self.assertIn(
                skill["id"],
                {
                    s["id"]
                    for s in bank.retrieve(
                        "bull", "uptrend", market_tags=["low_vol", "uptrend"], k=5
                    )
                },
            )

    def test_general_skills_seed_and_always_retrieve(self):
        from tradingagents.evolution.skillbank import DEFAULT_GENERAL_SKILLS_PATH

        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                general_skills_path=DEFAULT_GENERAL_SKILLS_PATH,
            )
            # All seeded general skills should be present and frozen.
            general_bull = [
                s for s in bank.skills if s["role"] == "bull" and s["kind"] == "general"
            ]
            general_bear = [
                s for s in bank.skills if s["role"] == "bear" and s["kind"] == "general"
            ]
            general_mgr = [
                s
                for s in bank.skills
                if s["role"] == "research_manager" and s["kind"] == "general"
            ]
            self.assertEqual(len(general_bull), 5)
            self.assertEqual(len(general_bear), 5)
            self.assertEqual(len(general_mgr), 6)
            for s in general_bull + general_bear + general_mgr:
                self.assertTrue(s.get("frozen"))
                self.assertTrue(s.get("source"))

            # Retrieve should include all general skills even with no specific skills.
            retrieved = bank.retrieve(
                "bull", "anything", market_tags=["low_vol", "uptrend"], k=3
            )
            general_ids = {s["id"] for s in general_bull}
            self.assertTrue(general_ids.issubset({s["id"] for s in retrieved}))

    def test_general_skills_bypass_eligibility(self):
        from tradingagents.evolution.skillbank import DEFAULT_GENERAL_SKILLS_PATH

        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                probation_min_hits=1,
                min_success_rate=0.9,  # extremely strict
                general_skills_path=DEFAULT_GENERAL_SKILLS_PATH,
            )
            # Simulate many failures on every general bull skill.
            bull_general_ids = [
                s["id"] for s in bank.skills if s["role"] == "bull" and s["kind"] == "general"
            ]
            for _ in range(10):
                bank.record_skill_results(
                    {"bull": bull_general_ids},
                    {"bull": -0.05},
                    market_tags=["low_vol", "uptrend"],
                )
            # They should still be retrieved — frozen bypasses the gate.
            retrieved = bank.retrieve("bull", "any", market_tags=["low_vol", "uptrend"], k=1)
            retrieved_ids = {s["id"] for s in retrieved}
            for gid in bull_general_ids:
                self.assertIn(gid, retrieved_ids)

    def test_general_skills_not_merged_by_distillation(self):
        from tradingagents.evolution.skillbank import DEFAULT_GENERAL_SKILLS_PATH

        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                general_skills_path=DEFAULT_GENERAL_SKILLS_PATH,
            )
            # A distilled skill with kind=positive should never merge into a frozen general.
            frozen_ids_before = {s["id"] for s in bank.skills if s.get("frozen")}
            bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "Margin of safety",  # identical to general-bull-B1
                    "principle": "Only buy below intrinsic value.",
                    "when_to_apply": "always",
                    "market_tags": [],
                    "evidence": {},
                    "score": 0.01,
                }
            )
            frozen_ids_after = {s["id"] for s in bank.skills if s.get("frozen")}
            # Frozen set unchanged — no merge happened.
            self.assertEqual(frozen_ids_before, frozen_ids_after)
            # The new distilled skill was added as a separate entry.
            new_skills = [
                s
                for s in bank.skills
                if s.get("kind") == "positive" and s.get("role") == "bull"
            ]
            self.assertEqual(len(new_skills), 1)

    def test_merge_preserves_original_market_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json", prefer_embedding=False
            )
            original = bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "trend follow",
                    "principle": "Ride the uptrend with confidence.",
                    "when_to_apply": "Any uptrend.",
                    "market_tags": ["low_vol", "uptrend"],
                    "evidence": {},
                    "score": 0.01,
                }
            )
            self.assertEqual(original["market_tags"], ["low_vol", "uptrend"])

            bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "trend follow",
                    "principle": "Ride the uptrend with confidence.",
                    "when_to_apply": "Any uptrend.",
                    "market_tags": ["mid_vol", "sideways"],
                    "evidence": {},
                    "score": 0.02,
                }
            )
            self.assertEqual(len(bank.skills), 1)
            # Tags stayed at the original regime; no union contamination.
            self.assertEqual(bank.skills[0]["market_tags"], ["low_vol", "uptrend"])

    def test_probation_and_success_rate_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                probation_min_hits=3,
                min_success_rate=0.5,
            )
            good = bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "positive",
                    "name": "good",
                    "principle": "Follow momentum.",
                    "when_to_apply": "Uptrends.",
                    "market_tags": ["uptrend"],
                    "evidence": {},
                    "score": 0.01,
                }
            )
            bad = bank.add_or_update_skill(
                {
                    "role": "bull",
                    "kind": "conditional",
                    "name": "bad",
                    "principle": "Fade momentum.",
                    "when_to_apply": "Uptrends.",
                    "market_tags": ["uptrend"],
                    "evidence": {},
                    "score": -0.01,
                }
            )

            # Both skills still in probation — both eligible.
            ids = {s["id"] for s in bank.retrieve("bull", "uptrend momentum", k=5)}
            self.assertIn(good["id"], ids)
            self.assertIn(bad["id"], ids)

            # Record 4 hits each; good succeeds all, bad never.
            for _ in range(4):
                bank.record_skill_results(
                    {"bull": [good["id"]]}, {"bull": 0.01}
                )
                bank.record_skill_results(
                    {"bull": [bad["id"]]}, {"bull": -0.01}
                )

            self.assertEqual(bank.skills[0]["hit_count"], 4)
            ids = {s["id"] for s in bank.retrieve("bull", "uptrend momentum", k=5)}
            self.assertIn(good["id"], ids)
            self.assertNotIn(bad["id"], ids)


class V3TradingRoleTests(unittest.TestCase):
    def test_all_8_roles_defined(self):
        self.assertEqual(RESEARCH_ROLES, ("bull", "bear", "research_manager"))
        self.assertEqual(
            TRADING_ROLES,
            ("trader", "aggressive", "neutral", "conservative", "portfolio_manager"),
        )
        self.assertEqual(len(ALL_ROLES), 8)

    def test_role_labels_cover_all_8_roles(self):
        from tradingagents.evolution.skillbank import ROLE_LABELS
        for role in ALL_ROLES:
            self.assertIn(role, ROLE_LABELS)

    def test_compute_trading_role_scores_bull_market(self):
        # Strategy gained 5%, market weighted return +5%, final signal BUY
        scores = compute_trading_role_scores(
            strategy_return=0.05,
            weighted_return=0.05,
            final_signal="BUY",
            hold_band=0.002,
        )
        # Trader + PM directly scored by PnL
        self.assertAlmostEqual(scores["trader"]["score"], 0.05)
        self.assertAlmostEqual(scores["portfolio_manager"]["score"], 0.05)
        # Aggressive was right: final=BUY (upside captured) and market +5%
        self.assertGreater(scores["aggressive"]["score"], 0)
        # Conservative was wrong to push for defense
        self.assertLess(scores["conservative"]["score"], 0)
        # Neutral penalised because realized move was large
        self.assertLess(scores["neutral"]["score"], 0)

    def test_compute_trading_role_scores_bear_market(self):
        scores = compute_trading_role_scores(
            strategy_return=0.05,  # trader sold, market down, gained
            weighted_return=-0.05,
            final_signal="SELL",
            hold_band=0.002,
        )
        self.assertAlmostEqual(scores["trader"]["score"], 0.05)
        # Conservative rewarded: final=SELL (defensive) and market went down
        self.assertGreater(scores["conservative"]["score"], 0)
        # Aggressive was wrong to push upside
        self.assertLess(scores["aggressive"]["score"], 0)

    def test_compute_trading_role_scores_flat_market_favors_neutral(self):
        scores = compute_trading_role_scores(
            strategy_return=0.0,
            weighted_return=0.0005,   # smaller than default hold_band=0.002
            final_signal="HOLD",
            hold_band=0.002,
        )
        # Neutral wins when market stays in hold_band
        self.assertGreater(scores["neutral"]["score"], 0)

    def test_general_skills_seeds_all_8_role_families(self):
        from tradingagents.evolution.skillbank import DEFAULT_GENERAL_SKILLS_PATH

        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                general_skills_path=DEFAULT_GENERAL_SKILLS_PATH,
            )
            by_role = {}
            for skill in bank.skills:
                if skill.get("kind") != "general":
                    continue
                by_role.setdefault(skill["role"], []).append(skill)
            # v2 lineage: bull 5 / bear 5 / research_manager 6
            self.assertEqual(len(by_role["bull"]), 5)
            self.assertEqual(len(by_role["bear"]), 5)
            self.assertEqual(len(by_role["research_manager"]), 6)
            # v3 lineage: trader 3 / aggressive 3 / neutral 3 / conservative 3 / portfolio_manager 3
            self.assertEqual(len(by_role["trader"]), 3)
            self.assertEqual(len(by_role["aggressive"]), 3)
            self.assertEqual(len(by_role["neutral"]), 3)
            self.assertEqual(len(by_role["conservative"]), 3)
            self.assertEqual(len(by_role["portfolio_manager"]), 3)
            # 16 research + 15 trading = 31 frozen skills
            total_general = sum(len(v) for v in by_role.values())
            self.assertEqual(total_general, 31)

    def test_extract_retrieved_skill_ids_merges_research_and_trading(self):
        state = {
            "research_skill_ids": {"bull": ["sr-b1"], "bear": ["sr-r1"]},
            "trading_skill_ids": {"trader": ["st-t1"], "portfolio_manager": ["st-p1"]},
        }
        merged = extract_retrieved_skill_ids(state)
        self.assertEqual(merged["bull"], ["sr-b1"])
        self.assertEqual(merged["trader"], ["st-t1"])
        self.assertEqual(merged["research_manager"], [])
        self.assertEqual(merged["portfolio_manager"], ["st-p1"])

    def test_extract_role_outputs_covers_8_roles(self):
        state = {
            "investment_debate_state": {
                "bull_history": "Bull text",
                "bear_history": "Bear text",
                "judge_decision": "RM text",
            },
            "investment_plan": "RM plan",
            "trader_investment_plan": "Trader plan",
            "risk_debate_state": {
                "aggressive_history": "Agg text",
                "neutral_history": "Neu text",
                "conservative_history": "Con text",
                "judge_decision": "PM text",
            },
            "final_trade_decision": "Final PM text",
        }
        out = extract_role_outputs(state)
        self.assertEqual(out["bull"], "Bull text")
        self.assertEqual(out["trader"], "Trader plan")
        self.assertEqual(out["aggressive"], "Agg text")
        self.assertEqual(out["portfolio_manager"], "Final PM text")


class AnalystCacheTests(unittest.TestCase):
    def test_round_trip_hit_miss_and_partial_write(self):
        from tradingagents.evolution.analyst_cache import AnalystCache

        with tempfile.TemporaryDirectory() as tmp:
            cache = AnalystCache(cache_dir=Path(tmp), model_slug="deepseek/v3.2")
            # Miss before set
            self.assertIsNone(cache.get("AMZN", "2024-02-01"))
            # Empty reports not persisted
            wrote = cache.set("AMZN", "2024-02-01", {
                "market_report": "", "sentiment_report": "", "news_report": "", "fundamentals_report": ""
            })
            self.assertFalse(wrote)
            self.assertIsNone(cache.get("AMZN", "2024-02-01"))
            # Partial reports persist; round-trip preserves fields
            reports = {
                "market_report": "trend up",
                "sentiment_report": "bullish",
                "news_report": "earnings",
                "fundamentals_report": "strong",
            }
            wrote = cache.set("AMZN", "2024-02-01", reports)
            self.assertTrue(wrote)
            hit = cache.get("AMZN", "2024-02-01")
            self.assertIsNotNone(hit)
            self.assertEqual(hit["market_report"], "trend up")
            self.assertEqual(hit["news_report"], "earnings")
            # Different model = different cache slot
            other = AnalystCache(cache_dir=Path(tmp), model_slug="qwen/turbo")
            self.assertIsNone(other.get("AMZN", "2024-02-01"))

    def test_build_state_overrides_sets_flag_only_on_hit(self):
        from tradingagents.evolution.analyst_cache import build_state_overrides

        base = {"market_snapshot": {"market_tags": ["x"]}}
        # Miss → no flag
        miss = build_state_overrides(None, base)
        self.assertNotIn("_use_cached_reports", miss)
        self.assertIn("market_snapshot", miss)
        # Hit → flag + reports merged
        cached = {"market_report": "r1", "sentiment_report": "r2", "news_report": "r3", "fundamentals_report": "r4"}
        hit = build_state_overrides(cached, base)
        self.assertTrue(hit.get("_use_cached_reports"))
        self.assertEqual(hit["market_report"], "r1")
        self.assertIn("market_snapshot", hit)


class AnalystToolTests(unittest.TestCase):
    @staticmethod
    def _synthetic_rows(n: int = 280, start_close: float = 100.0, drift: float = 0.001, vol: float = 0.01):
        import datetime as dt
        import random

        rng = random.Random(42)
        rows = []
        close = start_close
        cal = dt.date(2022, 1, 3)
        for _ in range(n):
            shock = rng.gauss(drift, vol)
            close = max(1.0, close * (1.0 + shock))
            rows.append(
                {
                    "date": cal.isoformat(),
                    "close": close,
                    "open": close * (1.0 - rng.uniform(0.0, 0.003)),
                    "high": close * (1.0 + rng.uniform(0.001, 0.01)),
                    "low": close * (1.0 - rng.uniform(0.001, 0.01)),
                    "volume": 1_000_000 + rng.randint(-200_000, 200_000),
                }
            )
            cal = cal + dt.timedelta(days=1)
        return rows

    def test_all_registered_tools_return_finite_results(self):
        from tradingagents.evolution.analyst_tools import TOOL_REGISTRY, compute_tool_signals

        rows = self._synthetic_rows()
        mid_date = rows[-1]["date"]
        signals = compute_tool_signals(rows, mid_date)
        for name in TOOL_REGISTRY:
            self.assertIn(name, signals, f"missing tool output: {name}")
            self.assertIsNotNone(signals[name]["value"], f"non-finite value for {name}")
            self.assertTrue(signals[name]["display"].strip(), f"empty display for {name}")

    def test_tools_subset_and_missing_handled(self):
        from tradingagents.evolution.analyst_tools import compute_tool_signals

        rows = self._synthetic_rows(n=30)
        signals = compute_tool_signals(rows, rows[-1]["date"], tool_names=["rsi_14", "nonexistent_tool"])
        self.assertIn("rsi_14", signals)
        self.assertNotIn("nonexistent_tool", signals)

    def test_tool_snippet_formatting(self):
        from tradingagents.evolution.analyst_tools import compute_tool_signals, format_tool_snippet

        rows = self._synthetic_rows()
        signals = compute_tool_signals(rows, rows[-1]["date"])
        snippet = format_tool_snippet(signals, ["rsi_14", "atr_14_pct", "missing_tool"])
        self.assertIn("RSI-14", snippet)
        self.assertIn("ATR-14", snippet)
        self.assertNotIn("missing_tool", snippet)

    def test_format_prompt_context_includes_tool_facts(self):
        from tradingagents.evolution.analyst_tools import compute_tool_signals
        from tradingagents.evolution.skillbank import DEFAULT_GENERAL_SKILLS_PATH

        rows = self._synthetic_rows()
        signals = compute_tool_signals(rows, rows[-1]["date"])
        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(
                Path(tmp) / "skills.json",
                prefer_embedding=False,
                general_skills_path=DEFAULT_GENERAL_SKILLS_PATH,
            )
            text, ids = bank.format_prompt_context(
                "bear",
                "query",
                market_tags=["low_vol", "uptrend"],
                k=1,
                tool_signals=signals,
            )
            # Fear-greed inversion (general-bear-R5) has tool_calls → snippet should render facts block
            self.assertIn("Current facts:", text)
            self.assertIn("RSI-14", text)


class ResearchTeamEvolutionTests(unittest.TestCase):
    @staticmethod
    def _default_final_state():
        return {
            "investment_debate_state": {
                "bull_history": "Bull argument",
                "bear_history": "Bear argument",
                "judge_decision": "BUY",
            },
            "research_skill_ids": {},
        }

    def test_dry_run_does_not_buffer_or_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skills.json"
            bank = ResearchSkillBank(path, prefer_embedding=False)
            evolution = ResearchTeamEvolution(
                bank,
                distiller=None,
                config={},
                batch_distiller=None,
            )
            trade = {
                "trade_id": "T1",
                "bull_score": 0.01,
                "bear_score": -0.01,
                "research_manager_score": 0.005,
                "market_snapshot": {"market_tags": ["mid_vol", "uptrend"]},
            }
            evolution.process_closed_trade(trade, self._default_final_state(), dry_run=True)
            self.assertEqual(len(evolution.trade_buffer), 0)
            self.assertFalse(path.exists())

    def test_process_trade_buffers_for_batch_distillation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skills.json"
            bank = ResearchSkillBank(path, prefer_embedding=False)
            evolution = ResearchTeamEvolution(
                bank, distiller=None, config={}, batch_distiller=None
            )
            for i in range(3):
                evolution.process_closed_trade(
                    {
                        "trade_id": f"T{i}",
                        "bull_score": 0.01,
                        "bear_score": -0.01,
                        "research_manager_score": 0.005,
                        "market_snapshot": {"market_tags": ["mid_vol", "uptrend"]},
                    },
                    self._default_final_state(),
                    dry_run=False,
                )
            self.assertEqual(len(evolution.trade_buffer), 3)
            self.assertEqual(evolution.trade_buffer[0]["tag_key"], "mid_vol+uptrend")
            # No distiller configured → flushing is a no-op that clears buffer.
            events = evolution.flush_validation_epoch(force=True)
            self.assertEqual(events, [])
            self.assertEqual(len(evolution.trade_buffer), 0)

    def test_flush_differential_exemplar_selection(self):
        class FakeBatch:
            def __init__(self):
                self.calls = []

            def distill(self, **kwargs):
                self.calls.append(kwargs)
                return {
                    "role": kwargs["role"],
                    "kind": kwargs["kind"],
                    "name": f"{kwargs['role']} {kwargs['kind']} {kwargs['tag_key']}",
                    "principle": "principle",
                    "when_to_apply": "when",
                    "market_tags": [],
                    "evidence": {"batch_size": len(kwargs["exemplars"])},
                    "score": kwargs["group_stats"]["mean"],
                }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skills.json"
            bank = ResearchSkillBank(path, prefer_embedding=False)
            batch = FakeBatch()
            evolution = ResearchTeamEvolution(
                bank,
                distiller=None,
                config={
                    "research_high_score_threshold": 0.002,
                    "research_low_score_threshold": -0.002,
                    "research_volatility_threshold": 0.01,
                    "research_batch_min_samples": 3,
                    "research_batch_exemplar_count": 3,
                },
                batch_distiller=batch,
            )
            # Bull: consistent winners → should distill 'positive'.
            # Bear: consistent losers → should distill 'reflection'.
            # Manager: mixed → high variance → 'conditional'.
            bull_scores = [0.05, 0.06, 0.04]
            bear_scores = [-0.05, -0.06, -0.04]
            mgr_scores = [0.05, -0.05, 0.00]
            for i, (bs, rs, ms) in enumerate(zip(bull_scores, bear_scores, mgr_scores)):
                evolution.process_closed_trade(
                    {
                        "trade_id": f"T{i}",
                        "bull_score": bs,
                        "bear_score": rs,
                        "research_manager_score": ms,
                        "market_snapshot": {"market_tags": ["mid_vol", "uptrend"]},
                    },
                    self._default_final_state(),
                    dry_run=False,
                )
            events = evolution.flush_validation_epoch(force=True)
            kinds_by_role = {e["role"]: e.get("kind") for e in events if e.get("added")}
            self.assertEqual(kinds_by_role["bull"], "positive")
            self.assertEqual(kinds_by_role["bear"], "reflection")
            self.assertEqual(kinds_by_role["research_manager"], "conditional")
            self.assertEqual(len(evolution.trade_buffer), 0)

    def test_periodic_flush_triggers_mid_run(self):
        class CountingBatch:
            def __init__(self):
                self.calls = 0

            def distill(self, **kwargs):
                self.calls += 1
                return None  # skip skill addition; we just count triggers

        with tempfile.TemporaryDirectory() as tmp:
            bank = ResearchSkillBank(Path(tmp) / "skills.json", prefer_embedding=False)
            batch = CountingBatch()
            evolution = ResearchTeamEvolution(
                bank,
                distiller=None,
                config={
                    "research_batch_flush_every": 3,
                    "research_batch_min_samples": 3,
                    "research_batch_exemplar_count": 3,
                    "research_high_score_threshold": 0.002,
                    "research_low_score_threshold": -0.002,
                    "research_volatility_threshold": 0.01,
                },
                batch_distiller=batch,
            )
            for i in range(6):
                evolution.process_closed_trade(
                    {
                        "trade_id": f"T{i}",
                        "bull_score": 0.05,
                        "bear_score": -0.05,
                        "research_manager_score": 0.05,
                        "market_snapshot": {"market_tags": ["mid_vol", "uptrend"]},
                    },
                    self._default_final_state(),
                    dry_run=False,
                )
            # Two periodic flushes (after trades 3 and 6) × 3 roles each = 6 distill calls.
            self.assertEqual(batch.calls, 6)
            self.assertEqual(len(evolution.trade_buffer), 0)


if __name__ == "__main__":
    unittest.main()
