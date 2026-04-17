import tempfile
import unittest
from pathlib import Path

from tradingagents.evolution.market_tags import compute_market_snapshot
from tradingagents.evolution.performance import (
    build_technical_baseline_rows,
    classify_role_performance,
    compute_asset_returns,
    compute_research_role_scores,
    normalize_horizon_weights,
    summarize_portfolio_metrics,
    summarize_technical_baselines,
    weighted_asset_return,
)
from tradingagents.evolution.research_team import ResearchTeamEvolution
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


class ResearchTeamEvolutionTests(unittest.TestCase):
    def test_dry_run_does_not_distill_or_write_skillbank(self):
        class FailingDistiller:
            def distill(self, **kwargs):
                raise AssertionError("dry-run should not call distill")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skills.json"
            bank = ResearchSkillBank(path, prefer_embedding=False)
            evolution = ResearchTeamEvolution(
                bank,
                FailingDistiller(),
                {
                    "research_high_score_threshold": 0.002,
                    "research_low_score_threshold": -0.002,
                    "research_volatility_threshold": 0.01,
                },
            )
            trade = {
                "bull_score": 0.01,
                "bear_score": -0.01,
                "research_manager_score": 0.005,
            }
            final_state = {
                "investment_debate_state": {
                    "bull_history": "Bull argument",
                    "bear_history": "Bear argument",
                    "judge_decision": "BUY",
                },
                "research_skill_ids": {},
            }

            classifications = evolution.process_closed_trade(trade, final_state, dry_run=True)

            self.assertEqual(classifications["bull"], "positive")
            self.assertFalse(path.exists())

    def test_fake_distiller_adds_positive_reflection_and_conditional_skills(self):
        class FakeDistiller:
            def __init__(self):
                self.kinds = []

            def distill(self, **kwargs):
                self.kinds.append(kwargs["kind"])
                return {
                    "role": kwargs["role"],
                    "kind": kwargs["kind"],
                    "name": f"{kwargs['role']} {kwargs['kind']}",
                    "principle": f"Principle for {kwargs['kind']}",
                    "when_to_apply": "When the matching market condition appears.",
                    "market_tags": kwargs["market_snapshot"].get("market_tags", []),
                    "evidence": {},
                    "score": kwargs["role_score"],
                }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "skills.json"
            bank = ResearchSkillBank(path, prefer_embedding=False)
            distiller = FakeDistiller()
            evolution = ResearchTeamEvolution(
                bank,
                distiller,
                {
                    "research_high_score_threshold": 0.002,
                    "research_low_score_threshold": -0.002,
                    "research_volatility_threshold": 0.01,
                },
            )
            final_state = {
                "investment_debate_state": {
                    "bull_history": "Bull argument",
                    "bear_history": "Bear argument",
                    "judge_decision": "BUY",
                },
                "research_skill_ids": {},
            }

            for score in (0.03, -0.03, 0.03):
                evolution.process_closed_trade(
                    {
                        "trade_id": f"T{score}",
                        "bull_score": score,
                        "bear_score": -0.01,
                        "research_manager_score": 0.005,
                        "market_snapshot": {"market_tags": ["mid_vol", "uptrend"]},
                    },
                    final_state,
                    dry_run=False,
                )

            self.assertIn("positive", distiller.kinds)
            self.assertIn("reflection", distiller.kinds)
            self.assertIn("conditional", distiller.kinds)
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
