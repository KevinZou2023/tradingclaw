import os

_TRADINGAGENTS_HOME = os.path.join(os.path.expanduser("~"), ".tradingagents")

DEFAULT_CONFIG = {
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", os.path.join(_TRADINGAGENTS_HOME, "logs")),
    "data_cache_dir": os.getenv("TRADINGAGENTS_CACHE_DIR", os.path.join(_TRADINGAGENTS_HOME, "cache")),
    # LLM settings
    "llm_provider": "openrouter",
    "deep_think_llm": "qwen/qwen-turbo",
    "quick_think_llm": "qwen/qwen-turbo",
    "backend_url": "https://openrouter.ai/api/v1",
    # Provider-specific thinking configuration
    "google_thinking_level": None,      # "high", "minimal", etc.
    "openai_reasoning_effort": None,    # "medium", "high", "low"
    "anthropic_effort": None,           # "high", "medium", "low"
    # Output language for analyst reports and final decision
    # Internal agent debate stays in English for reasoning quality
    "output_language": "English",
    # Debate and discussion settings
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    # Research Team evolution settings
    "research_evolution_enabled": False,         # master switch: create the SkillBank at all
    "research_team_skills_enabled": True,        # v2 default: research team reads skillbank (v3 should set False)
    "trading_team_skills_enabled": False,        # v3 default: trading team reads skillbank (enable for v3 runs)
    "research_skillbank_path": None,
    "research_skill_retrieval_k": 3,
    "research_skill_probation_min_hits": 5,
    "research_skill_min_success_rate": 0.35,
    "research_skill_regime_decay_factor": 0.97,
    "research_general_skills_enabled": True,
    "research_general_skills_path": None,
    "research_distillation_temperature": 0.2,
    "research_horizon_weights": {"1d": 0.1, "5d": 0.4, "20d": 0.5},
    "research_adoption_aligned_weight": 1.0,
    "research_adoption_opposed_weight": 0.3,
    "research_adoption_hold_weight": 0.5,
    "research_hold_band": 0.002,
    "research_high_score_threshold": 0.002,
    "research_low_score_threshold": -0.002,
    "research_volatility_threshold": 0.01,
    # Batch (validation-epoch) distillation
    "research_batch_flush_every": 0,           # 0 = flush only at end; >0 = periodic
    "research_batch_min_samples": 3,           # min trades per (role, regime) to distill
    "research_batch_exemplar_count": 3,        # exemplars per distillation call
    # Analyst output cache — short-circuits the 4 analysts when (ticker, date, model) is cached
    "analyst_cache_enabled": True,
    "analyst_cache_dir": os.path.join(_TRADINGAGENTS_HOME, "analyst_cache"),
    # Data vendor configuration
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": "yfinance",       # Options: alpha_vantage, yfinance
        "technical_indicators": "yfinance",  # Options: alpha_vantage, yfinance
        "fundamental_data": "yfinance",      # Options: alpha_vantage, yfinance
        "news_data": "yfinance",             # Options: alpha_vantage, yfinance
    },
    # Tool-level configuration (takes precedence over category-level)
    "tool_vendors": {
        # Example: "get_stock_data": "alpha_vantage",  # Override category default
    },
}
