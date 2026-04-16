import os
from pathlib import Path

import yfinance as yf


def configure_yfinance_proxy() -> str | None:
    """Apply yfinance network/cache settings from the environment."""
    cache_dir = Path(
        os.getenv(
            "YFINANCE_CACHE_DIR",
            Path.cwd() / ".yfinance_cache",
        )
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache_dir))

    proxy = (
        os.getenv("YFINANCE_PROXY")
    )
    if proxy:
        yf.config.network.proxy = {
            "http": proxy,
            "https": proxy,
        }
    return proxy
