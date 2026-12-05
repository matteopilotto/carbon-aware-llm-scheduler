"""Settings read from the environment (and .env). Nothing secret has a default."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    timestral_url: str = _env("TIMESTRAL_URL").rstrip("/")
    timestral_api_key: str = _env("TIMESTRAL_API_KEY")
    timestral_model: str = _env("TIMESTRAL_MODEL", "timestral-209m")

    mistral_api_key: str = _env("MISTRAL_API_KEY")
    orchestrator_model: str = _env("MISTRAL_ORCHESTRATOR_MODEL", "mistral-large-4-0")
    subagent_model: str = _env("MISTRAL_SUBAGENT_MODEL", "mistral-small-latest")
    # The critic is the safety check, so it gets the strong model unless told otherwise.
    critic_model: str = _env("MISTRAL_CRITIC_MODEL") or _env("MISTRAL_ORCHESTRATOR_MODEL", "mistral-large-4-0")
    # USD per 1M tokens. Defaults are the list prices on docs.mistral.ai on 2026-12-05
    # (Large 4: 0.70 in / 2.10 out; Small 4: 0.15 in / 0.60 out).
    orchestrator_price_in: float = float(_env("MISTRAL_ORCHESTRATOR_PRICE_IN", "0.70"))
    orchestrator_price_out: float = float(_env("MISTRAL_ORCHESTRATOR_PRICE_OUT", "2.10"))
    subagent_price_in: float = float(_env("MISTRAL_SUBAGENT_PRICE_IN", "0.15"))
    subagent_price_out: float = float(_env("MISTRAL_SUBAGENT_PRICE_OUT", "0.60"))

    ch_host: str = _env("CLICKHOUSE_HOST")
    ch_port: int = int(_env("CLICKHOUSE_PORT", "8443"))
    ch_user: str = _env("CLICKHOUSE_USER", "default")
    ch_password: str = _env("CLICKHOUSE_PASSWORD")
    ch_secure: bool = _env("CLICKHOUSE_SECURE", "true").lower() == "true"
    ch_database: str = _env("CLICKHOUSE_DATABASE", "carbonsched")

    drafter_model: str = _env("MISTRAL_DRAFTER_MODEL") or _env("MISTRAL_SUBAGENT_MODEL", "mistral-small-latest")
    judge_model: str = _env("MISTRAL_JUDGE_MODEL") or _env("MISTRAL_ORCHESTRATOR_MODEL", "mistral-large-4-0")

    langfuse_public_key: str = _env("LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = _env("LANGFUSE_SECRET_KEY")

    local_dir: Path = ROOT / ".local"
    cache_dir: Path = ROOT / ".cache"


settings = Settings()

# Forecast setup shared by live runs and backtests.
HORIZON_H = 72
CONTEXT_H = 1024
QUANTILES = [0.1, 0.5, 0.9]
METRICS = ("price_eur_mwh", "carbon_g_kwh")
