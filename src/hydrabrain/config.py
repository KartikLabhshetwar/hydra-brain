"""Central configuration for HydraDB, SelfGraph, and LLM providers."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "herb"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def _default_hydra_token() -> str:
    env_tok = os.getenv("SELFGRAPH_AUTH") or os.getenv("HYDRADB_TOKEN")
    if env_tok:
        return env_tok.strip()
    for name in ("client-token", "auth-token"):
        token_file = ROOT_DIR / ".hydradb" / name
        try:
            if token_file.exists():
                return token_file.read_text().strip()
        except PermissionError:
            continue
    return "local-development-token-32-bytes"


class Settings(BaseModel):
    hydradb_uri: str = Field(
        default_factory=lambda: os.getenv("SELFGRAPH_URI", "bolt://127.0.0.1:7687")
    )
    hydradb_user: str = Field(default_factory=lambda: os.getenv("HYDRADB_USER", "neo4j"))
    hydradb_token: str = Field(default_factory=_default_hydra_token)
    llm_provider: str = Field(
        default_factory=lambda: (
            os.getenv("LLM_PROVIDER")
            or os.getenv("HYDRABRAIN_LLM_PROVIDER")
            or os.getenv("HERB_LLM_PROVIDER")
            or "auto"
        )
    )
    llm_model: str = Field(
        default_factory=lambda: (
            os.getenv("LLM_MODEL")
            or os.getenv("HYDRABRAIN_LLM_MODEL")
            or os.getenv("HERB_LLM_MODEL")
            or "gpt-4o-mini"
        )
    )
    llm_base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    data_dir: Path = DATA_DIR
    outputs_dir: Path = OUTPUTS_DIR


def get_settings() -> Settings:
    return Settings()
