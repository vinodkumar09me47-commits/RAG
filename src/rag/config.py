from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    openai_api_key: SecretStr
    openai_model: str = "gpt-4.1-mini"
    answer_language: Literal["auto", "ta", "en"] = "auto"
    embedding_model: str = "text-embedding-3-small"
    database_url: str
    api_keys: dict[str, str] = Field(default_factory=dict)
    max_file_bytes: int = 10_000_000
    max_chunks: int = 2000


@lru_cache
def settings() -> Settings:
    return Settings()
