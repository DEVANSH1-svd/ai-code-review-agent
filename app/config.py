from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    github_webhook_secret: SecretStr
    github_token: SecretStr
    allowed_repo: str  # "owner/name"
    google_api_key: SecretStr = SecretStr("")
    llm_model: str = "gemini-3.5-flash-lite"
    admin_token: SecretStr = SecretStr("")
    postgres_password: SecretStr = SecretStr("")


@lru_cache
def get_settings() -> Settings:
    return Settings()