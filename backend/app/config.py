from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings from environment variables (and a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required, no default.
    gemini_api_key: SecretStr = Field(min_length=1)
    gemini_model: str = Field(min_length=1)
    daily_token_budget: int = Field(gt=0)

    # Defaults.
    database_url: str = "sqlite:///./portfolio_agent.db"
    rate_limit_per_min: int = 60
    max_tool_calls: int = 3
    max_chunks: int = 4

    # Optional.
    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    langsmith_api_key: SecretStr | None = None


def load_settings() -> Settings:
    """Load settings, or raise RuntimeError naming every missing or invalid variable."""
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        names = sorted({str(err["loc"][0]).upper() for err in exc.errors() if err["loc"]})
        raise RuntimeError(
            "Invalid or missing environment variables: " + ", ".join(names)
        ) from None
