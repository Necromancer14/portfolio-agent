from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings from environment variables (and a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required, no default.
    gemini_api_key: SecretStr = Field(min_length=1)
    gemini_model: str = Field(min_length=1)
    gemini_embed_model: str = Field(min_length=1)  # query embeddings run on the server
    daily_token_budget: int = Field(gt=0)
    # Private names the input guard refuses (comma-separated, Module 9). Never committed,
    # never printed; required so the guard cannot be off by accident.
    blocklist: SecretStr = Field(min_length=1)

    # Defaults.
    database_url: str = "sqlite:///./portfolio_agent.db"
    index_path: str = "content/index.sqlite"  # relative to the working dir (backend/)
    saved_answers_path: str = "content/saved_answers.json"  # relative to the working dir
    agents_path: str | None = None  # None: app/agents.yaml shipped with the package
    checkpoint_path: str = "checkpoints.db"  # graph checkpoints (SQLite), relative to cwd
    rate_limit_per_min: int = 60
    session_turn_limit: int = 30
    # Header carrying the client IP. Production (Render behind Cloudflare): cf-connecting-ip.
    # Empty means the socket peer, which a forged X-Forwarded-For sets on Render: local only.
    # Set but missing on a request: one shared "unknown" bucket, never the peer.
    client_ip_header: str = ""
    trace_daily_cap: int = Field(default=100, ge=0)  # traced /chat turns per UTC day
    max_tool_calls: int = 3
    max_chunks: int = 4

    # Optional.
    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str | None = None


def load_settings() -> Settings:
    """Load settings, or raise RuntimeError naming every missing or invalid variable."""
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        names = sorted({str(err["loc"][0]).upper() for err in exc.errors() if err["loc"]})
        raise RuntimeError(
            "Invalid or missing environment variables: " + ", ".join(names)
        ) from None


class CorsSettings(BaseSettings):
    """CORS settings. Separate from Settings: the middleware is built before startup
    validation runs, and this has no required keys."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    allowed_origins: str = "http://localhost:3000"  # comma-separated

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


class BlocklistSettings(BaseSettings):
    """Terms that must never enter the index. Separate from Settings: only indexing needs it,
    and it must not be required for app startup. Held as a secret so it never shows in a repr."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    blocklist: SecretStr = SecretStr("")  # comma-separated


class IndexSettings(BaseSettings):
    """Settings for building the index. Required only for indexing, never for app startup."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: SecretStr = Field(min_length=1)
    gemini_embed_model: str = Field(min_length=1)


def load_index_settings() -> IndexSettings:
    """Load indexing settings, or raise RuntimeError naming every missing variable."""
    try:
        return IndexSettings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        names = sorted({str(err["loc"][0]).upper() for err in exc.errors() if err["loc"]})
        raise RuntimeError(
            "Missing or invalid environment variables for indexing: " + ", ".join(names)
        ) from None
