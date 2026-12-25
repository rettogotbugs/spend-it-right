from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "SPEND IT RIGHT API"
    app_version: str = "0.1.0"
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    llm_provider: str = "none"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_base_url: str = ""
    gemini_api_key: str = ""
    anthropic_api_key: str = ""
    youtube_api_key: str = ""

    data_dir: Path = Path(__file__).resolve().parent / "data"
    model_artifacts_dir: Path = Path(__file__).resolve().parent / "artifacts"
    reports_dir: Path = Path(__file__).resolve().parent / "artifacts"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
