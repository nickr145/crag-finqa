from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API and Model Configuration
    CLAUDE_MODEL: str = "claude-sonnet-5"
    ANTHROPIC_API_KEY: str
    ANTHROPIC_WORKSPACE_ID: str | None = None  # required for identity-linked (SSO) API keys

    # CRAG Confidence Thresholds
    THRESHOLD_HIGH: float = 0.5  # Score >= 0.5 -> CORRECT
    THRESHOLD_LOW: float = -0.5  # Score <= -0.5 -> INCORRECT

    # Retrieval Settings
    EMBEDDING_MODEL: str = (
        "all-MiniLM-L6-v2"  # Model for generating embeddings for dense retrieval
    )
    HYBRID_TOP_K: int = 5  # Number of top documents to retrieve for hybrid retrieval

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
