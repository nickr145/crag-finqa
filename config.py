import os

# API and Model Configuration
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "your_anthropic_api_key_here")

# CRAG Confidence Thresholds
THRESHOLD_HIGH = 0.5  # Score >= 0.5 -> CORRECT
THRESHOLD_LOW = -0.5  # Score <= -0.5 -> INCORRECT

# Retrieval Settings
HYBRID_TOP_K = 10  # Number of top documents to retrieve for hybrid retrieval
BM25_WEIGHT = 0.4  # Weight for BM25 retrieval in hybrid scoring
DENSE_WEIGHT = 0.6  # Weight for dense retrieval in hybrid scoring
EMBEDDING_MODEL = (
    "all-MiniLM-L6-v2"  # Model for generating embeddings for dense retrieval
)
