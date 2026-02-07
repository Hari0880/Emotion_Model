"""Configuration for the Emotion Model API - loads from environment variables."""

import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# API authentication - required for all protected endpoints
API_KEY: Optional[str] = os.getenv("API_KEY", "").strip() or None

# Server
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))

# Optional: allow unauthenticated access in dev (set ALLOW_NO_AUTH=1)
ALLOW_NO_AUTH: bool = os.getenv("ALLOW_NO_AUTH", "0").lower() in ("1", "true", "yes")
