"""
MandiMitra 2.0
Central configuration for data ingestion.

The current-price and historical-price resources are configured separately.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
STAGING_DIR = DATA_DIR / "staging"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_SNAPSHOT_DIR = RAW_DATA_DIR / "current_snapshots"

# The environment file is authoritative. This prevents an old PowerShell
# environment variable from silently overriding a newly updated .env value.
load_dotenv(ENV_FILE, override=True)


# -----------------------------------------------------------------------------
# Official data.gov.in resources
# -----------------------------------------------------------------------------

CURRENT_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
CURRENT_API_URL = f"https://api.data.gov.in/resource/{CURRENT_RESOURCE_ID}"

HISTORICAL_RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"
HISTORICAL_API_URL = f"https://api.data.gov.in/resource/{HISTORICAL_RESOURCE_ID}"


# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    """Application settings. The API key is deliberately hidden from repr."""

    api_key: str = field(repr=False)

    # Backward-compatible current API attributes used by existing code.
    api_url: str = CURRENT_API_URL
    resource_id: str = CURRENT_RESOURCE_ID
    page_size: int = 50

    # Historical resource settings.
    historical_api_url: str = HISTORICAL_API_URL
    historical_resource_id: str = HISTORICAL_RESOURCE_ID
    historical_page_size: int = 1000
    historical_request_pause_seconds: float = 0.35
    historical_date_attempts: int = 3

    # Shared HTTP behavior.
    connect_timeout: int = 15
    read_timeout: int = 90
    max_retries: int = 3
    retry_backoff_seconds: int = 5
    request_pause_seconds: float = 2.0

    staging_dir: Path = STAGING_DIR
    raw_snapshot_dir: Path = RAW_SNAPSHOT_DIR


def load_settings() -> Settings:
    """Load and validate configuration from the project .env file."""

    api_key = os.getenv("DATA_GOV_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DATA_GOV_API_KEY is missing. Check the .env file in the project root."
        )

    return Settings(api_key=api_key)


settings = load_settings()
