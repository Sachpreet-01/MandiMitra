
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGING_DIR = PROJECT_ROOT / "data" / "staging"
OUTPUT_FILE = STAGING_DIR / "api_full_india_records.parquet"

API_URL = (
    "https://api.data.gov.in/resource/"
    "9ef84268-d588-465a-a308-a864a43d0070"
)

load_dotenv(PROJECT_ROOT / ".env")
API_KEY = os.getenv("DATA_GOV_API_KEY")

PAGE_SIZE = 50
MAX_RETRIES = 3

if not API_KEY:
    raise RuntimeError("API key was not loaded.")

STAGING_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Resume from previously saved progress
# --------------------------------------------------

if OUTPUT_FILE.exists():
    df = pd.read_parquet(OUTPUT_FILE)
    records = df.to_dict("records")
    print("Resuming from saved progress:", len(records), "records")
else:
    records = []
    print("Starting a fresh download.")

session = requests.Session()
session.headers.update({
    "Accept": "application/json",
    "User-Agent": "MandiMitra/2.0"
})

expected_total = None

# --------------------------------------------------
# Fetch all pages
# --------------------------------------------------

while True:

    offset = len(records)

    if expected_total is not None and offset >= expected_total:
        break

    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": PAGE_SIZE,
        "offset": offset
    }

    print(f"\nFetching offset {offset}...")

    payload = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=(15, 90)
            )

            if response.status_code == 429 or response.status_code >= 500:
                raise requests.exceptions.HTTPError(
                    f"Temporary API error: HTTP {response.status_code}"
                )

            response.raise_for_status()
            payload = response.json()
            break

        except (requests.exceptions.Timeout,
                requests.exceptions.RequestException) as error:

            print(f"Attempt {attempt} failed: {error}")

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Could not fetch offset {offset}. "
                    f"Progress is saved in {OUTPUT_FILE.name}. "
                    "Run this script again to resume."
                )

            time.sleep(attempt * 5)

    page_records = payload.get("records", [])
    current_total = int(payload.get("total", 0))

    if expected_total is None:
        expected_total = current_total
        print("API total:", expected_total)

    elif current_total != expected_total:
        raise RuntimeError(
            f"API total changed from {expected_total} "
            f"to {current_total}. Stopping to avoid an "
            "inconsistent download."
        )

    if not page_records:
        break

    records.extend(page_records)

    # Save progress after every successful page.
    pd.DataFrame(records).to_parquet(
        OUTPUT_FILE,
        index=False
    )

    print("Page records:", len(page_records))
    print("Total saved:", len(records))

    time.sleep(2)

# --------------------------------------------------
# Final audit
# --------------------------------------------------

df = pd.DataFrame(records)

print("\n" + "=" * 55)
print("FULL INDIA DOWNLOAD AUDIT")
print("=" * 55)

print("API reported total:", expected_total)
print("Records downloaded:", len(df))
print("Download complete:", len(df) == expected_total)

print("Exact duplicate rows:", df.duplicated().sum())

identity_columns = [
    "state", "district", "market", "commodity",
    "variety", "grade", "arrival_date"
]

if all(col in df.columns for col in identity_columns):
    print(
        "Duplicate market-day identities:",
        df.duplicated(subset=identity_columns).sum()
    )

if "state" in df.columns:
    print("Distinct states:", df["state"].nunique())

if "commodity" in df.columns:
    print("Distinct commodities:", df["commodity"].nunique())

if "arrival_date" in df.columns:
    print("Arrival dates:")
    print(df["arrival_date"].value_counts().sort_index())

print("\nSaved file:", OUTPUT_FILE)
