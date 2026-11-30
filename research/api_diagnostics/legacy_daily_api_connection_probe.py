import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
import requests
import time
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_FILE = PROJECT_ROOT / ".env"
STAGING_DIR = PROJECT_ROOT / "data" / "staging"

API_URL = (
    "https://api.data.gov.in/resource/"
    "9ef84268-d588-465a-a308-a864a43d0070"
)
load_dotenv(ENV_FILE)
API_KEY = os.getenv("DATA_GOV_API_KEY")

API_URL = (
    "https://api.data.gov.in/resource/"
    "9ef84268-d588-465a-a308-a864a43d0070"
)

params = {
    "api-key": API_KEY,
    "format": "json",
    "limit": 10,
    "offset": 0,
    "filters[state.keyword]": "Maharashtra",
    "filters[commodity]": "Onion",
}

headers = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0"
}

print("Connecting to data.gov.in...")

try:
    start_time = time.time()

    response = requests.get(
        API_URL,
        params=params,
        headers=headers,
        timeout=(15, 60)
    )

    elapsed = round(time.time() - start_time, 2)

    print("HTTP Status:", response.status_code)
    print("Response time:", elapsed, "seconds")
    print("Content-Type:", response.headers.get("Content-Type"))

    response.raise_for_status()

    payload = response.json()

except requests.exceptions.Timeout:
    raise RuntimeError("API request timed out.")

except requests.exceptions.RequestException as error:
    raise RuntimeError(f"API request failed: {error}")

print("\nAPI Response:")
print("Dataset:", payload.get("title"))
print("Total:", payload.get("total"))
print("Count:", payload.get("count"))
print("Offset:", payload.get("offset"))

records = payload.get("records", [])

print("Records received:", len(records))
if not records:
    print("\nWARNING: No records returned.")

else:
    # Convert API records into a DataFrame
    df = pd.DataFrame(records)

    # Check required columns
    required_columns = [
        "state",
        "district",
        "market",
        "commodity",
        "variety",
        "grade",
        "arrival_date",
        "min_price",
        "max_price",
        "modal_price"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    print("\nMissing required columns:", missing_columns)

    # Display every returned record
    print("\nALL RETURNED RECORDS:")
    print(df.to_string(index=False))

    # Save original API response
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    json_path = STAGING_DIR / "api_test_maharashtra_onion.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)

    # Save records as Parquet
    parquet_path = STAGING_DIR / "api_test_maharashtra_onion.parquet"

    df.to_parquet(parquet_path, index=False)

    print("\nJSON saved:", json_path)
    print("Parquet saved:", parquet_path)