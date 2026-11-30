import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("DATA_GOV_API_KEY")

if not API_KEY or API_KEY == "your_actual_api_key_here":
    sys.exit("ERROR: API key not found in .env")

API_URL = (
    "https://api.data.gov.in/resource/"
    "9ef84268-d588-465a-a308-a864a43d0070"
)

STAGING_DIR = PROJECT_ROOT / "data" / "staging"
STAGING_DIR.mkdir(parents=True, exist_ok=True)

params = {
    "api-key": API_KEY,
    "format": "json",
    "limit": 100,
    "offset": 0,
}

headers = {
    "Accept": "application/json",
    "User-Agent": "MandiMitra/2.0"
}


# --------------------------------------------------
# 2. FETCH UNFILTERED INDIA-WIDE SAMPLE
# --------------------------------------------------

print("=" * 65)
print("MANDIMITRA 2.0 - INDIA-WIDE API SCOPE TEST")
print("=" * 65)

start_time = time.time()

try:
    response = requests.get(
        API_URL,
        params=params,
        headers=headers,
        timeout=(15, 60)
    )

    response.raise_for_status()
    payload = response.json()

except requests.exceptions.RequestException as error:
    sys.exit(f"API request failed: {error}")

except ValueError:
    sys.exit("API returned invalid JSON.")

elapsed = round(time.time() - start_time, 2)

records = payload.get("records", [])

print("\nHTTP Status:", response.status_code)
print("Response time:", elapsed, "seconds")
print("Dataset:", payload.get("title"))
print("API-reported total:", payload.get("total"))
print("Records returned:", len(records))


if not records:
    sys.exit("No records returned. Stop and investigate.")


# --------------------------------------------------
# 3. CREATE DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(records)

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
    column
    for column in required_columns
    if column not in df.columns
]

print("\nMissing required columns:", missing_columns)

if missing_columns:
    sys.exit("Required schema validation failed.")


# --------------------------------------------------
# 4. GEOGRAPHIC COVERAGE
# --------------------------------------------------

print("\n" + "-" * 65)
print("GEOGRAPHIC COVERAGE")
print("-" * 65)

print("Distinct states:", df["state"].nunique())
print("Distinct districts:", df["district"].nunique())
print("Distinct markets:", df["market"].nunique())

print("\nStates represented in this sample:")
print(df["state"].value_counts().to_string())


# --------------------------------------------------
# 5. COMMODITY COVERAGE
# --------------------------------------------------

print("\n" + "-" * 65)
print("COMMODITY COVERAGE")
print("-" * 65)

print("Distinct commodities:", df["commodity"].nunique())

print("\nCommodities represented in this sample:")
print(df["commodity"].value_counts().head(20).to_string())


# --------------------------------------------------
# 6. ARRIVAL DATE CHECK
# --------------------------------------------------

print("\n" + "-" * 65)
print("ARRIVAL DATE CHECK")
print("-" * 65)

parsed_dates = pd.to_datetime(
    df["arrival_date"],
    format="%d/%m/%Y",
    errors="coerce"
)

print("Invalid dates:", parsed_dates.isna().sum())
print("Distinct arrival dates:", parsed_dates.nunique())
print("Earliest arrival date in sample:", parsed_dates.min())
print("Latest arrival date in sample:", parsed_dates.max())

print("\nArrival date distribution in sample:")
print(
    parsed_dates.value_counts(dropna=False)
    .sort_index()
    .to_string()
)


# --------------------------------------------------
# 7. PRICE FIELD CHECK
# --------------------------------------------------

print("\n" + "-" * 65)
print("PRICE FIELD CHECK")
print("-" * 65)

for column in ["min_price", "max_price", "modal_price"]:

    numeric_values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    print(f"\n{column}")
    print("Invalid values:", numeric_values.isna().sum())
    print("Non-positive values:", (numeric_values <= 0).sum())
    print("Minimum:", numeric_values.min())
    print("Maximum:", numeric_values.max())


# --------------------------------------------------
# 8. DUPLICATE CHECK
# --------------------------------------------------

print("\n" + "-" * 65)
print("DUPLICATE CHECK")
print("-" * 65)

full_duplicate_count = df.duplicated().sum()

print("Exact duplicate rows:", full_duplicate_count)


# --------------------------------------------------
# 9. SAVE RAW RESPONSE AND SAMPLE
# --------------------------------------------------

json_path = STAGING_DIR / "api_india_scope_sample.json"

parquet_path = STAGING_DIR / "api_india_scope_sample.parquet"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4, ensure_ascii=False)

df.to_parquet(
    parquet_path,
    index=False,
    engine="pyarrow"
)

print("\nSaved JSON:", json_path)
print("Saved Parquet:", parquet_path)


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("INDIA-WIDE SCOPE TEST COMPLETED")
print("=" * 65)

print("Records inspected:", len(df))
print("States represented:", df["state"].nunique())
print("Commodities represented:", df["commodity"].nunique())
print("Invalid arrival dates:", parsed_dates.isna().sum())
print("Exact duplicate rows:", full_duplicate_count)

print("\nNext: Evaluate API pagination and full-data coverage.")
