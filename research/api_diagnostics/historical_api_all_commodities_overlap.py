
import os
import time
import json
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import requests
import pandas as pd
from dotenv import load_dotenv

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("DATA_GOV_API_KEY")

if not API_KEY:
    raise RuntimeError("API key not loaded.")

RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"

API_URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"

TARGET_DATE = "31/10/2025"
PAGE_SIZE = 100

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "historical_api_tests"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# DOWNLOAD ALL RECORDS FOR THE DATE
# --------------------------------------------------

# --------------------------------------------------
# SESSION CONFIGURATION
# --------------------------------------------------

retry_policy = Retry(
    total=5,
    connect=5,
    read=5,
    status=5,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=frozenset(["GET"]),
    respect_retry_after_header=True,
    raise_on_status=False
)

adapter = HTTPAdapter(max_retries=retry_policy)

session = requests.Session()

session.headers.update({
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (compatible; MandiMitra/2.0)"
})

session.mount("https://", adapter)
session.mount("http://", adapter)
records = []
offset = 0
expected_total = None
page_number = 0

print("=" * 65)
print("MANDIMITRA 2.0 - ALL-COMMODITY HISTORICAL OVERLAP TEST")
print("=" * 65)
print("Date:", TARGET_DATE)

while True:

    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": PAGE_SIZE,
        "offset": offset,
        "filters[Arrival_Date]": TARGET_DATE
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=(15, 120)
    )

    response.raise_for_status()
    payload = response.json()

    page_records = payload.get("records", [])
    current_total = int(payload.get("total", 0))

    if expected_total is None:
        expected_total = current_total
        print("API total:", expected_total)

    elif current_total != expected_total:
        raise RuntimeError(
            f"API total changed during download: "
            f"{expected_total} -> {current_total}"
        )

    if not page_records:
        break

    records.extend(page_records)
    page_number += 1

    print(
        f"Page {page_number}: "
        f"{len(page_records)} records | "
        f"Retrieved {len(records)}/{expected_total}"
    )

    offset += len(page_records)

    if len(records) >= expected_total:
        break

    time.sleep(0.3)

# --------------------------------------------------
# VALIDATE DOWNLOAD
# --------------------------------------------------

df = pd.DataFrame(records)

print("\n" + "=" * 65)
print("DOWNLOAD VALIDATION")
print("=" * 65)

print("Expected records:", expected_total)
print("Downloaded records:", len(df))
print("Pages downloaded:", page_number)

if len(df) != expected_total:
    raise RuntimeError("Downloaded count does not match API total.")

if df.empty:
    raise RuntimeError("No records returned.")

# --------------------------------------------------
# DATA COVERAGE
# --------------------------------------------------

print("\nReturned date values:")
print(sorted(df["Arrival_Date"].dropna().unique()))

print("\nDistinct commodities:", df["Commodity"].nunique())
print("Distinct states:", df["State"].nunique())
print("Distinct districts:", df["District"].nunique())
print("Distinct markets:", df["Market"].nunique())

print("\nCommodity counts:")
print(
    df["Commodity"]
    .value_counts()
    .to_string()
)

# --------------------------------------------------
# DUPLICATE INVESTIGATION
# --------------------------------------------------

identity_columns = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Variety",
    "Grade",
    "Arrival_Date"
]

exact_duplicates = df.duplicated().sum()

identity_duplicates = df.duplicated(
    subset=identity_columns,
    keep=False
).sum()

print("\nDuplicate investigation:")
print("Exact duplicate rows beyond first:", exact_duplicates)
print("Rows with repeated identities:", identity_duplicates)

# --------------------------------------------------
# SAVE RAW RESULTS
# --------------------------------------------------

json_path = OUTPUT_DIR / "all_commodities_2025-10-31.json"
parquet_path = OUTPUT_DIR / "all_commodities_2025-10-31.parquet"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=2)

df.to_parquet(parquet_path, index=False)

print("\nSaved raw JSON:", json_path)
print("Saved Parquet:", parquet_path)

print("\n" + "=" * 65)
print("OVERLAP TEST COMPLETED")
print("=" * 65)
