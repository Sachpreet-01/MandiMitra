import json
import os
import sys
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

PAGE_SIZE = 2


# --------------------------------------------------
# 2. REQUEST PARAMETERS
# --------------------------------------------------

base_params = {
    "api-key": API_KEY,
    "format": "json",
    "limit": PAGE_SIZE,
    "filters[state.keyword]": "Maharashtra",
    "filters[commodity]": "Onion",
}

headers = {
    "Accept": "application/json",
    "User-Agent": "MandiMitra/2.0"
}


# --------------------------------------------------
# 3. FETCH ALL PAGES
# --------------------------------------------------

all_records = []
all_responses = []

offset = 0
reported_total = None
page_number = 1

print("=" * 60)
print("MANDIMITRA 2.0 - PAGINATION TEST")
print("=" * 60)

while reported_total is None or offset < reported_total:

    params = {
        **base_params,
        "offset": offset
    }

    print(f"\nRequesting page {page_number}, offset {offset}...")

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

    current_total = int(payload.get("total", 0))
    page_records = payload.get("records", [])

    if reported_total is None:
        reported_total = current_total

    elif current_total != reported_total:
        print(
            "WARNING: API total changed between requests:",
            reported_total,
            "to",
            current_total
        )

    print("HTTP Status:", response.status_code)
    print("API Total:", current_total)
    print("Records in this page:", len(page_records))
    print("Returned offset:", payload.get("offset"))

    all_responses.append(payload)
    all_records.extend(page_records)

    if not page_records:
        print("WARNING: Empty page encountered. Stopping.")
        break

    offset += len(page_records)
    page_number += 1


# --------------------------------------------------
# 4. CHECK PAGINATION RESULTS
# --------------------------------------------------

df = pd.DataFrame(all_records)

print("\n" + "=" * 60)
print("PAGINATION SUMMARY")
print("=" * 60)

print("Total reported by API:", reported_total)
print("Total records retrieved:", len(df))
print("Pages requested:", page_number - 1)

if reported_total == len(df):
    print("Pagination count check: PASS")
else:
    print("Pagination count check: WARNING")


# --------------------------------------------------
# 5. CHECK EXACT COMMODITY MATCHES
# --------------------------------------------------

if not df.empty:

    df["commodity"] = df["commodity"].astype("string").str.strip()

    exact_onion = df[
        df["commodity"].str.casefold() == "onion"
    ]

    print("\nCommodity breakdown:")
    print(df["commodity"].value_counts(dropna=False))

    print("\nExact Onion records:", len(exact_onion))
    print("Other commodity records:", len(df) - len(exact_onion))


# --------------------------------------------------
# 6. CHECK POTENTIAL DUPLICATES
# --------------------------------------------------

identity_columns = [
    "state",
    "district",
    "market",
    "commodity",
    "variety",
    "grade",
    "arrival_date"
]

if not df.empty:

    duplicate_rows = df.duplicated(
        subset=identity_columns,
        keep=False
    )

    print(
        "\nRows sharing the same market/product/date identity:",
        duplicate_rows.sum()
    )

    if duplicate_rows.any():
        print("\nPotential duplicates to review:")
        print(df.loc[duplicate_rows, identity_columns].to_string(index=False))


# --------------------------------------------------
# 7. SAVE PAGINATION TEST RESULTS
# --------------------------------------------------

if not df.empty:

    parquet_path = STAGING_DIR / "api_pagination_test.parquet"

    json_path = STAGING_DIR / "api_pagination_test.json"

    df.to_parquet(parquet_path, index=False)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_responses,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nSaved Parquet:", parquet_path)
    print("Saved JSON:", json_path)


print("\nPAGINATION TEST FINISHED.")