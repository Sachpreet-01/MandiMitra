import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGING_DIR = PROJECT_ROOT / "data" / "staging"

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("DATA_GOV_API_KEY")

API_URL = (
    "https://api.data.gov.in/resource/"
    "9ef84268-d588-465a-a308-a864a43d0070"
)

if not API_KEY:
    raise RuntimeError("DATA_GOV_API_KEY was not loaded.")

STAGING_DIR.mkdir(parents=True, exist_ok=True)

headers = {
    "Accept": "application/json",
    "User-Agent": "MandiMitra/2.0"
}

# Test smaller page sizes at the exact offset that timed out.
for page_size in [50, 25]:

    params = {
        "api-key": API_KEY,
        "format": "json",
        "limit": page_size,
        "offset": 1000
    }

    print("\n" + "=" * 55)
    print(f"Testing offset=1000, limit={page_size}")
    print("=" * 55)

    try:
        start_time = time.time()

        response = requests.get(
            API_URL,
            params=params,
            headers=headers,
            timeout=(15, 90)
        )

        elapsed = round(time.time() - start_time, 2)

        print("HTTP status:", response.status_code)
        print("Response time:", elapsed, "seconds")
        print("Rate limit remaining:",
              response.headers.get("X-RateLimit-Remaining"))

        response.raise_for_status()

        payload = response.json()
        records = payload.get("records", [])

        print("API total:", payload.get("total"))
        print("Records received:", len(records))

        if records:
            df = pd.DataFrame(records)

            json_path = (
                STAGING_DIR /
                f"api_offset_1000_limit_{page_size}.json"
            )

            parquet_path = (
                STAGING_DIR /
                f"api_offset_1000_limit_{page_size}.parquet"
            )

            with open(json_path, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, ensure_ascii=False)

            df.to_parquet(parquet_path, index=False)

            print("Saved JSON:", json_path.name)
            print("Saved Parquet:", parquet_path.name)
            print("\nProbe successful.")
            break

        print("The API returned an empty records list.")

    except requests.exceptions.Timeout:
        print("Request timed out at this page size.")
        continue

    except requests.exceptions.RequestException as error:
        print("Request failed:", error)
        break

    except ValueError as error:
        print("Invalid JSON response:", error)
        break

else:
    print("\nBoth page-size tests failed.")