
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline_lock import PipelineLockError, pipeline_lock


SUCCESS_STATUSES = {
    "VALIDATED",
    "VALIDATED_NO_PROJECT_ROWS",
    "NO_RECORDS_CONFIRMED",
    "ZERO_RESPONSE_PREVIOUS_SNAPSHOT_RETAINED",
    "NO_PROJECT_ROWS_PREVIOUS_SNAPSHOT_RETAINED",
}


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def run_module(
    module: str,
    arguments: list[str],
    project_root: Path,
) -> int:
    command = [
        sys.executable,
        "-m",
        module,
        *arguments,
    ]

    print("\nRunning:", " ".join(command), flush=True)

    result = subprocess.run(
        command,
        cwd=project_root,
        check=False,
    )

    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the MandiMitra daily ingestion and processing pipeline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the ingestion date plan without API requests or file writes.",
    )
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    manifest_path = (
        project_root
        / "data"
        / "staging"
        / "current_price_sync"
        / "ingestion_manifest.csv"
    )

    print("=" * 65)
    print("MANDIMITRA 2.0 - DAILY UPDATE")
    print("=" * 65)
    print("Project:", project_root)

    if args.dry_run:
        print("Mode: DRY RUN")

        return run_module(
            "src.ingestion.sync_current_prices",
            ["--dry-run"],
            project_root,
        )

    print("Mode: PRODUCTION")

    # Record run IDs before ingestion.
    previous_rows = read_manifest(manifest_path)

    existing_run_ids = {
        row["Source_Run_ID"].strip()
        for row in previous_rows
        if row.get("Source_Run_ID", "").strip()
    }

    # Stage 1: ingest recent and missing dates.
    print("\n[1/2] Daily price ingestion")

    return_code = run_module(
        "src.ingestion.sync_current_prices",
        [],
        project_root,
    )

    if return_code != 0:
        print("ERROR: Ingestion failed. Processing was not started.")
        return return_code

    # Read the manifest after ingestion.
    if not manifest_path.exists():
        print("ERROR: Ingestion manifest was not created.")
        return 1

    current_rows = read_manifest(manifest_path)

    new_batch_rows = [
        row
        for row in current_rows
        if row.get("Source_Run_ID", "").strip()
        and row["Source_Run_ID"].strip() not in existing_run_ids
    ]

    new_run_ids = {
        row["Source_Run_ID"].strip()
        for row in new_batch_rows
    }

    # Never fall back to an older successful batch.
    if not new_run_ids:
        print("\nNo new ingestion batch was created.")
        print("No dates required retrieval.")
        print("Processing safely skipped.")
        return 0

    if len(new_run_ids) != 1:
        print("ERROR: More than one new ingestion run ID was found.")
        print("Processing was stopped.")
        return 1

    ingestion_run_id = next(iter(new_run_ids))

    batch_rows = [
        row
        for row in new_batch_rows
        if row.get("Source_Run_ID", "").strip() == ingestion_run_id
    ]

    successful_rows = [
        row
        for row in batch_rows
        if row.get("Status", "").strip() in SUCCESS_STATUSES
    ]

    if not successful_rows:
        print(
            f"ERROR: New batch {ingestion_run_id} has no successful dates."
        )
        print("Processing was stopped.")
        return 1

    print("\nNew ingestion batch:", ingestion_run_id)
    print("Successful dates:", len(successful_rows))
    print("Total attempted dates:", len(batch_rows))

    # Stage 2: process only this newly created batch.
    print("\n[2/2] Incremental modelling-data processing")

    return_code = run_module(
        "src.processing.build_incremental_modeling_data",
        ["--ingestion-run-id", ingestion_run_id],
        project_root,
    )

    if return_code != 0:
        print("ERROR: Incremental processing failed.")
        return return_code

    print("\n" + "=" * 65)
    print("MANDIMITRA DAILY UPDATE COMPLETED")
    print("=" * 65)

    return 0


if __name__ == "__main__":
    try:
        if any(
            argument in sys.argv
            for argument in ("--dry-run", "--help", "-h")
        ):
            raise SystemExit(main())

        with pipeline_lock():
            raise SystemExit(main())

    except PipelineLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
