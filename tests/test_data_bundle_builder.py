from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import build_streamlit_data_bundle as builder


class DataBundleBuilderTests(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        self.historical_dir = self.root / "historical"
        self.incremental_dir = self.root / "incremental"
        self.predictions_dir = self.root / "predictions"

        self.historical_dir.mkdir()
        self.incremental_dir.mkdir()
        self.predictions_dir.mkdir()

        self.manifest_path = (
            self.root / "processing_manifest.csv"
        )

        self.output = self.root / "bundle.zip"

        self.historical_path = (
            self.historical_dir / "historical.parquet"
        )
        self.incremental_path = (
            self.incremental_dir / "2026-12-17.parquet"
        )
        self.forecast_path = (
            self.predictions_dir
            / "market_price_forecasts_20261217.parquet"
        )

        self._create_historical_file()
        self._create_incremental_file()
        self._create_forecast_file()
        self._create_manifest(expected_rows=2)

    def tearDown(self):
        self.temp_directory.cleanup()

    def _create_historical_file(self):
        connection = duckdb.connect()

        try:
            connection.execute(
                """
                CREATE TABLE records (
                    Arrival_Date DATE,
                    Price DOUBLE
                )
                """
            )

            connection.execute(
                """
                INSERT INTO records VALUES
                ('2026-12-16', 100.0)
                """
            )

            connection.execute(
                f"COPY records TO '{self.historical_path.as_posix()}' "
                "(FORMAT PARQUET)"
            )
        finally:
            connection.close()

    def _create_incremental_file(self):
        connection = duckdb.connect()

        try:
            connection.execute(
                """
                CREATE TABLE records (
                    Arrival_Date DATE,
                    Price DOUBLE
                )
                """
            )

            connection.execute(
                """
                INSERT INTO records VALUES
                ('2026-12-17', 105.0),
                ('2026-12-17', 110.0)
                """
            )

            connection.execute(
                f"COPY records TO '{self.incremental_path.as_posix()}' "
                "(FORMAT PARQUET)"
            )
        finally:
            connection.close()

    def _create_forecast_file(
        self,
        snapshot_date="2026-12-17",
        horizons=(1, 3, 7),
    ):
        connection = duckdb.connect()

        try:
            connection.execute(
                """
                CREATE TABLE forecasts (
                    Data_Snapshot_Date TIMESTAMP,
                    Horizon_Days INTEGER,
                    Origin_Date TIMESTAMP,
                    Target_Date TIMESTAMP,
                    Predicted_Price DOUBLE
                )
                """
            )

            rows = []

            for horizon in horizons:
                rows.append(
                    (
                        f"{snapshot_date} 00:00:00",
                        horizon,
                        f"{snapshot_date} 00:00:00",
                        "2026-12-20 00:00:00",
                        105.0 + horizon,
                    )
                )

            if rows:
                connection.executemany(
                    "INSERT INTO forecasts VALUES (?, ?, ?, ?, ?)",
                    rows,
                )

            connection.execute(
                f"COPY forecasts TO '{self.forecast_path.as_posix()}' "
                "(FORMAT PARQUET)"
            )
        finally:
            connection.close()

    def _create_manifest(self, expected_rows=2):
        with self.manifest_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "Arrival_Date",
                    "Status",
                    "Modelling_Rows",
                    "Modelling_Parquet_Path",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "Arrival_Date": "2026-12-17",
                    "Status": "PROCESSED",
                    "Modelling_Rows": str(expected_rows),
                    "Modelling_Parquet_Path": str(
                        self.incremental_path.resolve()
                    ),
                }
            )

    def _run_builder(self):
        with (
            patch.object(builder, "ROOT", self.root),
            patch.object(
                builder,
                "HISTORICAL_DIR",
                self.historical_dir,
            ),
            patch.object(
                builder,
                "INCREMENTAL_DIR",
                self.incremental_dir,
            ),
            patch.object(
                builder,
                "PROCESSING_MANIFEST",
                self.manifest_path,
            ),
            patch.object(
                builder,
                "PREDICTIONS_DIR",
                self.predictions_dir,
            ),
            patch.object(
                sys,
                "argv",
                [
                    "build_streamlit_data_bundle.py",
                    "--output",
                    str(self.output),
                ],
            ),
        ):
            return builder.main()

    def test_successful_bundle_contains_expected_members(self):
        result = self._run_builder()

        self.assertEqual(result, 0)
        self.assertTrue(self.output.is_file())

        with zipfile.ZipFile(self.output, "r") as archive:
            self.assertIsNone(archive.testzip())

            members = set(archive.namelist())

            self.assertEqual(
                members,
                {
                    "historical/historical.parquet",
                    "incremental/2026-12-17.parquet",
                    "predictions/market_price_forecasts_20261217.parquet",
                    "bundle_manifest.json",
                },
            )

            manifest = json.loads(
                archive.read("bundle_manifest.json")
            )

        self.assertEqual(manifest["format_version"], 1)
        self.assertEqual(manifest["as_of_date"], "2026-12-17")
        self.assertEqual(manifest["refreshed_dates"], ["2026-12-17"])
        self.assertEqual(
            manifest["incremental_files"][0]["arrival_date"],
            "2026-12-17",
        )

    def test_incremental_row_count_mismatch_rejects_bundle(self):
        self._create_manifest(expected_rows=3)

        with self.assertRaisesRegex(
            RuntimeError,
            "row count mismatch",
        ):
            self._run_builder()

        self.assertFalse(self.output.exists())

    def test_forecast_snapshot_date_mismatch_rejects_bundle(self):
        self._create_forecast_file(snapshot_date="2026-12-16")

        with self.assertRaisesRegex(
            RuntimeError,
            "snapshot date mismatch",
        ):
            self._run_builder()

        self.assertFalse(self.output.exists())

    def test_unexpected_forecast_horizons_reject_bundle(self):
        self._create_forecast_file(horizons=(1, 3, 5))

        with self.assertRaisesRegex(
            RuntimeError,
            "horizons",
        ):
            self._run_builder()

        self.assertFalse(self.output.exists())

    def test_existing_output_is_not_overwritten(self):
        self.output.write_bytes(b"previous bundle")

        with self.assertRaises(FileExistsError):
            self._run_builder()

        self.assertEqual(
            self.output.read_bytes(),
            b"previous bundle",
        )


    def test_validation_failure_cleans_temporary_archive(self):
        with patch.object(
            builder,
            "validate_temporary_archive",
            side_effect=RuntimeError("simulated archive validation failure"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "simulated archive validation failure",
            ):
                self._run_builder()

        self.assertFalse(self.output.exists())

        leftovers = list(
            self.root.glob(f".{self.output.name}.*.tmp.zip")
        )
        self.assertEqual(leftovers, [])

    def test_publication_failure_cleans_temporary_archive(self):
        with patch.object(
            builder.os,
            "link",
            side_effect=OSError("simulated publication failure"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Could not atomically publish",
            ):
                self._run_builder()

        self.assertFalse(self.output.exists())

        leftovers = list(
            self.root.glob(f".{self.output.name}.*.tmp.zip")
        )
        self.assertEqual(leftovers, [])

if __name__ == "__main__":
    unittest.main()
