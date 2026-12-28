from __future__ import annotations

from datetime import date
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import duckdb

from src.processing import build_incremental_modeling_data as processing


class ActiveDatabaseBuildTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.historical_dir = self.root / "historical"
        self.historical_dir.mkdir()

        self.active_db = self.root / "active" / "active_market_prices.duckdb"
        self.active_db.parent.mkdir(parents=True)

        # A marker file lets us verify that the active database is untouched.
        self.active_db.write_bytes(b"existing active database placeholder")

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_parquet(self, path: Path, rows: list[tuple]):
        connection = duckdb.connect()

        try:
            connection.execute(
                """
                CREATE TABLE records (
                    Arrival_Date DATE,
                    Record_Label VARCHAR,
                    Price DOUBLE
                )
                """
            )

            prepared_rows = [
                (date.fromisoformat(day), label, float(price))
                for day, label, price in rows
            ]

            if prepared_rows:
                connection.executemany(
                    "INSERT INTO records VALUES (?, ?, ?)",
                    prepared_rows,
                )

            sql_path = path.resolve().as_posix().replace("'", "''")

            connection.execute(
                f"COPY records TO '{sql_path}' (FORMAT PARQUET)"
            )

        finally:
            connection.close()

    def _build(self, processed_rows):
        with (
            patch.object(
                processing,
                "HISTORICAL_MODEL_DIR",
                self.historical_dir,
            ),
            patch.object(
                processing,
                "ACTIVE_DB",
                self.active_db,
            ),
        ):
            return processing.build_active_database(processed_rows)

    def _read_active_rows(self, database_path):
        connection = duckdb.connect(
            str(database_path),
            read_only=True,
        )

        try:
            return connection.execute(
                """
                SELECT
                    CAST(Arrival_Date AS VARCHAR),
                    Record_Label,
                    Price
                FROM active_daily_market_prices
                ORDER BY Arrival_Date, Record_Label
                """
            ).fetchall()

        finally:
            connection.close()

    def test_refreshed_date_replaces_historical_rows(self):
        historical_path = self.historical_dir / "historical.parquet"
        incremental_path = self.root / "incremental.parquet"

        self._write_parquet(
            historical_path,
            [
                ("2026-12-23", "historical_keep", 20.0),
                ("2026-12-24", "historical_old", 10.0),
            ],
        )

        self._write_parquet(
            incremental_path,
            [
                ("2026-12-24", "incremental_new", 15.0),
            ],
        )

        original_active_db = self.active_db.read_bytes()

        processed_rows = [
            {
                "Status": "PROCESSED",
                "Arrival_Date": "2026-12-24",
                "Modelling_Rows": "1",
                "Modelling_Parquet_Path": str(incremental_path),
            }
        ]

        temporary_db, summary = self._build(processed_rows)

        self.assertTrue(temporary_db.is_file())

        self.assertEqual(
            self.active_db.read_bytes(),
            original_active_db,
        )

        self.assertEqual(
            self._read_active_rows(temporary_db),
            [
                ("2026-12-23", "historical_keep", 20.0),
                ("2026-12-24", "incremental_new", 15.0),
            ],
        )

        self.assertEqual(summary["refreshed_dates"], ["2026-12-24"])
        self.assertEqual(summary["replacement_date_validation"], "PASSED")

    def test_zero_row_refresh_removes_old_historical_rows(self):
        historical_path = self.historical_dir / "historical.parquet"

        self._write_parquet(
            historical_path,
            [
                ("2026-12-23", "historical_keep", 20.0),
                ("2026-12-24", "historical_old", 10.0),
            ],
        )

        original_active_db = self.active_db.read_bytes()

        processed_rows = [
            {
                "Status": "PROCESSED_NO_PROJECT_ROWS",
                "Arrival_Date": "2026-12-24",
                "Modelling_Rows": "0",
                "Modelling_Parquet_Path": "",
            }
        ]

        temporary_db, summary = self._build(processed_rows)

        self.assertEqual(
            self.active_db.read_bytes(),
            original_active_db,
        )

        self.assertEqual(
            self._read_active_rows(temporary_db),
            [
                ("2026-12-23", "historical_keep", 20.0),
            ],
        )

        self.assertEqual(summary["refreshed_dates"], ["2026-12-24"])
        self.assertEqual(summary["incremental_parquet_file_count"], 0)

    def test_row_count_mismatch_rejects_temporary_database(self):
        historical_path = self.historical_dir / "historical.parquet"
        incremental_path = self.root / "incremental.parquet"

        self._write_parquet(
            historical_path,
            [
                ("2026-12-24", "historical_old", 10.0),
            ],
        )

        self._write_parquet(
            incremental_path,
            [
                ("2026-12-24", "incremental_new", 15.0),
            ],
        )

        original_active_db = self.active_db.read_bytes()

        temporary_files_before = set(
            self.active_db.parent.glob("active_*.tmp.duckdb")
        )

        processed_rows = [
            {
                "Status": "PROCESSED",
                "Arrival_Date": "2026-12-24",
                "Modelling_Rows": "2",
                "Modelling_Parquet_Path": str(incremental_path),
            }
        ]

        with self.assertRaisesRegex(AssertionError, "does not reconcile"):
            self._build(processed_rows)

        temporary_files_after = set(
            self.active_db.parent.glob("active_*.tmp.duckdb")
        )

        self.assertEqual(temporary_files_after, temporary_files_before)
        self.assertEqual(self.active_db.read_bytes(), original_active_db)

    def test_missing_incremental_file_is_rejected(self):
        historical_path = self.historical_dir / "historical.parquet"
        missing_path = self.root / "missing.parquet"

        self._write_parquet(
            historical_path,
            [
                ("2026-12-24", "historical_old", 10.0),
            ],
        )

        original_active_db = self.active_db.read_bytes()

        processed_rows = [
            {
                "Status": "PROCESSED",
                "Arrival_Date": "2026-12-24",
                "Modelling_Rows": "1",
                "Modelling_Parquet_Path": str(missing_path),
            }
        ]

        with self.assertRaisesRegex(FileNotFoundError, "missing"):
            self._build(processed_rows)

        self.assertEqual(self.active_db.read_bytes(), original_active_db)


if __name__ == "__main__":
    unittest.main()
