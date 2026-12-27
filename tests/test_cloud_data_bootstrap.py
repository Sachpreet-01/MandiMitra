from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import cloud_data_bootstrap as bootstrap


class CloudDataBootstrapTests(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)

        self.project_root = self.root / "project"
        self.project_root.mkdir()

        self.data_root = self.project_root / "data"
        self.releases_root = (
            self.data_root / "mandimitra_cloud_releases"
        )

        self.new_url = "https://example.test/mandimitra-new.zip"
        self.old_url = "https://example.test/mandimitra-old.zip"

    def tearDown(self):
        self.temp_directory.cleanup()

    def _create_parquet(
        self,
        relative_path: str,
        create_sql: str,
        insert_sql: str,
    ) -> Path:
        source_root = self.root / "source_files"
        source_root.mkdir(exist_ok=True)

        path = source_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)

        connection = duckdb.connect(":memory:")

        try:
            connection.execute(create_sql)
            connection.execute(insert_sql)

            sql_path = str(path.resolve()).replace("'", "''")

            connection.execute(
                f"COPY records TO '{sql_path}' (FORMAT PARQUET)"
            )
        finally:
            connection.close()

        return path

    def _make_bundle(self, forecast_snapshot="2026-12-17"):
        historical = self._create_parquet(
            "historical.parquet",
            """
            CREATE TABLE records (
                Arrival_Date DATE,
                Price DOUBLE
            )
            """,
            """
            INSERT INTO records VALUES
            ('2026-12-16', 100.0)
            """,
        )

        incremental = self._create_parquet(
            "incremental.parquet",
            """
            CREATE TABLE records (
                Arrival_Date DATE,
                Price DOUBLE
            )
            """,
            """
            INSERT INTO records VALUES
            ('2026-12-17', 105.0)
            """,
        )

        forecast = self._create_parquet(
            "forecast.parquet",
            """
            CREATE TABLE records (
                Canonical_Commodity VARCHAR,
                State VARCHAR,
                District VARCHAR,
                Market VARCHAR,
                Variety VARCHAR,
                Grade VARCHAR,
                Forecasting_Tier VARCHAR,
                Origin_Date DATE,
                Origin_Price DOUBLE,
                Days_Since_Last_Eligible INTEGER,
                Horizon_Days INTEGER,
                Target_Date DATE,
                Predicted_Price DOUBLE,
                Persistence_Prediction DOUBLE,
                Estimated_Change DOUBLE,
                Estimated_Change_Percent DOUBLE,
                Has_Unseen_Categories BOOLEAN,
                Unseen_Category_Count INTEGER,
                Data_Snapshot_Date TIMESTAMP,
                Model_Version VARCHAR,
                Model_Best_Iteration INTEGER
            )
            """,
            f"""
            INSERT INTO records VALUES
            ('Wheat', 'Madhya Pradesh', 'Seoni', 'Seoni', 'Lokwan', 'FAQ', 'Strong', '2026-12-17', 2000.0, 0, 1, '2026-12-18', 2100.0, 2000.0, 100.0, 5.0, FALSE, 0, '{forecast_snapshot} 00:00:00', 'relative_movement_v1', 2341),
            ('Wheat', 'Madhya Pradesh', 'Seoni', 'Seoni', 'Lokwan', 'FAQ', 'Strong', '2026-12-17', 2000.0, 0, 3, '2026-12-20', 2050.0, 2000.0, 50.0, 2.5, FALSE, 0, '{forecast_snapshot} 00:00:00', 'relative_movement_v1', 888),
            ('Wheat', 'Madhya Pradesh', 'Seoni', 'Seoni', 'Lokwan', 'FAQ', 'Strong', '2026-12-17', 2000.0, 0, 7, '2026-12-24', 2020.0, 2000.0, 20.0, 1.0, FALSE, 0, '{forecast_snapshot} 00:00:00', 'relative_movement_v1', 65)
            """,
        )

        manifest = {
            "format_version": 1,
            "bundle_id": "mandimitra-2026-12-17",
            "as_of_date": "2026-12-17",
            "generated_at_utc": "2026-12-26T00:00:00+00:00",
            "historical_files": [
                "historical/historical.parquet"
            ],
            "refreshed_dates": [
                "2026-12-17"
            ],
            "incremental_files": [
                {
                    "arrival_date": "2026-12-17",
                    "path": "incremental/2026-12-17.parquet",
                }
            ],
            "forecast_files": [
                "predictions/market_price_forecasts_20261217.parquet"
            ],
        }

        buffer = io.BytesIO()

        with zipfile.ZipFile(
            buffer,
            "w",
            compression=zipfile.ZIP_STORED,
        ) as archive:
            archive.write(
                historical,
                "historical/historical.parquet",
            )
            archive.write(
                incremental,
                "incremental/2026-12-17.parquet",
            )
            archive.write(
                forecast,
                "predictions/market_price_forecasts_20261217.parquet",
            )
            archive.writestr(
                "bundle_manifest.json",
                json.dumps(manifest),
            )

        return buffer.getvalue(), manifest

    def _install_previous_release(self):
        release_id = "release-previous"
        release_path = self.releases_root / release_id
        bundle_root = release_path / "bundle"
        predictions_dir = bundle_root / "predictions"

        predictions_dir.mkdir(parents=True, exist_ok=True)

        database_path = (
            release_path / "active_market_prices.duckdb"
        )
        database_path.write_bytes(b"previous-database")

        previous_forecast = (
            predictions_dir / "market_price_forecasts_20261204.parquet"
        )
        previous_forecast.write_bytes(b"previous-forecast")

        ready = {
            "release_id": release_id,
            "bundle_id": "mandimitra-2026-12-04",
            "as_of_date": "2026-12-04",
            "bundle_url": self.old_url,
            "database_path": "active_market_prices.duckdb",
            "bundle_path": "bundle",
            "forecast_files": [
                "market_price_forecasts_20261204.parquet"
            ],
        }

        (release_path / ".cloud_bundle_ready.json").write_text(
            json.dumps(ready),
            encoding="utf-8",
        )

        pointer = {
            "format_version": 1,
            "release_id": release_id,
            "release_path": f"mandimitra_cloud_releases/{release_id}",
            "bundle_url": self.old_url,
        }

        pointer_path = self.data_root / "active_cloud_release.json"
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        pointer_path.write_text(
            json.dumps(pointer),
            encoding="utf-8",
        )

        return (
            pointer_path,
            pointer_path.read_bytes(),
            release_path,
            database_path.read_bytes(),
            previous_forecast,
            previous_forecast.read_bytes(),
        )

    def _run_prepare(self, bundle_bytes, url=None):
        response = io.BytesIO(bundle_bytes)

        with (
            patch.object(
                bootstrap.urllib.request,
                "urlopen",
                return_value=response,
            ),
            patch.object(
                bootstrap.st,
                "spinner",
                return_value=nullcontext(),
            ),
        ):
            return bootstrap._prepare_cloud_data(
                str(self.project_root),
                url or self.new_url,
            )

    def test_valid_bundle_creates_a_versioned_release(self):
        bundle_bytes, manifest = self._make_bundle()

        result = self._run_prepare(bundle_bytes)

        database_path = Path(result["database_path"])
        predictions_dir = Path(result["predictions_directory"])
        bundle_root = Path(result["bundle_root"])

        self.assertTrue(database_path.is_file())
        self.assertTrue(predictions_dir.is_dir())
        self.assertTrue(bundle_root.is_dir())

        self.assertEqual(result["as_of_date"], "2026-12-17")
        self.assertEqual(result["bundle_url"], self.new_url)

        self.assertTrue(
            (predictions_dir / Path(
                manifest["forecast_files"][0]
            ).name).is_file()
        )

        connection = duckdb.connect(
            str(database_path),
            read_only=True,
        )

        try:
            rows = connection.execute(
                "SELECT COUNT(*) FROM active_daily_market_prices"
            ).fetchone()[0]
        finally:
            connection.close()

        self.assertEqual(rows, 2)

        pointer_path = self.data_root / "active_cloud_release.json"
        pointer = json.loads(
            pointer_path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            pointer["release_id"],
            result["release_id"],
        )

    def test_forecast_missing_required_column_is_rejected(self):
        forecast_path = self._create_parquet(
            "market_price_forecasts_20261217.parquet",
            """
            CREATE TABLE records (
                Data_Snapshot_Date TIMESTAMP,
                Horizon_Days INTEGER
            )
            """,
            """
            INSERT INTO records VALUES
            ('2026-12-17 00:00:00', 1),
            ('2026-12-17 00:00:00', 3),
            ('2026-12-17 00:00:00', 7)
            """,
        )

        with self.assertRaisesRegex(ValueError, "missing required columns"):
            bootstrap._validate_forecast_file(forecast_path)
    def test_cached_release_rejects_missing_parquet_source(self):
        bundle_bytes, _ = self._make_bundle()
        first = self._run_prepare(bundle_bytes)

        bundle_root = Path(first["bundle_root"])
        source_files = [
            *(bundle_root / "historical").rglob("*.parquet"),
            *(bundle_root / "incremental").rglob("*.parquet"),
        ]
        self.assertEqual(len(source_files), 2)
        for source_file in source_files:
            source_file.unlink()

        cached = bootstrap._load_cached_release(
            self.data_root,
            self.new_url,
        )
        self.assertIsNone(cached)
    def test_same_url_reuses_the_existing_release(self):
        bundle_bytes, _ = self._make_bundle()
        first = self._run_prepare(bundle_bytes)

        with patch.object(
            bootstrap.urllib.request,
            "urlopen",
            side_effect=AssertionError(
                "Cached release should not download again."
            ),
        ):
            with patch.object(
                bootstrap.st,
                "spinner",
                return_value=nullcontext(),
            ):
                second = bootstrap._prepare_cloud_data(
                    str(self.project_root),
                    self.new_url,
                )

        self.assertEqual(
            first["release_id"],
            second["release_id"],
        )

    def test_invalid_forecast_keeps_previous_release_active(self):
        (
            pointer_path,
            original_pointer,
            previous_release,
            original_database,
            previous_forecast,
            original_forecast,
        ) = self._install_previous_release()

        bundle_bytes, _ = self._make_bundle(
            forecast_snapshot="2026-12-16"
        )

        with self.assertRaisesRegex(
            ValueError,
            "snapshot date mismatch",
        ):
            self._run_prepare(bundle_bytes)

        self.assertEqual(
            pointer_path.read_bytes(),
            original_pointer,
        )

        self.assertEqual(
            (previous_release / "active_market_prices.duckdb").read_bytes(),
            original_database,
        )

        self.assertEqual(
            previous_forecast.read_bytes(),
            original_forecast,
        )

    def test_database_failure_keeps_previous_release_active(self):
        (
            pointer_path,
            original_pointer,
            previous_release,
            original_database,
            previous_forecast,
            original_forecast,
        ) = self._install_previous_release()

        bundle_bytes, _ = self._make_bundle()

        with patch.object(
            bootstrap,
            "_build_portable_database",
            side_effect=RuntimeError("simulated database failure"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "simulated database failure",
            ):
                self._run_prepare(bundle_bytes)

        self.assertEqual(
            pointer_path.read_bytes(),
            original_pointer,
        )

        self.assertEqual(
            (previous_release / "active_market_prices.duckdb").read_bytes(),
            original_database,
        )

        self.assertEqual(
            previous_forecast.read_bytes(),
            original_forecast,
        )

    def test_unsafe_manifest_path_keeps_previous_release_active(self):
        (
            pointer_path,
            original_pointer,
            previous_release,
            original_database,
            previous_forecast,
            original_forecast,
        ) = self._install_previous_release()

        bundle_bytes, manifest = self._make_bundle()

        manifest["historical_files"] = [
            "../outside.parquet"
        ]

        buffer = io.BytesIO()

        with zipfile.ZipFile(
            buffer,
            "w",
            compression=zipfile.ZIP_STORED,
        ) as archive:
            with zipfile.ZipFile(
                io.BytesIO(bundle_bytes),
                "r",
            ) as original:
                for name in original.namelist():
                    if name == "bundle_manifest.json":
                        continue
                    archive.writestr(name, original.read(name))

            archive.writestr(
                "bundle_manifest.json",
                json.dumps(manifest),
            )

        with self.assertRaises(ValueError):
            self._run_prepare(buffer.getvalue())

        self.assertEqual(
            pointer_path.read_bytes(),
            original_pointer,
        )

        self.assertEqual(
            (previous_release / "active_market_prices.duckdb").read_bytes(),
            original_database,
        )

        self.assertEqual(
            previous_forecast.read_bytes(),
            original_forecast,
        )


if __name__ == "__main__":
    unittest.main()
