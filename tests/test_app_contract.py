from __future__ import annotations

import ast
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = PROJECT_ROOT / "app" / "mandimitra_app.py"


class ApplicationContractTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.source = APP_SOURCE.read_text(encoding="utf-8")
        cls.tree = ast.parse(
            cls.source,
            filename=str(APP_SOURCE),
        )
        cls.function_names = {
            node.name
            for node in ast.walk(cls.tree)
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            )
        }

    def test_all_four_product_pages_are_present(self):
        required_functions = {
            "render_forecast_explorer",
            "render_net_realisation_calculator",
            "render_methodology_page",
            "query_market_peer_history",
        }

        self.assertTrue(
            required_functions.issubset(self.function_names)
        )

        for page in [
            "Historical Market Explorer",
            "Forecast Explorer",
            "Net Realisation Calculator",
            "Methodology & Limitations",
        ]:
            self.assertIn(page, self.source)

    def test_active_database_is_opened_read_only(self):
        self.assertIn("read_only=True", self.source)
        self.assertIn(
            'VIEW_NAME = "active_daily_market_prices"',
            self.source,
        )

    def test_cloud_release_paths_are_used_by_application(self):
        self.assertIn(
            "cloud_release = ensure_cloud_data(",
            self.source,
        )
        self.assertIn(
            "if cloud_release is not None:",
            self.source,
        )
        self.assertIn(
            'DATABASE_PATH = Path(cloud_release["database_path"])',
            self.source,
        )
        self.assertIn(
            'cloud_release["predictions_directory"]',
            self.source,
        )

    def test_local_data_paths_remain_the_default(self):
        self.assertIn(
            "active_market_prices.duckdb",
            self.source,
        )
        self.assertIn(
            '"data" / "processed" / "inference" / "predictions',
            self.source,
        )
        self.assertIn(
            "if cloud_release is not None:",
            self.source,
        )


if __name__ == "__main__":
    unittest.main()
