from __future__ import annotations

import ast
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "mandimitra_app.py"
EXPECTED_CALLS = {
    "get_database_bounds": 3,
    "get_commodities": 2,
    "get_filter_options": 5,
    "query_market_overview": 1,
    "query_market_peer_history": 1,
    "get_calculator_series_options": 2,
    "get_calculator_market_prices": 1,
}


class AppCacheContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(APP_PATH.read_text(encoding="utf-8-sig"))

    def test_cached_database_functions_accept_a_release_identifier(self):
        definitions = {
            node.name: node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.FunctionDef)
            and node.name in EXPECTED_CALLS
        }

        self.assertEqual(set(definitions), set(EXPECTED_CALLS))

        for name, function in definitions.items():
            self.assertTrue(
                function.args.args,
                f"{name} has no cache-key parameter.",
            )
            self.assertEqual(
                function.args.args[0].arg,
                "data_release_id",
                f"{name} must receive data_release_id as its first parameter.",
            )

            has_cache_decorator = any(
                isinstance(
                    decorator.func if isinstance(decorator, ast.Call) else decorator,
                    ast.Attribute,
                )
                and isinstance(
                    (decorator.func if isinstance(decorator, ast.Call) else decorator).value,
                    ast.Name,
                )
                and (decorator.func if isinstance(decorator, ast.Call) else decorator).value.id == "st"
                and (decorator.func if isinstance(decorator, ast.Call) else decorator).attr == "cache_data"
                for decorator in function.decorator_list
            )
            self.assertTrue(has_cache_decorator, f"{name} is expected to be cached.")

    def test_every_cached_database_call_uses_the_active_release_identifier(self):
        calls = {name: [] for name in EXPECTED_CALLS}
        for node in ast.walk(self.tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in calls
            ):
                calls[node.func.id].append(node)

        for name, expected_count in EXPECTED_CALLS.items():
            self.assertEqual(
                len(calls[name]),
                expected_count,
                f"Unexpected number of call sites for {name}.",
            )
            for call in calls[name]:
                self.assertTrue(call.args, f"A call to {name} has no release identifier.")
                first_argument = call.args[0]
                self.assertIsInstance(first_argument, ast.Name)
                self.assertEqual(first_argument.id, "DATA_RELEASE_ID")


if __name__ == "__main__":
    unittest.main()
