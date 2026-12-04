from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIRECTORY = PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIRECTORY))

from calculator_logic import calculate_net_realisation  # noqa: E402


class NetRealisationCalculationTests(unittest.TestCase):
    def test_quintal_calculation_with_wastage_fees_and_costs(self):
        result = calculate_net_realisation(
            quantity=10,
            expected_price_per_unit=4000,
            transport_cost=1000,
            other_costs=500,
            commission_percent=2,
            wastage_percent=10,
        )
        self.assertEqual(result["quantity_sold"], 9)
        self.assertEqual(result["gross_sales"], 36000)
        self.assertEqual(result["commission_and_fees"], 720)
        self.assertEqual(result["net_realisation"], 33780)
        self.assertEqual(result["net_per_original_unit"], 3378)
        self.assertTrue(
            math.isclose(result["break_even_price_per_unit"], 1500 / (9 * 0.98))
        )

    def test_equivalent_kg_and_quintal_inputs_produce_same_net(self):
        quintal = calculate_net_realisation(
            quantity=10,
            expected_price_per_unit=4000,
            transport_cost=1000,
            other_costs=500,
            commission_percent=2,
            wastage_percent=10,
        )
        kilogram = calculate_net_realisation(
            quantity=1000,
            expected_price_per_unit=40,
            transport_cost=1000,
            other_costs=500,
            commission_percent=2,
            wastage_percent=10,
        )
        self.assertEqual(quintal["net_realisation"], kilogram["net_realisation"])
        self.assertTrue(
            math.isclose(
                quintal["net_per_original_unit"],
                kilogram["net_per_original_unit"] * 100,
            )
        )

    def test_zero_wastage_and_zero_costs(self):
        result = calculate_net_realisation(
            quantity=5,
            expected_price_per_unit=2500,
        )
        self.assertEqual(result["gross_sales"], 12500)
        self.assertEqual(result["net_realisation"], 12500)
        self.assertEqual(result["break_even_price_per_unit"], 0)

    def test_full_wastage_has_no_break_even_price(self):
        result = calculate_net_realisation(
            quantity=10,
            expected_price_per_unit=100,
            transport_cost=50,
            wastage_percent=100,
        )
        self.assertEqual(result["quantity_sold"], 0)
        self.assertEqual(result["gross_sales"], 0)
        self.assertEqual(result["net_realisation"], -50)
        self.assertIsNone(result["break_even_price_per_unit"])

    def test_invalid_inputs_are_rejected(self):
        invalid_cases = [
            {"quantity": 0},
            {"expected_price_per_unit": -1},
            {"transport_cost": -1},
            {"commission_percent": 101},
            {"wastage_percent": -1},
            {"expected_price_per_unit": float("nan")},
        ]
        for override in invalid_cases:
            inputs = {
                "quantity": 1,
                "expected_price_per_unit": 1,
                "transport_cost": 0,
                "other_costs": 0,
                "commission_percent": 0,
                "wastage_percent": 0,
            }
            inputs.update(override)
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    calculate_net_realisation(**inputs)


if __name__ == "__main__":
    unittest.main()
