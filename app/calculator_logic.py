"""Pure calculation helpers for MandiMitra's net-realisation calculator.

The module deliberately has no Streamlit or database dependency so that the
financial arithmetic can be tested independently of the application UI.
"""

from __future__ import annotations

from math import isfinite


def calculate_net_realisation(
    *,
    quantity: float,
    expected_price_per_unit: float,
    transport_cost: float = 0.0,
    other_costs: float = 0.0,
    commission_percent: float = 0.0,
    wastage_percent: float = 0.0,
) -> dict[str, float | None]:
    """Calculate estimated proceeds using one consistent quantity/price unit.

    ``quantity`` and ``expected_price_per_unit`` must use matching units, e.g.
    kg with ₹/kg or quintals with ₹/quintal. Commission is charged on gross
    sales after wastage. Transport and other costs are entered as total rupees.
    """
    values = {
        "quantity": quantity,
        "expected_price_per_unit": expected_price_per_unit,
        "transport_cost": transport_cost,
        "other_costs": other_costs,
        "commission_percent": commission_percent,
        "wastage_percent": wastage_percent,
    }
    for name, value in values.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number.") from exc
        if not isfinite(numeric):
            raise ValueError(f"{name} must be finite.")
        values[name] = numeric

    quantity = float(values["quantity"])
    expected_price_per_unit = float(values["expected_price_per_unit"])
    transport_cost = float(values["transport_cost"])
    other_costs = float(values["other_costs"])
    commission_percent = float(values["commission_percent"])
    wastage_percent = float(values["wastage_percent"])

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")
    if expected_price_per_unit < 0:
        raise ValueError("Expected price cannot be negative.")
    if transport_cost < 0 or other_costs < 0:
        raise ValueError("Costs cannot be negative.")
    if not 0 <= commission_percent <= 100:
        raise ValueError("Commission must be between 0% and 100%.")
    if not 0 <= wastage_percent <= 100:
        raise ValueError("Wastage must be between 0% and 100%.")

    quantity_lost = quantity * wastage_percent / 100.0
    quantity_sold = quantity - quantity_lost
    gross_sales = quantity_sold * expected_price_per_unit
    fees = gross_sales * commission_percent / 100.0
    net_realisation = gross_sales - fees - transport_cost - other_costs
    net_per_original_unit = net_realisation / quantity

    after_commission_sold_units = quantity_sold * (1.0 - commission_percent / 100.0)
    break_even_price = (
        (transport_cost + other_costs) / after_commission_sold_units
        if after_commission_sold_units > 0
        else None
    )
    calculated_values = [
        quantity_lost,
        quantity_sold,
        gross_sales,
        fees,
        net_realisation,
        net_per_original_unit,
    ]
    if break_even_price is not None:
        calculated_values.append(break_even_price)
    if not all(isfinite(value) for value in calculated_values):
        raise ValueError("These inputs produce a result outside the supported numeric range.")

    return {
        "quantity": quantity,
        "quantity_lost": quantity_lost,
        "quantity_sold": quantity_sold,
        "gross_sales": gross_sales,
        "commission_and_fees": fees,
        "transport_cost": transport_cost,
        "other_costs": other_costs,
        "net_realisation": net_realisation,
        "net_per_original_unit": net_per_original_unit,
        "break_even_price_per_unit": break_even_price,
    }
