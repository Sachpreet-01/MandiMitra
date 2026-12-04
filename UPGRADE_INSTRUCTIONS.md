# MandiMitra app upgrade

This upgrade adds two pages to the current MandiMitra application:

- **Net Realisation Calculator**: compares two to five markets using user-entered selling prices, transport costs, other costs, commission and wastage assumptions. Historical prices are editable defaults only.
- **Methodology & Limitations**: documents the active daily data, peer-comparison rule, forecasting task, held-out WAPE results and limits of the calculator and forecasts.

The existing Historical Market Explorer and Forecast Explorer code is retained. The legacy `app/streamlit_app.py`, source data, DuckDB database, model archives, notebooks, API key and ingestion scripts are not modified.

## Files in this bundle

```text
app/
  mandimitra_app.py       # replace the current file with this version
  calculator_logic.py     # add this new helper beside the app

tests/
  test_net_realisation.py # independent arithmetic tests
```

## Apply it safely in Windows PowerShell

Run these commands from the project root (`Mandimitra_v2`):

```powershell
Copy-Item app\mandimitra_app.py app\mandimitra_app_backup_20261204.py
```

Extract this bundle into the project root, allowing it to replace `app\mandimitra_app.py` and add `app\calculator_logic.py` plus `tests\test_net_realisation.py`.

Then run the tests:

```powershell
python -m unittest discover -s tests -p "test_net_realisation.py" -v
```

Launch the app:

```powershell
python -m streamlit run app/mandimitra_app.py
```

The Workspace sidebar should now contain four pages:

1. Historical Market Explorer
2. Forecast Explorer
3. Net Realisation Calculator
4. Methodology & Limitations

## Rollback

To restore the previous app, stop Streamlit and run:

```powershell
Copy-Item app\mandimitra_app_backup_20261204.py app\mandimitra_app.py -Force
```

The additional `calculator_logic.py` and test file can remain in the project; the old app does not import them.

## Calculation rules

- Quantity sold = quantity available × (1 − wastage percentage).
- Gross sales = quantity sold × expected price per matching unit.
- Commission and fees = gross sales × commission percentage.
- Estimated net = gross sales − commission and fees − transport − other costs.

Enter both quantity and price in matching units (kg with ₹/kg, or quintal with ₹/quintal). Costs are total rupees for the entire lot. This is a scenario calculator, not a guarantee of sale price or profit.

## Validation performed for this bundle

The calculation helper was compiled and its five independent unit-test cases passed in the build environment. The full Streamlit page was syntax-checked. A full UI/database launch test was not possible in the build environment because Streamlit and DuckDB are not installed there; run the launch command above inside the project's existing `.venv` to verify against the local database.
