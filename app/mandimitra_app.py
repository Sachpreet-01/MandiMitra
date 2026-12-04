from __future__ import annotations

from datetime import date, timedelta
from hashlib import sha1
from math import isfinite
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calculator_logic import calculate_net_realisation  # noqa: E402


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling"
    / "active_market_prices.duckdb"
)
VIEW_NAME = "active_daily_market_prices"
PREDICTIONS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "inference" / "predictions"
)
PAGE_TITLE = "MandiMitra | Agricultural Market Intelligence"

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;700&family=Manrope:wght@400;500;600;700;800&display=swap');
        :root {
            --mm-paper: #F6F1E7;
            --mm-card: #FFFDF8;
            --mm-ink: #1F2A24;
            --mm-deep: #123D2E;
            --mm-green: #1F5D46;
            --mm-leaf: #3E8E63;
            --mm-gold: #D49A1E;
            --mm-muted: #526257;
            --mm-line: #DED5C4;
            --mm-red: #B74735;
        }
        html, body, .stApp {
            font-family: 'Manrope', 'Segoe UI', system-ui, sans-serif;
            color: var(--mm-ink);
        }
        .stApp {
            background: radial-gradient(900px 420px at 92% -8%, rgba(212,154,30,.12), transparent 60%),
                        radial-gradient(700px 380px at -5% 12%, rgba(62,142,99,.09), transparent 60%),
                        var(--mm-paper);
        }
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }
        [data-testid="stSidebar"] {
            background: #F0E9DC;
            border-right: 1px solid var(--mm-line);
        }
        [data-testid="stMetric"] {
            background: var(--mm-card);
            border: 1px solid var(--mm-line);
            border-radius: 15px;
            padding: 14px 16px;
            min-height: 108px;
            box-shadow: 0 10px 24px -22px rgba(18,61,46,.55);
        }
        [data-testid="stMetricLabel"] { color: #46564B !important; font-weight: 700; }
        [data-testid="stMetricValue"] { color: var(--mm-deep) !important; }
        [data-testid="stCaptionContainer"] { color: var(--mm-muted) !important; }
        .mm-hero {
            background: linear-gradient(118deg, #0F3528 0%, #1F5D46 65%, #2F7D5B 100%);
            border-radius: 22px;
            padding: 30px 34px;
            margin: .2rem 0 1rem;
            color: #FFF9EA;
            box-shadow: 0 24px 48px -30px rgba(18,61,46,.75);
        }
        .mm-eyebrow {
            color: #F4C75E;
            font-size: .72rem;
            font-weight: 800;
            letter-spacing: .2em;
            text-transform: uppercase;
        }
        .mm-title {
            color: #FFF9EA;
            font-family: 'Fraunces', Georgia, serif;
            font-size: 2.9rem;
            font-weight: 700;
            line-height: 1.1;
            margin: .25rem 0 .45rem;
        }
        .mm-copy {
            color: #F1F5ED;
            font-size: .98rem;
            line-height: 1.55;
            max-width: 900px;
            margin-bottom: .9rem;
        }
        .mm-chip {
            display: inline-block;
            margin: 0 .4rem .25rem 0;
            padding: 6px 12px;
            border: 1px solid rgba(255,255,255,.26);
            border-radius: 999px;
            color: #FFFFFF;
            background: rgba(255,255,255,.12);
            font-size: .75rem;
            font-weight: 700;
        }
        .mm-kicker {
            color: #986A08;
            font-size: .7rem;
            font-weight: 800;
            letter-spacing: .19em;
            text-transform: uppercase;
            margin-top: 1.55rem;
        }
        .mm-section-title {
            color: var(--mm-deep);
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.8rem;
            font-weight: 700;
            margin: .1rem 0 .25rem;
        }
        .mm-description { color: var(--mm-muted); font-size: .91rem; margin-bottom: .75rem; }
        .mm-callout {
            background: rgba(255,253,248,.94);
            border: 1px solid var(--mm-line);
            border-left: 5px solid var(--mm-green);
            border-radius: 0 12px 12px 0;
            padding: 12px 16px;
            margin: .6rem 0 1rem;
            color: var(--mm-ink);
            font-size: .91rem;
            line-height: 1.55;
        }
        .mm-callout.gold { border-left-color: var(--mm-gold); }
        .mm-callout.red { border-left-color: var(--mm-red); }
        .stApp [data-testid="stVegaLiteChart"],
        .stApp [data-testid="stDataFrame"] {
            background: var(--mm-card);
            border: 1px solid var(--mm-line);
            border-radius: 14px;
            overflow: hidden;
        }
        .stApp .stButton > button,
        .stApp .stDownloadButton > button {
            background: var(--mm-green);
            color: #FFFFFF;
            border: 1px solid var(--mm-green);
            border-radius: 9px;
            font-weight: 700;
        }
        .stApp .stButton > button:hover,
        .stApp .stDownloadButton > button:hover {
            background: var(--mm-deep);
            color: #FFFFFF;
        }
        @media (max-width: 850px) {
            .mm-hero { padding: 24px 22px; }
            .mm-title { font-size: 2.3rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATABASE HELPERS
# ============================================================


def open_database() -> duckdb.DuckDBPyConnection:
    """Open the active DuckDB database in read-only mode."""
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Active MandiMitra database was not found: {DATABASE_PATH}"
        )
    return duckdb.connect(str(DATABASE_PATH), read_only=True)


def query_dataframe(
    sql: str,
    parameters: list[Any] | tuple[Any, ...] | None = None,
) -> pd.DataFrame:
    """Run a parameterized query and close its connection."""
    connection = open_database()
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(sql, list(parameters or []))
            return cursor.fetchdf()
        finally:
            cursor.close()
    finally:
        connection.close()


@st.cache_data(ttl=600, show_spinner=False)
def get_database_bounds() -> tuple[date, date, int]:
    result = query_dataframe(
        f"""
        SELECT
            MIN(Arrival_Date) AS first_date,
            MAX(Arrival_Date) AS latest_date,
            COUNT(*) AS total_rows
        FROM {VIEW_NAME}
        """
    )
    if result.empty or pd.isna(result.loc[0, "latest_date"]):
        raise RuntimeError("The active market-price view is empty.")

    return (
        pd.Timestamp(result.loc[0, "first_date"]).date(),
        pd.Timestamp(result.loc[0, "latest_date"]).date(),
        int(result.loc[0, "total_rows"]),
    )


@st.cache_data(ttl=600, show_spinner=False, max_entries=256)
def get_filter_options(
    column: str,
    commodity: str,
    state: str | None = None,
    district: str | None = None,
    market: str | None = None,
) -> list[str]:
    """Return distinct values for an approved filter column."""
    allowed_columns = {
        "Canonical_Commodity", "State", "District", "Market", "Variety", "Grade"
    }
    if column not in allowed_columns:
        raise ValueError(f"Unsupported filter column: {column}")

    conditions = [
        "Canonical_Commodity = ?",
        "Modal_Price IS NOT NULL",
    ]
    parameters: list[Any] = [commodity]

    for field, value in [
        ("State", state),
        ("District", district),
        ("Market", market),
    ]:
        if value is not None:
            conditions.append(f"{field} = ?")
            parameters.append(value)

    result = query_dataframe(
        f"""
        SELECT DISTINCT {column} AS value
        FROM {VIEW_NAME}
        WHERE {' AND '.join(conditions)}
          AND {column} IS NOT NULL
        ORDER BY value
        """,
        parameters,
    )
    return result["value"].astype(str).tolist()


def build_filter_query(
    commodity: str,
    state: str | None,
    district: str | None,
    market: str | None,
    variety: str | None,
    grade: str | None,
    start_date: date,
    end_date: date,
    eligible_only: bool,
) -> tuple[str, list[Any]]:
    conditions = [
        "Canonical_Commodity = ?",
        "Arrival_Date BETWEEN ? AND ?",
        "Modal_Price IS NOT NULL",
    ]
    parameters: list[Any] = [commodity, start_date, end_date]

    for column, value in [
        ("State", state),
        ("District", district),
        ("Market", market),
        ("Variety", variety),
        ("Grade", grade),
    ]:
        if value is not None:
            conditions.append(f"{column} = ?")
            parameters.append(value)

    if eligible_only:
        conditions.append("Forecast_Target_Eligible = TRUE")

    return " AND ".join(conditions), parameters


@st.cache_data(ttl=300, show_spinner="Calculating same-day peer prices...", max_entries=24)
def query_market_peer_history(
    where_clause: str,
    query_parameters: tuple[Any, ...],
    selected_state: str,
    selected_district: str,
    selected_market: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Compare one selected mandi with same-state and all-India peers.

    Both peer groups match exact commodity, variety, grade and arrival date.
    The selected physical market (state + district + market) is excluded from
    both groups. Each benchmark requires at least three distinct other markets.
    Every peer observation must be eligible, positive, finite and non-conflicted
    according to the active view's Forecast_Target_Eligible flag.
    """
    sql = f"""
    WITH selected_rows AS (
        SELECT
            Canonical_Commodity,
            State,
            District,
            Market,
            Variety,
            Grade,
            Arrival_Date,
            Modal_Price,
            Forecast_Target_Eligible,
            Price_Quality_Status,
            Has_Modal_Price_Conflict,
            Has_Range_Disagreement
        FROM {VIEW_NAME}
        WHERE {where_clause}
          AND State = ?
          AND District = ?
          AND Market = ?
    ),
    selected_peer_keys AS (
        SELECT DISTINCT
            Canonical_Commodity,
            Variety,
            Grade,
            Arrival_Date
        FROM selected_rows
    ),
    peer_group_stats AS (
        SELECT
            k.Canonical_Commodity,
            k.Variety,
            k.Grade,
            k.Arrival_Date,
            MEDIAN(d.Modal_Price) FILTER (
                WHERE d.State = ?
            ) AS Raw_State_Peer_Median_Price,
            COUNT(DISTINCT (d.State, d.District, d.Market)) FILTER (
                WHERE d.State = ?
            ) AS State_Peer_Market_Count,
            MEDIAN(d.Modal_Price) AS Raw_National_Peer_Median_Price,
            COUNT(DISTINCT (d.State, d.District, d.Market)) AS National_Peer_Market_Count
        FROM selected_peer_keys AS k
        INNER JOIN {VIEW_NAME} AS d
            ON d.Canonical_Commodity = k.Canonical_Commodity
           AND d.Variety = k.Variety
           AND d.Grade = k.Grade
           AND d.Arrival_Date = k.Arrival_Date
        WHERE d.Forecast_Target_Eligible = TRUE
          AND d.Modal_Price IS NOT NULL
          AND d.Modal_Price > 0
          AND isfinite(d.Modal_Price)
          AND d.Arrival_Date BETWEEN ? AND ?
          AND NOT (
              d.State = ?
              AND d.District = ?
              AND d.Market = ?
          )
        GROUP BY
            k.Canonical_Commodity,
            k.Variety,
            k.Grade,
            k.Arrival_Date
    )
    SELECT
        s.*,
        CASE
            WHEN p.State_Peer_Market_Count >= 3
            THEN p.Raw_State_Peer_Median_Price
            ELSE NULL
        END AS State_Peer_Median_Price,
        COALESCE(p.State_Peer_Market_Count, 0) AS State_Peer_Market_Count,
        CASE
            WHEN p.National_Peer_Market_Count >= 3
            THEN p.Raw_National_Peer_Median_Price
            ELSE NULL
        END AS National_Peer_Median_Price,
        COALESCE(p.National_Peer_Market_Count, 0) AS National_Peer_Market_Count,
        CASE
            WHEN s.Forecast_Target_Eligible = TRUE
             AND s.Modal_Price > 0
             AND isfinite(s.Modal_Price)
             AND p.State_Peer_Market_Count >= 3
             AND p.Raw_State_Peer_Median_Price > 0
            THEN 100.0 * (s.Modal_Price / p.Raw_State_Peer_Median_Price - 1)
            ELSE NULL
        END AS State_Premium_Discount_Pct,
        CASE
            WHEN s.Forecast_Target_Eligible = TRUE
             AND s.Modal_Price > 0
             AND isfinite(s.Modal_Price)
             AND p.National_Peer_Market_Count >= 3
             AND p.Raw_National_Peer_Median_Price > 0
            THEN 100.0 * (s.Modal_Price / p.Raw_National_Peer_Median_Price - 1)
            ELSE NULL
        END AS National_Premium_Discount_Pct
    FROM selected_rows AS s
    LEFT JOIN peer_group_stats AS p
        ON p.Canonical_Commodity = s.Canonical_Commodity
       AND p.Variety = s.Variety
       AND p.Grade = s.Grade
       AND p.Arrival_Date = s.Arrival_Date
    ORDER BY s.Arrival_Date
    """

    # Parameter order follows the placeholder order in the SQL text.
    parameters = list(query_parameters) + [
        selected_state,
        selected_district,
        selected_market,
        selected_state,
        selected_state,
        start_date,
        end_date,
        selected_state,
        selected_district,
        selected_market,
    ]
    frame = query_dataframe(sql, parameters)
    if not frame.empty:
        frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"])
    return frame


# ============================================================
# PRESENTATION HELPERS
# ============================================================


def section(kicker: str, title: str, description: str = "") -> None:
    st.markdown(
        f'<div class="mm-kicker">{kicker}</div>'
        f'<div class="mm-section-title">{title}</div>'
        + (f'<div class="mm-description">{description}</div>' if description else ""),
        unsafe_allow_html=True,
    )


def rupees(value: Any, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"₹{float(value):,.{decimals}f}"


def csv_download(frame: pd.DataFrame, filename: str, key: str, label: str) -> None:
    st.download_button(
        label,
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def format_market_label(state: str, district: str, market: str) -> str:
    return f"{market} · {district}, {state}"


def metric_percentage(value: float | None) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:+.2f}%"


def percentage_above_median(frame: pd.DataFrame, column: str) -> float | None:
    valid = frame[column].dropna()
    if valid.empty:
        return None
    return float((valid > 0).mean() * 100)


# ============================================================
# NET REALISATION CALCULATOR
# ============================================================

@st.cache_data(ttl=300, show_spinner=False, max_entries=128)
def get_calculator_series_options(
    commodity: str,
    column: str,
    variety: str | None = None,
) -> list[str]:
    """Return eligible variety/grade choices for the calculator."""
    if column not in {"Variety", "Grade"}:
        raise ValueError(f"Unsupported calculator field: {column}")
    conditions = [
        "Canonical_Commodity = ?",
        "Forecast_Target_Eligible = TRUE",
        "Modal_Price IS NOT NULL",
        "Modal_Price > 0",
        "isfinite(Modal_Price)",
        f"{column} IS NOT NULL",
    ]
    parameters: list[Any] = [commodity]
    if column == "Grade" and variety is not None:
        conditions.append("Variety = ?")
        parameters.append(variety)
    result = query_dataframe(
        f"""
        SELECT DISTINCT {column} AS value
        FROM {VIEW_NAME}
        WHERE {' AND '.join(conditions)}
        ORDER BY value
        """,
        parameters,
    )
    return result["value"].astype(str).tolist()


@st.cache_data(ttl=300, show_spinner="Loading latest eligible market prices...", max_entries=128)
def get_calculator_market_prices(
    commodity: str,
    variety: str,
    grade: str,
) -> pd.DataFrame:
    """Get the latest eligible positive modal price for each physical mandi."""
    frame = query_dataframe(
        f"""
        SELECT
            State,
            District,
            Market,
            Arrival_Date,
            Modal_Price
        FROM {VIEW_NAME}
        WHERE Canonical_Commodity = ?
          AND Variety = ?
          AND Grade = ?
          AND Forecast_Target_Eligible = TRUE
          AND Modal_Price IS NOT NULL
          AND Modal_Price > 0
          AND isfinite(Modal_Price)
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY State, District, Market
            ORDER BY Arrival_Date DESC
        ) = 1
        ORDER BY State, District, Market
        """,
        [commodity, variety, grade],
    )
    if frame.empty:
        return frame
    frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
    for column in ["State", "District", "Market"]:
        frame[column] = frame[column].astype(str)
    frame["Label"] = (
        frame["Market"] + " · " + frame["District"] + ", " + frame["State"]
    )
    return frame.sort_values("Label").reset_index(drop=True)


def render_net_realisation_calculator() -> None:
    """Compare estimated proceeds across markets using user-entered assumptions."""
    st.markdown(
        """
        <div class="mm-hero">
          <div class="mm-eyebrow">Market-to-market selling cost comparison</div>
          <div class="mm-title">Net Realisation Calculator</div>
          <div class="mm-copy">Estimate what may remain after wastage, commission, transport and other costs.
          Historical modal prices are starting references only. You control every expected price and cost input.</div>
          <span class="mm-chip">2–5 market comparison</span>
          <span class="mm-chip">Editable price assumptions</span>
          <span class="mm-chip">Cost and wastage breakdown</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        _, latest_available_date, _ = get_database_bounds()
    except Exception as exc:
        st.error("The calculator could not read the active market database.")
        st.exception(exc)
        return

    commodity_frame = query_dataframe(
        f"""
        SELECT DISTINCT Canonical_Commodity AS value
        FROM {VIEW_NAME}
        WHERE Canonical_Commodity IS NOT NULL
        ORDER BY value
        """
    )
    commodities = commodity_frame["value"].dropna().astype(str).tolist()
    if not commodities:
        st.warning("No commodities are available in the active database.")
        return

    st.subheader("1. Choose the produce")
    commodity = st.selectbox("Commodity", commodities, key="calc_commodity")
    varieties = get_calculator_series_options(commodity, "Variety")
    if not varieties:
        st.info("No eligible variety records are available for this commodity.")
        return
    variety = st.selectbox("Variety", varieties, key=f"calc_variety_{commodity}")
    grades = get_calculator_series_options(commodity, "Grade", variety=variety)
    if not grades:
        st.info("No eligible grade records are available for this variety.")
        return
    grade = st.selectbox("Grade", grades, key=f"calc_grade_{commodity}_{variety}")

    latest = get_calculator_market_prices(commodity, variety, grade)
    if latest.empty:
        st.info("No eligible positive market prices were found for this exact produce selection.")
        return

    st.caption(
        f"Price references come from the latest eligible observation per market in the active database, "
        f"whose latest available arrival date is {latest_available_date:%d %b %Y}. "
        "They are not live quotes."
    )

    st.subheader("2. Set quantity and choose markets")
    unit = st.radio(
        "Units for quantity and price",
        ["Quintal (100 kg)", "Kilogram"],
        horizontal=True,
        key="calc_unit",
    )
    per_kg = unit == "Kilogram"
    unit_word = "kg" if per_kg else "quintal"
    quantity = st.number_input(
        f"Quantity available ({unit_word})",
        min_value=0.01,
        value=1000.0 if per_kg else 10.0,
        step=50.0 if per_kg else 1.0,
        format="%.2f",
        key=f"calc_quantity_{unit_word}",
    )

    state_options = ["All India"] + sorted(latest["State"].unique().tolist())
    state_filter = st.selectbox(
        "Narrow markets by state",
        state_options,
        key=f"calc_state_filter_{commodity}_{variety}_{grade}",
    )
    market_pool = latest if state_filter == "All India" else latest.loc[latest["State"] == state_filter]
    available_labels = market_pool["Label"].tolist()
    chosen_markets = st.multiselect(
        "Choose two to five markets to compare",
        available_labels,
        max_selections=5,
        key="calc_selected_markets_" + sha1(
            f"{commodity}|{variety}|{grade}|{state_filter}".encode("utf-8")
        ).hexdigest()[:12],
        help="Choose markets that are realistic options for your produce and transport situation.",
    )
    if len(chosen_markets) < 2:
        st.info("Select at least two markets to calculate and compare net realisation.")
        return

    market_selection_token = sha1("|".join(chosen_markets).encode("utf-8")).hexdigest()[:12]
    reference_market = st.selectbox(
        "Reference market for the comparison",
        chosen_markets,
        key=f"calc_reference_market_{market_selection_token}",
        help="All market differences will be measured against this market's estimated net realisation.",
    )

    st.subheader("3. Enter expected prices and costs for each market")
    st.caption(
        f"Historical modal prices are shown in ₹/{unit_word} as editable starting values. "
        "Enter the price you realistically expect to receive, not simply the highest number on screen."
    )

    result_rows: list[dict[str, Any]] = []
    for label in chosen_markets:
        market_record = latest.loc[latest["Label"] == label].iloc[0]
        historical_price_per_quintal = float(market_record["Modal_Price"])
        historical_price = (
            historical_price_per_quintal / 100.0 if per_kg else historical_price_per_quintal
        )
        report_date = pd.Timestamp(market_record["Arrival_Date"]).date()
        age_days = (latest_available_date - report_date).days
        if age_days < 0:
            age_days = 0
        input_key = sha1(
            f"{commodity}|{variety}|{grade}|{unit_word}|{label}|{report_date.isoformat()}".encode("utf-8")
        ).hexdigest()[:16]

        with st.expander(label, expanded=True):
            note = (
                f"Latest eligible historical modal price: {rupees(historical_price_per_quintal, 2)} "
                f"per quintal, reported {report_date:%d %b %Y}."
            )
            if age_days > 30:
                note += f" This observation is {age_days} days behind the database end date. Treat it as stale."
                st.warning(note)
            else:
                st.caption(note)

            a, b, c = st.columns(3)
            expected_price = a.number_input(
                f"Expected selling price (₹/{unit_word})",
                min_value=0.0,
                value=round(historical_price, 2),
                step=1.0 if per_kg else 50.0,
                format="%.2f",
                key=f"calc_price_{input_key}",
            )
            transport_cost = b.number_input(
                "Transport cost (total ₹)",
                min_value=0.0,
                value=0.0,
                step=100.0,
                key=f"calc_transport_{input_key}",
            )
            other_costs = c.number_input(
                "Loading, packing and other costs (total ₹)",
                min_value=0.0,
                value=0.0,
                step=100.0,
                key=f"calc_other_{input_key}",
            )
            d, e = st.columns(2)
            commission_percent = d.number_input(
                "Commission and fees (% of sales)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.5,
                key=f"calc_commission_{input_key}",
            )
            wastage_percent = e.number_input(
                "Wastage / unsold quantity (%)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=1.0,
                key=f"calc_wastage_{input_key}",
            )

        calculation = calculate_net_realisation(
            quantity=float(quantity),
            expected_price_per_unit=float(expected_price),
            transport_cost=float(transport_cost),
            other_costs=float(other_costs),
            commission_percent=float(commission_percent),
            wastage_percent=float(wastage_percent),
        )
        result_rows.append(
            {
                "Market": label,
                "State": market_record["State"],
                "District": market_record["District"],
                "Market name": market_record["Market"],
                "Historical modal price (₹/quintal)": historical_price_per_quintal,
                "Price reference date": report_date.isoformat(),
                "Reference age (days)": age_days,
                f"Expected price (₹/{unit_word})": float(expected_price),
                f"Quantity available ({unit_word})": float(quantity),
                f"Quantity estimated lost ({unit_word})": calculation["quantity_lost"],
                f"Quantity estimated sold ({unit_word})": calculation["quantity_sold"],
                "Gross sales after wastage (₹)": calculation["gross_sales"],
                "Commission and fees (₹)": calculation["commission_and_fees"],
                "Transport cost (₹)": calculation["transport_cost"],
                "Other costs (₹)": calculation["other_costs"],
                "Estimated net realisation (₹)": calculation["net_realisation"],
                f"Net per original {unit_word} (₹)": calculation["net_per_original_unit"],
                f"Break-even selling price (₹/{unit_word})": calculation["break_even_price_per_unit"],
                "Commission (%)": float(commission_percent),
                "Wastage (%)": float(wastage_percent),
            }
        )

    results = pd.DataFrame(result_rows)
    net_column = "Estimated net realisation (₹)"
    per_unit_column = f"Net per original {unit_word} (₹)"
    reference_net = float(results.loc[results["Market"] == reference_market, net_column].iloc[0])
    results["Difference vs reference market (₹)"] = results[net_column] - reference_net
    results = results.sort_values(net_column, ascending=False).reset_index(drop=True)
    results.insert(0, "Rank by estimated net", range(1, len(results) + 1))

    st.divider()
    st.subheader("4. Compare estimated net realisation")
    best = results.iloc[0]
    if float(best[net_column]) > 0:
        st.success(
            f"Highest estimated net under the assumptions entered: **{best['Market']}**. "
            "This is a calculation result, not a recommendation to travel or sell there."
        )
    else:
        st.warning("Every selected market has a non-positive estimated net under the entered assumptions.")

    best_columns = st.columns(3)
    best_columns[0].metric("Highest estimated net", rupees(best[net_column], 2))
    best_columns[1].metric(f"Net per original {unit_word}", rupees(best[per_unit_column], 2))
    if len(results) > 1:
        second = results.iloc[1]
        best_columns[2].metric("Lead over next market", rupees(float(best[net_column] - second[net_column]), 2))
    else:
        best_columns[2].metric("Lead over next market", "n/a")

    st.caption(
        f"Reference: {reference_market}. Positive differences mean a higher estimated net than the reference; "
        "negative differences mean a lower estimated net."
    )

    display_results = results.copy()
    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True,
        column_config={
            net_column: st.column_config.NumberColumn(format="₹%.2f"),
            per_unit_column: st.column_config.NumberColumn(format="₹%.2f"),
            "Gross sales after wastage (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Commission and fees (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Transport cost (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Other costs (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Difference vs reference market (₹)": st.column_config.NumberColumn(format="₹%.2f"),
        },
    )

    chart_frame = results.set_index("Market")[[net_column]]
    st.bar_chart(chart_frame, y=net_column, use_container_width=True)

    file_slug = "_".join(
        re.sub(r"[^a-z0-9_-]+", "_", value.lower()).strip("_")
        for value in [commodity, variety, grade]
    )
    csv_download(
        display_results,
        f"mandimitra_net_realisation_{file_slug}.csv",
        "calculator_results_csv",
        "Download NET REALISATION COMPARISON CSV",
    )

    with st.expander("How this calculator works and what it leaves out"):
        st.markdown(
            f"""
            - **Quantity sold** = quantity available × (1 − wastage percentage).
            - **Gross sales** = quantity sold × expected selling price per {unit_word}.
            - **Commission and fees** = gross sales × commission percentage.
            - **Estimated net realisation** = gross sales − commission and fees − transport − other costs.
            - **Net per original unit** divides estimated net by the quantity you started with, including the quantity assumed lost.
            - The break-even price is the expected price per unit needed to cover the fixed transport and other costs after wastage and commission. It is not a target market price.
            - Historical modal prices only prefill the expected-price inputs. You can and should replace them with a realistic estimate for your own produce and negotiation.
            - The calculator does not know your crop's actual quality, grade acceptance, buyer demand, distance, fuel changes, labour arrangements, taxes or bargaining outcome unless you include those amounts in the inputs.
            - A higher estimated net does not guarantee that the market is reachable, accepts your produce or will pay the entered price. Compare realistic travel and selling options.
            """
        )


# ============================================================
# METHODOLOGY AND LIMITATIONS
# ============================================================

def render_methodology_page() -> None:
    """Explain data provenance, calculations, forecasting and limitations."""
    st.markdown(
        """
        <div class="mm-hero">
          <div class="mm-eyebrow">Transparency and responsible interpretation</div>
          <div class="mm-title">Methodology & Limitations</div>
          <div class="mm-copy">How MandiMitra builds historical market comparisons, prepares saved forecasts,
          and estimates net proceeds. This page documents what the system does and what it cannot promise.</div>
          <span class="mm-chip">Data provenance</span>
          <span class="mm-chip">Forecast evaluation</span>
          <span class="mm-chip">Calculation assumptions</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        first_date, latest_date, total_rows = get_database_bounds()
        status_columns = st.columns(3)
        status_columns[0].metric("Active database begins", first_date.strftime("%d %b %Y"))
        status_columns[1].metric("Latest available arrival date", latest_date.strftime("%d %b %Y"))
        status_columns[2].metric("Conflict-aware daily rows", f"{total_rows:,}")
    except Exception as exc:
        st.warning("The active database status could not be loaded. The methodology notes below remain available.")

    section(
        "DATA SOURCE AND REFRESH",
        "Historical government market-price reports",
        "MandiMitra uses daily agricultural market price observations published through India's data.gov.in / AGMARKNET reporting system.",
    )
    st.markdown(
        """
        - The active database contains finalized daily market observations, including commodity, state, district, market, variety, grade, arrival date and reported minimum, maximum and modal prices.
        - Source observations are normalized and reconciled into a conflict-aware daily market view. Conflicting price tuples and price-range disagreements are retained as quality flags rather than silently treated as clean observations.
        - The application reads the active DuckDB view in read-only mode. Opening a page does not edit the source data, download new records, train a model or run inference.
        - The daily update process is an operator-run pipeline. A successful refresh updates the active database and separate forecast artifacts; it is not an intraday or continuous price feed.
        - A market's most recent report can be older than the database's overall latest date. Always inspect the observation date and age shown beside an estimate.
        """
    )

    section("HISTORICAL MARKET EXPLORER", "How peer comparisons are calculated")
    st.markdown(
        """
        For each selected arrival date, MandiMitra matches the **same canonical commodity, variety and grade** across other reporting markets.

        - The selected physical mandi is identified by State + District + Market and excluded from its own peer group.
        - The same-state benchmark uses other eligible physical markets in the selected state.
        - The all-India benchmark uses other eligible physical markets across India, including the selected state but excluding the selected mandi.
        - A peer median is displayed only when at least **three distinct other physical markets** have eligible, positive and finite modal prices on that exact date.
        - Premium / discount = (selected mandi modal price ÷ peer median − 1) × 100.
        - A premium is a price difference against reported peers. It is not profit, a predicted price movement or a net-realisation estimate.
        """
    )

    section("FORECAST EXPLORER", "Same-market modal-price forecasting")
    st.markdown(
        """
        The forecasting task estimates the future modal price for the **same exact market series**:
        canonical commodity + state + district + market + variety + grade.

        Separate LightGBM models are used for 1-, 3- and 7-calendar-day horizons. The models predict log relative movement from the origin modal price; the estimate is reconstructed as:

        `origin modal price × exp(predicted relative movement)`

        Model outputs are saved in dated Parquet archives. The Forecast Explorer filters and displays these saved rows; it does not recalculate forecasts when the page opens. Outputs are point estimates, not prediction intervals.

        The selected modelling population requires a recent eligible observation (no more than 30 days old) and a 90th-percentile reporting gap of no more than 7 days. Within that population, reporting tiers use the count of eligible observations in the previous 365 days: **Limited** (30–89), **Standard** (90–179) and **Strong** (180 or more). A tier is a description of reporting coverage, not a probability, confidence score or guarantee of forecast accuracy. Rows with categories not represented in the saved model vocabularies are flagged because their estimates may be less reliable.
        """
    )

    performance = pd.DataFrame(
        [
            {"Horizon": "1 day", "Persistence WAPE": 5.0866, "LightGBM WAPE": 5.0579, "Relative WAPE improvement": 0.565},
            {"Horizon": "3 days", "Persistence WAPE": 7.4264, "LightGBM WAPE": 7.3795, "Relative WAPE improvement": 0.631},
            {"Horizon": "7 days", "Persistence WAPE": 9.7987, "LightGBM WAPE": 9.8246, "Relative WAPE improvement": -0.264},
        ]
    )
    st.markdown("#### Final held-out test performance")
    st.caption("Weighted absolute percentage error (WAPE, %) against a persistence baseline that carries the origin price forward unchanged.")
    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Persistence WAPE": st.column_config.NumberColumn(format="%.4f%%"),
            "LightGBM WAPE": st.column_config.NumberColumn(format="%.4f%%"),
            "Relative WAPE improvement": st.column_config.NumberColumn(format="%+.3f%%"),
        },
    )
    st.warning(
        "The model's WAPE was slightly better than persistence at 1 and 3 days, but slightly worse at 7 days. "
        "The improvement is modest. MandiMitra does not claim that every horizon or every market is more accurate than the baseline."
    )

    section("NET REALISATION CALCULATOR", "User-controlled assumptions, not a profit promise")
    st.markdown(
        """
        The calculator starts with the latest eligible historical modal price for each selected market and exact commodity/variety/grade. The user can edit each expected price and enter quantity, commission, wastage, transport and other costs.

        - Quantity sold = quantity available × (1 − wastage %).
        - Gross sales = quantity sold × expected selling price.
        - Fees = gross sales × commission %.
        - Estimated net = gross sales − fees − transport − other costs.

        All values are scenario assumptions. The calculator cannot verify the buyer's offer, actual quality, market access, demand or realized transport cost.
        """
    )

    section("IMPORTANT LIMITATIONS", "What MandiMitra does not claim")
    st.markdown(
        """
        - Historical modal prices are reported observations, not current live or intraday quotes and not guaranteed prices available to an individual farmer.
        - Missing market reporting dates remain missing. The application does not invent or interpolate daily prices.
        - Peer comparisons require exact commodity, variety, grade and date matches. Some markets or dates will not have enough peer coverage.
        - Forecast eligibility is a data-coverage and quality screen, not proof that the next report will arrive or that the forecast will be accurate.
        - Forecasts can be less reliable for unseen commodity/location/variety/grade categories, sparse series, unusual market shocks or markets whose reporting behaviour changes.
        - The application does not ingest weather, arrivals, crop acreage, policy changes, transport disruptions, local buyer demand or farmer-specific quality unless added in a future, separately validated release.
        - No result should be interpreted as guaranteed selling advice, guaranteed profit or a substitute for checking current local market conditions and actual buyer terms.
        """
    )

    st.caption(
        "MandiMitra is an agricultural market information and decision-support project. "
        "It presents historical reports, model estimates and user-entered scenarios with their limitations."
    )


# ============================================================
# FORECAST EXPLORER HELPERS
# ============================================================

FORECAST_REQUIRED_COLUMNS = {
    "Canonical_Commodity", "State", "District", "Market", "Variety", "Grade",
    "Forecasting_Tier", "Origin_Date", "Origin_Price", "Days_Since_Last_Eligible",
    "Horizon_Days", "Target_Date", "Predicted_Price", "Persistence_Prediction",
    "Estimated_Change", "Estimated_Change_Percent", "Has_Unseen_Categories",
    "Unseen_Category_Count", "Data_Snapshot_Date", "Model_Version",
    "Model_Best_Iteration",
}

UNSEEN_CATEGORY_COLUMNS = {
    "Unseen_Canonical_Commodity_Category": "Commodity",
    "Unseen_State_Category": "State",
    "Unseen_District_Category": "District",
    "Unseen_Market_Category": "Market",
    "Unseen_Variety_Category": "Variety",
    "Unseen_Grade_Category": "Grade",
}


def list_forecast_snapshot_paths() -> list[Path]:
    """Find archived forecast snapshots, newest filename date first."""
    if not PREDICTIONS_DIRECTORY.exists():
        return []
    paths = list(PREDICTIONS_DIRECTORY.glob("market_price_forecasts_*.parquet"))
    return sorted(paths, key=lambda item: item.name, reverse=True)


@st.cache_data(ttl=300, show_spinner="Loading saved forecast snapshot...")
def load_forecast_snapshot(path_string: str, modified_ns: int) -> pd.DataFrame:
    """Load a saved forecast Parquet without modifying any project data."""
    del modified_ns  # Included in the cache key so a replaced snapshot is reloaded.
    connection = duckdb.connect(database=":memory:")
    try:
        frame = connection.execute(
            "SELECT * FROM read_parquet(?)", [path_string]
        ).fetchdf()
    finally:
        connection.close()

    missing = sorted(FORECAST_REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(
            "The saved forecast file is missing required columns: " + ", ".join(missing)
        )

    for column in ["Origin_Date", "Target_Date", "Data_Snapshot_Date"]:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in [
        "Origin_Price", "Predicted_Price", "Persistence_Prediction",
        "Estimated_Change", "Estimated_Change_Percent",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["Horizon_Days"] = pd.to_numeric(frame["Horizon_Days"], errors="coerce").astype("Int64")
    frame["Days_Since_Last_Eligible"] = pd.to_numeric(
        frame["Days_Since_Last_Eligible"], errors="coerce"
    ).astype("Int64")
    return frame


def forecast_target_status(target_value: Any, today: date) -> str:
    if pd.isna(target_value):
        return "Unknown target date"
    target = pd.Timestamp(target_value).date()
    if target < today:
        return "Target date passed"
    if target == today:
        return "Target date is today"
    return "Upcoming target"


def forecast_option_values(frame: pd.DataFrame, column: str) -> list[str]:
    if frame.empty or column not in frame.columns:
        return []
    return sorted(frame[column].dropna().astype(str).unique().tolist())


def render_forecast_explorer() -> None:
    """Display the saved LightGBM forecasts with freshness and quality warnings."""
    st.markdown(
        """
        <div class="mm-hero">
          <div class="mm-eyebrow">India-wide agricultural market intelligence</div>
          <div class="mm-title">🌾 MandiMitra</div>
          <div class="mm-copy">Explore saved short-term mandi price estimates for individual market series.
          Review the target date, source observation, model baseline and unseen-category warnings
          before using a prediction.</div>
          <span class="mm-chip">1-, 3- and 7-day estimates</span>
          <span class="mm-chip">Same-market price forecasting</span>
          <span class="mm-chip">Saved model outputs</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    snapshot_paths = list_forecast_snapshot_paths()
    if not snapshot_paths:
        st.warning(
            "No saved forecast snapshots were found. Expected files under "
            f"{PREDICTIONS_DIRECTORY}. Run the forecasting inference script to create one."
        )
        st.stop()

    # Filenames use YYYYMMDD snapshot suffixes, so lexical order is chronological.
    snapshot_labels: dict[str, str] = {}
    for snapshot_path in snapshot_paths:
        suffix = snapshot_path.stem.rsplit("_", 1)[-1]
        try:
            snapshot_date = pd.to_datetime(suffix, format="%Y%m%d").date()
            label = f"{snapshot_date:%d %b %Y}"
        except (TypeError, ValueError):
            label = snapshot_path.stem
        if label in snapshot_labels:
            label = f"{label} · {snapshot_path.name}"
        snapshot_labels[label] = str(snapshot_path)

    st.sidebar.divider()
    st.sidebar.subheader("Forecast filters")
    snapshot_label = st.sidebar.selectbox(
        "Saved forecast snapshot",
        list(snapshot_labels.keys()),
        index=0,
        key="forecast_snapshot_selector",
        help="A snapshot is a saved batch of model predictions. It is not refreshed automatically.",
    )
    snapshot_path = Path(snapshot_labels[snapshot_label])

    try:
        forecasts = load_forecast_snapshot(
            str(snapshot_path), snapshot_path.stat().st_mtime_ns
        )
    except Exception as exc:
        st.error("MandiMitra could not read the saved forecast snapshot.")
        st.exception(exc)
        st.stop()

    if forecasts.empty:
        st.warning("This saved forecast snapshot contains no prediction rows.")
        st.stop()

    snapshot_dates = forecasts["Data_Snapshot_Date"].dropna().dt.date.unique().tolist()
    if len(snapshot_dates) == 1:
        data_snapshot_date = snapshot_dates[0]
    elif snapshot_dates:
        data_snapshot_date = max(snapshot_dates)
        st.warning("The selected Parquet contains multiple data snapshot dates.")
    else:
        data_snapshot_date = None
        st.warning("The saved forecast file has no valid Data_Snapshot_Date values.")

    today = date.today()
    if data_snapshot_date is not None:
        snapshot_age_days = (today - data_snapshot_date).days
        snapshot_age_text = (
            "snapshot date is in the future" if snapshot_age_days < 0
            else f"{snapshot_age_days} calendar day(s) old"
        )
        info_left, info_right = st.columns([1, 3])
        with info_left:
            st.metric("Forecast data snapshot", data_snapshot_date.strftime("%d %b %Y"))
        with info_right:
            st.caption(
                f"Selected archive: {snapshot_path.name} · {snapshot_age_text}. "
                "These saved estimates are not recalculated when the page opens."
            )
        if snapshot_age_days > 1:
            st.warning(
                "This forecast archive is more than one day old. Some target dates may already "
                "have passed. Do not treat these archived estimates as current mandi quotes. "
                "A newer daily data update and inference run are needed for a fresher snapshot."
            )
    else:
        st.caption(f"Selected archive: {snapshot_path.name}")

    available_horizons = sorted(
        int(value) for value in forecasts["Horizon_Days"].dropna().unique().tolist()
    )
    if not available_horizons:
        st.error("No forecast horizons are recorded in this snapshot.")
        st.stop()

    horizon = st.sidebar.selectbox(
        "Forecast horizon",
        available_horizons,
        format_func=lambda value: f"{value}-day forecast",
        key="forecast_horizon_selector",
        help="The target date is read from the saved prediction row, not inferred by the interface.",
    )
    working = forecasts.loc[forecasts["Horizon_Days"] == horizon].copy()
    if working.empty:
        st.info("No predictions are available for this horizon in the selected snapshot.")
        st.stop()

    commodity_options = forecast_option_values(working, "Canonical_Commodity")
    if not commodity_options:
        st.error("No commodities are recorded in this snapshot.")
        st.stop()
    default_commodity = "Onion" if "Onion" in commodity_options else commodity_options[0]
    commodity = st.sidebar.selectbox(
        "Commodity",
        commodity_options,
        index=commodity_options.index(default_commodity),
        key="forecast_commodity_selector",
    )
    working = working.loc[working["Canonical_Commodity"].astype(str) == commodity].copy()
    if working.empty or not working["Canonical_Commodity"].astype(str).eq(commodity).all():
        st.error(
            "Forecast filter mismatch: the selected commodity does not match the rows "
            "returned from the saved snapshot. No results will be displayed. Please change "
            "the commodity or reload the Forecast Explorer."
        )
        st.stop()

    state_options = forecast_option_values(working, "State")
    state_choice = st.sidebar.selectbox(
        "State", ["All India"] + state_options, key=f"forecast_state_{commodity}"
    )
    if state_choice != "All India":
        working = working.loc[working["State"].astype(str) == state_choice].copy()

    district_options = forecast_option_values(working, "District")
    district_choice = st.sidebar.selectbox(
        "District", ["All districts"] + district_options,
        key=f"forecast_district_{commodity}_{state_choice}"
    )
    if district_choice != "All districts":
        working = working.loc[working["District"].astype(str) == district_choice].copy()

    market_options = forecast_option_values(working, "Market")
    market_choice = st.sidebar.selectbox(
        "Market", ["All markets"] + market_options,
        key=f"forecast_market_{commodity}_{state_choice}_{district_choice}"
    )
    if market_choice != "All markets":
        working = working.loc[working["Market"].astype(str) == market_choice].copy()

    variety_options = forecast_option_values(working, "Variety")
    variety_choice = st.sidebar.selectbox(
        "Variety", ["All varieties"] + variety_options,
        key=f"forecast_variety_{commodity}_{state_choice}_{district_choice}_{market_choice}"
    )
    if variety_choice != "All varieties":
        working = working.loc[working["Variety"].astype(str) == variety_choice].copy()

    grade_options = forecast_option_values(working, "Grade")
    grade_choice = st.sidebar.selectbox(
        "Grade", ["All grades"] + grade_options,
        key=f"forecast_grade_{commodity}_{state_choice}_{district_choice}_{market_choice}_{variety_choice}"
    )
    if grade_choice != "All grades":
        working = working.loc[working["Grade"].astype(str) == grade_choice].copy()

    tier_options = forecast_option_values(working, "Forecasting_Tier")
    tier_choice = st.sidebar.selectbox(
        "Forecasting tier", ["All tiers"] + tier_options,
        key=f"forecast_tier_{commodity}_{horizon}"
    )
    if tier_choice != "All tiers":
        working = working.loc[working["Forecasting_Tier"].astype(str) == tier_choice].copy()

    hide_unseen = st.sidebar.checkbox(
        "Hide forecasts with unseen categories",
        value=False,
        key="forecast_hide_unseen",
        help="Unseen categories were not present in model training. Keeping them visible allows review, but predictions should be treated more cautiously.",
    )
    if hide_unseen:
        working = working.loc[~working["Has_Unseen_Categories"].fillna(False)].copy()

    if working.empty:
        st.warning("No saved forecasts match these filters. Broaden one or more filters.")
        st.stop()

    # Fail closed if a widget-state or filtering mismatch ever occurs.
    if not working["Horizon_Days"].astype(int).eq(int(horizon)).all():
        st.error("Forecast horizon mismatch detected. No forecast results will be displayed.")
        st.stop()
    actual_commodities = working["Canonical_Commodity"].dropna().astype(str).unique().tolist()
    if actual_commodities != [commodity]:
        st.error(
            "Forecast commodity mismatch detected. Selected: "
            f"{commodity}; rows returned: {', '.join(actual_commodities) or 'none'}. "
            "No forecast results will be displayed."
        )
        st.stop()

    st.caption(
        f"Active forecast selection: {commodity} · {int(horizon)}-day horizon · "
        f"{state_choice} · {district_choice} · {market_choice}"
    )

    # Target status is based on the actual saved target date and today's local server date.
    working["Target_Status"] = working["Target_Date"].apply(
        lambda value: forecast_target_status(value, today)
    )
    working["Has_Unseen_Categories"] = working["Has_Unseen_Categories"].fillna(False).astype(bool)

    # Only finite, positive prices are meaningful for these summary statistics.
    valid_predictions = working.loc[
        working["Predicted_Price"].map(
            lambda value: pd.notna(value) and isfinite(float(value)) and float(value) > 0
        )
    ].copy()
    if valid_predictions.empty:
        st.warning("Matching rows do not contain valid positive predicted prices.")
        st.stop()

    market_identity_columns = ["State", "District", "Market"]
    represented_markets = valid_predictions[market_identity_columns].drop_duplicates().shape[0]
    median_predicted_price = float(valid_predictions["Predicted_Price"].median())
    estimated_change_values = valid_predictions["Estimated_Change_Percent"].dropna()
    median_estimated_change = (
        float(estimated_change_values.median()) if not estimated_change_values.empty else None
    )
    unseen_count = int(valid_predictions["Has_Unseen_Categories"].sum())

    section(
        "SAVED SHORT-TERM FORECASTS",
        f"{commodity} · {horizon}-day horizon",
        "Each row is a prediction for one exact commodity, state, district, market, variety and grade series. "
        "Origin dates can differ when a market has not reported on the snapshot date.",
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Forecast rows", f"{len(valid_predictions):,}")
    metric_columns[1].metric("Markets represented", f"{represented_markets:,}")
    metric_columns[2].metric("Median predicted price", rupees(median_predicted_price))
    metric_columns[3].metric(
        "Median estimated change",
        "n/a" if median_estimated_change is None else f"{median_estimated_change:+.2f}%",
    )
    model_versions = forecast_option_values(valid_predictions, "Model_Version")
    best_iterations = sorted(
        int(value) for value in valid_predictions["Model_Best_Iteration"].dropna().unique()
    )
    st.caption(
        f"Model version: {', '.join(model_versions) if model_versions else 'not recorded'} · "
        f"Best iteration(s) for this horizon: {', '.join(map(str, best_iterations)) if best_iterations else 'not recorded'}."
    )

    target_dates = valid_predictions["Target_Date"].dropna().dt.date
    if not target_dates.empty:
        st.caption(
            f"Target dates in this selection: {min(target_dates):%d %b %Y} to "
            f"{max(target_dates):%d %b %Y}. The target date is specific to each saved row."
        )
    status_counts = valid_predictions["Target_Status"].value_counts()
    status_summary = ", ".join(
        f"{label}: {int(count):,}" for label, count in status_counts.items()
    )
    st.caption(f"Target-date status today ({today:%d %b %Y}): {status_summary}.")

    origin_ages = valid_predictions["Days_Since_Last_Eligible"].dropna().astype(int)
    if not origin_ages.empty:
        older_than_seven_days = int((origin_ages > 7).sum())
        st.caption(
            f"Origin-report age: median {origin_ages.median():.0f} day(s), "
            f"maximum {origin_ages.max()} day(s) before the snapshot. "
            "This describes source-data freshness, not model confidence."
        )
        if older_than_seven_days:
            st.warning(
                f"{older_than_seven_days:,} forecast(s) use an origin observation more than "
                "7 days before the snapshot. Review the origin date and reporting age before "
                "interpreting those estimates. The 7-day marker is a freshness prompt, not an "
                "automatic exclusion rule."
            )

    past_targets = int((valid_predictions["Target_Status"] == "Target date passed").sum())
    if past_targets:
        st.warning(
            f"{past_targets:,} selected forecast(s) have target dates in the past. "
            "They remain visible as archived predictions for later outcome evaluation, not as current advice."
        )

    if unseen_count:
        st.warning(
            f"{unseen_count:,} of {len(valid_predictions):,} selected forecast rows contain at least one "
            "category unseen during model training. These estimates may be less reliable. "
            "The table shows which category fields were unseen."
        )
    else:
        st.success("All selected rows use categories represented in the saved model vocabularies.")

    # Detailed explanation for a single exact market-series selection.
    exact_series_keys = [
        "Canonical_Commodity", "State", "District", "Market", "Variety", "Grade"
    ]
    one_series = valid_predictions[exact_series_keys].drop_duplicates().shape[0] == 1
    if one_series and len(valid_predictions) == 1:
        row = valid_predictions.iloc[0]
        st.divider()
        section(
            "INDIVIDUAL MARKET FORECAST",
            f"{row['Market']} · {row['District']}, {row['State']}",
            f"{row['Canonical_Commodity']} · {row['Variety']} · {row['Grade']}",
        )
        detail_columns = st.columns(4)
        detail_columns[0].metric("Forecast price", rupees(row["Predicted_Price"]))
        detail_columns[1].metric("Origin price", rupees(row["Origin_Price"]))
        detail_columns[2].metric(
            "Estimated movement",
            rupees(row["Estimated_Change"]),
            delta=f"{float(row['Estimated_Change_Percent']):+.2f}%",
        )
        detail_columns[3].metric(
            "Persistence baseline", rupees(row["Persistence_Prediction"])
        )

        days_since_text = (
            "n/a" if pd.isna(row["Days_Since_Last_Eligible"])
            else str(int(row["Days_Since_Last_Eligible"]))
        )
        st.caption(
            f"Origin observation: {pd.Timestamp(row['Origin_Date']):%d %b %Y} · "
            f"Target date: {pd.Timestamp(row['Target_Date']):%d %b %Y} · "
            f"{days_since_text} day(s) since the last eligible observation · "
            f"Tier: {row['Forecasting_Tier']}."
        )

        comparison = pd.DataFrame(
            {"Price (₹ per quintal)": [
                float(row["Origin_Price"]),
                float(row["Persistence_Prediction"]),
                float(row["Predicted_Price"]),
            ]},
            index=["Origin modal price", "Persistence baseline", "Model estimate"],
        )
        st.bar_chart(comparison, y="Price (₹ per quintal)", use_container_width=True)

        unseen_fields = [
            label for column, label in UNSEEN_CATEGORY_COLUMNS.items()
            if column in row.index and bool(row[column])
        ]
        if unseen_fields:
            st.warning("Unseen model categories for this prediction: " + ", ".join(unseen_fields) + ".")
        else:
            st.caption("No unseen commodity, location, variety or grade categories were flagged for this row.")

    section(
        "FORECAST RESULTS",
        "Market-level prediction table",
        "The persistence baseline carries the origin price forward unchanged. It is shown beside the model estimate for context; it is not a second model forecast.",
    )

    display_columns = [
        "Canonical_Commodity", "State", "District", "Market", "Variety", "Grade",
        "Forecasting_Tier", "Origin_Date", "Origin_Price", "Days_Since_Last_Eligible",
        "Target_Date", "Horizon_Days", "Predicted_Price", "Persistence_Prediction",
        "Estimated_Change", "Estimated_Change_Percent", "Unseen_Category_Count",
        "Has_Unseen_Categories", "Target_Status",
    ]
    # Include the six detailed flags when present so unfamiliar categories are auditable.
    display_columns.extend(
        column for column in UNSEEN_CATEGORY_COLUMNS if column in valid_predictions.columns
    )
    display_columns = [column for column in display_columns if column in valid_predictions.columns]

    display_frame = valid_predictions[display_columns].copy()
    display_frame = display_frame.rename(
        columns={
            "Canonical_Commodity": "Commodity",
            "Forecasting_Tier": "Coverage tier",
            "Origin_Date": "Origin date",
            "Origin_Price": "Origin price (₹)",
            "Days_Since_Last_Eligible": "Days since last eligible report",
            "Target_Date": "Target date",
            "Horizon_Days": "Horizon (days)",
            "Predicted_Price": "Model estimate (₹)",
            "Persistence_Prediction": "Persistence baseline (₹)",
            "Estimated_Change": "Estimated change (₹)",
            "Estimated_Change_Percent": "Estimated change (%)",
            "Unseen_Category_Count": "Unseen category count",
            "Has_Unseen_Categories": "Has unseen categories",
            "Target_Status": "Target-date status",
            "Unseen_Canonical_Commodity_Category": "Unseen commodity",
            "Unseen_State_Category": "Unseen state",
            "Unseen_District_Category": "Unseen district",
            "Unseen_Market_Category": "Unseen market",
            "Unseen_Variety_Category": "Unseen variety",
            "Unseen_Grade_Category": "Unseen grade",
        }
    )
    display_frame = display_frame.sort_values(
        ["Target date", "State", "District", "Market", "Variety", "Grade"],
        ascending=True,
        na_position="last",
    )
    st.dataframe(
        display_frame.head(500),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Origin price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Model estimate (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Persistence baseline (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )
    if len(display_frame) > 500:
        st.caption(f"Showing the first 500 of {len(display_frame):,} matching forecasts. The CSV download contains all matching rows.")

    csv_download(
        display_frame,
        f"mandimitra_forecasts_{commodity.lower().replace(' ', '_')}_{horizon}d_{data_snapshot_date:%Y%m%d}.csv" if data_snapshot_date else f"mandimitra_forecasts_{horizon}d.csv",
        "forecast_results_csv",
        "Download FORECAST RESULTS CSV",
    )

    with st.expander("How to interpret these forecasts"):
        st.markdown(
            """
            - **Origin price** is the selected market-series modal price at the origin observation date.
            - **Model estimate** is the LightGBM estimate for the exact target date stored in the row. It is not a guaranteed selling price.
            - **Persistence baseline** carries the origin price forward unchanged. Comparing it with the model estimate helps avoid assuming that every model movement adds value.
            - **Estimated change** is the model estimate minus the origin price, expressed in rupees and as a percentage of the origin price.
            - **Coverage tier** describes the historical reporting coverage profile. It is not a probability, confidence score or prediction interval.
            - **Days since last eligible report** and the origin date show how old the underlying market observation is. Different markets can have different origin and target dates within one snapshot.
            - **Unseen categories** identify commodity, location, variety or grade values not represented in the model's saved training vocabulary. Predictions with such values deserve extra caution.
            - This output contains point estimates only. It does not contain calibrated prediction intervals, transport costs, commissions, wastage or net-realisation estimates.
            - Final held-out evaluation showed small WAPE improvements over persistence at 1 and 3 days, while 7-day WAPE was slightly worse than persistence. Treat each horizon accordingly.
            - Forecasts are based on saved data snapshots. They are not intraday prices and this page does not run a new prediction when opened.
            """
        )


# ============================================================
# APPLICATION PAGE NAVIGATION
# ============================================================

st.sidebar.title("MandiMitra")
selected_page = st.sidebar.radio(
    "Workspace",
    [
        "Historical Market Explorer",
        "Forecast Explorer",
        "Net Realisation Calculator",
        "Methodology & Limitations",
    ],
    index=0,
)

if selected_page == "Forecast Explorer":
    render_forecast_explorer()
    st.stop()
if selected_page == "Net Realisation Calculator":
    render_net_realisation_calculator()
    st.stop()
if selected_page == "Methodology & Limitations":
    render_methodology_page()
    st.stop()


# ============================================================
# HEADER AND DATABASE STATUS
# ============================================================

st.markdown(
    """
    <div class="mm-hero">
      <div class="mm-eyebrow">India-wide agricultural market intelligence</div>
      <div class="mm-title">🌾 MandiMitra</div>
      <div class="mm-copy">Explore reported mandi prices, understand historical movement,
      and compare an individual market with same-state and all-India markets reporting
      the same commodity, variety and grade.</div>
      <span class="mm-chip">Historical market data</span>
      <span class="mm-chip">Same-state and national peer comparison</span>
      <span class="mm-chip">Conflict-aware daily records</span>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    first_available_date, latest_available_date, total_active_rows = get_database_bounds()
except Exception as exc:
    st.error("MandiMitra could not open the active market database.")
    st.exception(exc)
    st.stop()

status_left, status_right = st.columns([1, 3])
with status_left:
    st.metric("Latest available arrival date", latest_available_date.strftime("%d %b %Y"))
with status_right:
    st.caption(
        f"Database coverage: {first_available_date:%d %b %Y} to "
        f"{latest_available_date:%d %b %Y} · "
        f"{total_active_rows:,} conflict-aware daily market rows"
    )

st.markdown(
    '<div class="mm-callout gold"><strong>Historical data, not a live quote.</strong> '
    'Market prices are reported observations. Same-state and all-India peer medians are '
    'calculated from other eligible markets on the same date. They are reference benchmarks, '
    'not guaranteed selling prices.</div>',
    unsafe_allow_html=True,
)


# ============================================================
# FILTER SIDEBAR
# ============================================================

st.sidebar.title("Market filters")
st.sidebar.caption("Choose a commodity and narrow the market location.")

commodity_result = query_dataframe(
    f"""
    SELECT DISTINCT Canonical_Commodity AS value
    FROM {VIEW_NAME}
    WHERE Canonical_Commodity IS NOT NULL
    ORDER BY value
    """
)
commodity_options = commodity_result["value"].astype(str).tolist()
if not commodity_options:
    st.error("No commodities are available in the active database.")
    st.stop()

preferred_commodity = "Onion" if "Onion" in commodity_options else commodity_options[0]
commodity = st.sidebar.selectbox(
    "Commodity",
    commodity_options,
    index=commodity_options.index(preferred_commodity),
    help="Prices are not combined across different commodities.",
)

state_options = get_filter_options("State", commodity)
state_choice = st.sidebar.selectbox("State", ["All India"] + state_options)
state = None if state_choice == "All India" else state_choice

district = None
if state is not None:
    district_options = get_filter_options("District", commodity, state=state)
    district_choice = st.sidebar.selectbox("District", ["All districts"] + district_options)
    district = None if district_choice == "All districts" else district_choice
else:
    st.sidebar.caption("Choose a state to narrow by district and market.")

market = None
if state is not None and district is not None:
    market_options = get_filter_options(
        "Market", commodity, state=state, district=district
    )
    market_choice = st.sidebar.selectbox("Market", ["All markets"] + market_options)
    market = None if market_choice == "All markets" else market_choice
elif state is not None:
    st.sidebar.caption("Choose a district to narrow the market list.")

variety_options = get_filter_options(
    "Variety", commodity, state=state, district=district, market=market
)
variety_choice = st.sidebar.selectbox("Variety", ["All varieties"] + variety_options)
variety = None if variety_choice == "All varieties" else variety_choice

grade_options = get_filter_options(
    "Grade", commodity, state=state, district=district, market=market
)
grade_choice = st.sidebar.selectbox("Grade", ["All grades"] + grade_options)
grade = None if grade_choice == "All grades" else grade_choice

st.sidebar.divider()
st.sidebar.subheader("Date range")
suggested_start = max(first_available_date, latest_available_date - timedelta(days=89))
selected_date_range = st.sidebar.date_input(
    "Arrival date range",
    value=(suggested_start, latest_available_date),
    min_value=first_available_date,
    max_value=latest_available_date,
    help="Both dates are included.",
)

if not isinstance(selected_date_range, (tuple, list)) or len(selected_date_range) != 2:
    st.info("Select both a start date and an end date to view prices.")
    st.stop()
start_date, end_date = selected_date_range
if start_date > end_date:
    st.sidebar.error("Start date must be on or before end date.")
    st.stop()

eligible_only = st.sidebar.checkbox(
    "Show only forecast-target-eligible prices",
    value=True,
    help="Peer calculations always use eligible, positive, finite prices. Premium comparisons are hidden when the selected-market row itself is not eligible.",
)
st.sidebar.caption("The explorer reads the active database only. It does not change source data.")


# ============================================================
# QUERY AGGREGATE SELECTION
# ============================================================

where_clause, query_parameters = build_filter_query(
    commodity=commodity,
    state=state,
    district=district,
    market=market,
    variety=variety,
    grade=grade,
    start_date=start_date,
    end_date=end_date,
    eligible_only=eligible_only,
)

summary_sql = f"""
    SELECT
        COUNT(*) AS observation_count,
        COUNT(DISTINCT (State, District, Market)) AS market_count,
        COUNT(DISTINCT Arrival_Date) AS reporting_days,
        MAX(Arrival_Date) AS latest_observation,
        MEDIAN(Modal_Price) AS median_modal_price,
        COUNT(*) FILTER (WHERE Has_Modal_Price_Conflict = TRUE) AS modal_conflict_rows,
        COUNT(*) FILTER (WHERE Has_Range_Disagreement = TRUE) AS range_disagreement_rows
    FROM {VIEW_NAME}
    WHERE {where_clause}
"""

trend_sql = f"""
    SELECT
        Arrival_Date,
        MEDIAN(Modal_Price) AS Median_Modal_Price,
        QUANTILE_CONT(Modal_Price, 0.25) AS Q1_Modal_Price,
        QUANTILE_CONT(Modal_Price, 0.75) AS Q3_Modal_Price,
        COUNT(*) AS Observation_Count,
        COUNT(DISTINCT (State, District, Market)) AS Markets_Reporting
    FROM {VIEW_NAME}
    WHERE {where_clause}
    GROUP BY Arrival_Date
    ORDER BY Arrival_Date
"""

records_sql = f"""
    SELECT
        Arrival_Date,
        State,
        District,
        Market,
        Variety,
        Grade,
        Min_Price,
        Max_Price,
        Modal_Price,
        Forecast_Target_Eligible,
        Price_Quality_Status,
        Has_Modal_Price_Conflict,
        Has_Range_Disagreement,
        Source_Observation_Count
    FROM {VIEW_NAME}
    WHERE {where_clause}
    ORDER BY Arrival_Date DESC, State, District, Market, Variety, Grade
    LIMIT 500
"""

try:
    with st.spinner("Reading filtered mandi observations..."):
        summary = query_dataframe(summary_sql, query_parameters)
        trend = query_dataframe(trend_sql, query_parameters)
        records = query_dataframe(records_sql, query_parameters)
except Exception as exc:
    st.error("The market query could not be completed.")
    st.exception(exc)
    st.stop()

summary_row = summary.iloc[0]
observation_count = int(summary_row["observation_count"] or 0)
if observation_count == 0:
    st.warning(
        "No price observations match these filters. Try a wider date range "
        "or remove one of the location, variety or grade filters."
    )
    st.stop()

latest_observation = pd.Timestamp(summary_row["latest_observation"]).date()


# ============================================================
# SELECTED MARKET COVERAGE
# ============================================================

section(
    "SELECTED MARKET COVERAGE",
    "Price observations matching your filters",
    "These summary figures describe the full selection. If multiple markets, varieties or grades are selected, the median combines those matching observations.",
)

metric_columns = st.columns(4)
metric_columns[0].metric("Price observations", f"{observation_count:,}")
metric_columns[1].metric("Markets represented", f"{int(summary_row['market_count']):,}")
metric_columns[2].metric("Reporting days", f"{int(summary_row['reporting_days']):,}")
metric_columns[3].metric("Median modal price", rupees(summary_row["median_modal_price"]))

st.caption(
    f"Filtered records run from {start_date:%d %b %Y} to {end_date:%d %b %Y}. "
    f"Latest matching observation: {latest_observation:%d %b %Y}."
)

conflict_rows = int(summary_row["modal_conflict_rows"] or 0)
range_rows = int(summary_row["range_disagreement_rows"] or 0)
if conflict_rows or range_rows:
    st.warning(
        f"Quality flags in this selection: {conflict_rows:,} modal-price conflict rows "
        f"and {range_rows:,} price-range disagreement rows. Review the quality columns below."
    )


# ============================================================
# AGGREGATE TREND
# ============================================================

section(
    "AGGREGATE PRICE TREND",
    "Daily median modal price across the selection",
    "This view aggregates every observation matching the filters. Select a specific state, district and market to unlock the individual-mandi peer comparison below.",
)

if not trend.empty:
    trend = trend.copy()
    trend["Arrival_Date"] = pd.to_datetime(trend["Arrival_Date"])
    # Pass the date as an explicit x column. This avoids ambiguous index handling
    # in chart rendering and keeps the plotted values on the price axis.
    chart_data = trend[["Arrival_Date", "Median_Modal_Price"]].copy()
    st.line_chart(
        chart_data,
        x="Arrival_Date",
        y="Median_Modal_Price",
        x_label="Arrival date",
        y_label="Daily median modal price (₹ per quintal)",
        use_container_width=True,
    )
    with st.expander("View daily trend statistics"):
        display_trend = trend.rename(
            columns={
                "Arrival_Date": "Arrival date",
                "Median_Modal_Price": "Median modal price (₹)",
                "Q1_Modal_Price": "25th percentile (₹)",
                "Q3_Modal_Price": "75th percentile (₹)",
                "Observation_Count": "Observations",
                "Markets_Reporting": "Markets reporting",
            }
        )
        st.dataframe(display_trend, use_container_width=True, hide_index=True)
else:
    st.info("No daily trend data is available for this selection.")


# ============================================================
# INDIVIDUAL MANDI VS PEERS
# ============================================================

st.divider()
section(
    "INDIVIDUAL MANDI ANALYSIS",
    "How this mandi compares with other markets",
    "Two benchmarks are shown: other eligible markets in the selected state, and eligible markets across India. Both match the exact commodity, variety, grade and arrival date.",
)

if state is None or district is None or market is None:
    st.info(
        "To see a mandi-versus-peers analysis, choose a specific State, District and Market in the sidebar. "
        "The aggregate chart above remains available without these selections."
    )
else:
    with st.spinner("Calculating same-day state and national peer prices..."):
        try:
            peer_history = query_market_peer_history(
                where_clause=where_clause,
                query_parameters=tuple(query_parameters),
                selected_state=state,
                selected_district=district,
                selected_market=market,
                start_date=start_date,
                end_date=end_date,
            )
        except Exception as exc:
            st.error("The state and national peer comparison query could not be completed.")
            st.exception(exc)
            st.stop()

    if peer_history.empty:
        st.info("No observations are available for the selected mandi and date range.")
    else:
        peer_history["Series_Label"] = (
            peer_history["Variety"].astype(str)
            + " · "
            + peer_history["Grade"].astype(str)
        )
        series_options = sorted(peer_history["Series_Label"].dropna().unique().tolist())

        if variety is not None and grade is not None:
            selected_series_label = f"{variety} · {grade}"
            if selected_series_label not in series_options:
                selected_series_label = series_options[0]
        else:
            selected_series_label = series_options[0]

        if len(series_options) > 1:
            selected_series_label = st.selectbox(
                "Choose one variety and grade for the peer comparison",
                series_options,
                index=series_options.index(selected_series_label),
                help="Peer comparisons must match the same variety and grade. Choose one pair rather than mixing produce types.",
            )

        peer_series = peer_history.loc[
            peer_history["Series_Label"] == selected_series_label
        ].copy()
        peer_series = peer_series.sort_values("Arrival_Date")

        valid_state_days = peer_series.dropna(subset=["State_Peer_Median_Price"])
        valid_national_days = peer_series.dropna(subset=["National_Peer_Median_Price"])

        state_comparable_days = int(len(valid_state_days))
        national_comparable_days = int(len(valid_national_days))

        median_state_premium = (
            float(valid_state_days["State_Premium_Discount_Pct"].median())
            if state_comparable_days
            and valid_state_days["State_Premium_Discount_Pct"].notna().any()
            else None
        )
        median_national_premium = (
            float(valid_national_days["National_Premium_Discount_Pct"].median())
            if national_comparable_days
            and valid_national_days["National_Premium_Discount_Pct"].notna().any()
            else None
        )
        days_above_state = percentage_above_median(
            valid_state_days, "State_Premium_Discount_Pct"
        )
        days_above_national = percentage_above_median(
            valid_national_days, "National_Premium_Discount_Pct"
        )

        st.markdown(
            f"**{format_market_label(state, district, market)}**  \n"
            f"{commodity} · {selected_series_label}"
        )

        peer_metrics = st.columns(4)
        peer_metrics[0].metric("Selected-market reports", f"{len(peer_series):,}")
        peer_metrics[1].metric("Comparable days · state", f"{state_comparable_days:,}")
        peer_metrics[2].metric(
            f"Median premium vs {state}", metric_percentage(median_state_premium)
        )
        peer_metrics[3].metric(
            "Median premium vs India", metric_percentage(median_national_premium)
        )

        state_peer_count_summary = "no qualifying days"
        if state_comparable_days:
            state_counts = valid_state_days["State_Peer_Market_Count"].astype(int)
            state_peer_count_summary = (
                f"median {state_counts.median():.0f} markets per day "
                f"(range {state_counts.min()}–{state_counts.max()})"
            )

        national_peer_count_summary = "no qualifying days"
        if national_comparable_days:
            national_counts = valid_national_days["National_Peer_Market_Count"].astype(int)
            national_peer_count_summary = (
                f"median {national_counts.median():.0f} markets per day "
                f"(range {national_counts.min()}–{national_counts.max()})"
            )

        st.caption(
            f"Comparable days against all-India peers: {national_comparable_days:,}. "
            f"Days above the {state} peer median: "
            f"{'n/a' if days_above_state is None else f'{days_above_state:.1f}%'}; "
            f"days above the all-India peer median: "
            f"{'n/a' if days_above_national is None else f'{days_above_national:.1f}%'}. "
            f"Same-state sample: {state_peer_count_summary}. "
            f"National sample: {national_peer_count_summary}. "
            "The two headline median premiums use each benchmark's available dates, "
            "which may differ."
        )

        if not eligible_only and (~peer_series["Forecast_Target_Eligible"].fillna(False)).any():
            st.info(
                "The main filter includes some selected-mandi rows that are not forecast-target-eligible. "
                "Eligible peer medians are still shown where available, but premium/discount values are "
                "suppressed for an ineligible selected-mandi row."
            )

        if state_comparable_days == 0:
            st.warning(
                f"There are no dates with at least three other eligible markets in {state} "
                "reporting the same commodity, variety and grade. The same-state benchmark is "
                "therefore hidden where peer coverage is insufficient."
            )
        if national_comparable_days == 0:
            st.warning(
                "There are no dates with at least three other eligible markets across India "
                "reporting the same commodity, variety and grade. The national benchmark is hidden."
            )

        st.markdown("#### Selected mandi price against both peer medians")
        price_chart_columns = [
            "Modal_Price",
            "State_Peer_Median_Price",
            "National_Peer_Median_Price",
        ]
        price_chart = peer_series[["Arrival_Date", *price_chart_columns]].copy().rename(
            columns={
                "Modal_Price": "Selected mandi modal price",
                "State_Peer_Median_Price": f"{state} peer median",
                "National_Peer_Median_Price": "All-India peer median",
            }
        )
        st.line_chart(
            price_chart,
            x="Arrival_Date",
            y=[
                "Selected mandi modal price",
                f"{state} peer median",
                "All-India peer median",
            ],
            x_label="Arrival date",
            y_label="Modal price (₹ per quintal)",
            use_container_width=True,
        )

        st.markdown("#### Premium or discount against each benchmark")
        premium_chart = peer_series[[
            "Arrival_Date",
            "State_Premium_Discount_Pct",
            "National_Premium_Discount_Pct",
        ]].copy().rename(
            columns={
                "State_Premium_Discount_Pct": f"Vs {state} peers (%)",
                "National_Premium_Discount_Pct": "Vs all-India peers (%)",
            }
        )
        st.line_chart(
            premium_chart,
            x="Arrival_Date",
            y=[f"Vs {state} peers (%)", "Vs all-India peers (%)"],
            x_label="Arrival date",
            y_label="Difference from peer median (%)",
            use_container_width=True,
        )

        peer_table = peer_series[[
            "Arrival_Date",
            "Modal_Price",
            "State_Peer_Median_Price",
            "State_Premium_Discount_Pct",
            "State_Peer_Market_Count",
            "National_Peer_Median_Price",
            "National_Premium_Discount_Pct",
            "National_Peer_Market_Count",
            "Forecast_Target_Eligible",
            "Has_Modal_Price_Conflict",
            "Has_Range_Disagreement",
        ]].rename(
            columns={
                "Arrival_Date": "Arrival date",
                "Modal_Price": "Selected mandi modal price (₹)",
                "State_Peer_Median_Price": f"{state} peer median (₹)",
                "State_Premium_Discount_Pct": f"Premium / discount vs {state} (%)",
                "State_Peer_Market_Count": f"Other eligible markets in {state}",
                "National_Peer_Median_Price": "All-India peer median (₹)",
                "National_Premium_Discount_Pct": "Premium / discount vs India (%)",
                "National_Peer_Market_Count": "Other eligible markets in India",
                "Forecast_Target_Eligible": "Selected row forecast eligible",
                "Has_Modal_Price_Conflict": "Modal-price conflict",
                "Has_Range_Disagreement": "Range disagreement",
            }
        ).sort_values("Arrival date", ascending=False)

        st.markdown("#### Daily peer-comparison data")
        st.caption(
            f"The {state} benchmark uses other eligible markets in {state}; the all-India benchmark "
            "uses other eligible markets across India, including the selected state. The selected "
            "physical mandi is excluded from both. A benchmark is shown only when at least three "
            "distinct other market identities have an eligible, positive, finite modal price for "
            "the same commodity, variety, grade and date."
        )
        st.dataframe(
            peer_table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Selected mandi modal price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                f"{state} peer median (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                f"Premium / discount vs {state} (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "All-India peer median (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Premium / discount vs India (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

        # A selectable text box gives a straightforward copy/paste alternative
        # to downloading a CSV. Keep this bounded for very long date ranges.
        copy_rows = peer_table.head(500)
        copy_key = (
            f"peer_copy_{commodity}_{start_date:%Y%m%d}_{end_date:%Y%m%d}_"
            f"{state}_{district}_{market}_"
            f"{selected_series_label}_{eligible_only}"
        )
        with st.expander("Copy peer-comparison data without downloading"):
            st.caption(
                "The table above is not directly selectable. Use the text box below instead: "
                "click inside the box first, then press Ctrl+A and Ctrl+C. This copies the "
                "peer-comparison CSV, not the Recent Observations table. Up to 500 newest rows are included."
            )
            st.text_area(
                "Copyable peer-comparison CSV",
                value=copy_rows.to_csv(index=False),
                height=230,
                key=copy_key,
            )

        csv_download(
            peer_table,
            f"mandimitra_peer_comparison_{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv",
            "peer_comparison_csv",
            "Download PEER COMPARISON CSV",
        )


# ============================================================
# RECENT MARKET OBSERVATIONS
# ============================================================

st.divider()
section(
    "RECENT OBSERVATIONS",
    "Latest matching market records",
    "The table shows up to 500 matching observations, newest first. Narrow the sidebar filters before downloading.",
)

if records.empty:
    st.info("No matching records are available.")
else:
    display_records = records.rename(
        columns={
            "Arrival_Date": "Arrival date",
            "Min_Price": "Minimum price (₹)",
            "Max_Price": "Maximum price (₹)",
            "Modal_Price": "Modal price (₹)",
            "Forecast_Target_Eligible": "Forecast eligible",
            "Price_Quality_Status": "Price quality",
            "Has_Modal_Price_Conflict": "Modal-price conflict",
            "Has_Range_Disagreement": "Range disagreement",
            "Source_Observation_Count": "Source observations",
        }
    )
    st.dataframe(
        display_records,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Minimum price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Maximum price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Modal price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
        },
    )
    csv_download(
        display_records,
        f"mandimitra_{commodity.lower().replace(' ', '_')}_{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv",
        "observations_csv",
        "Download RECENT MARKET OBSERVATIONS CSV",
    )


# ============================================================
# INTERPRETATION AND LIMITATIONS
# ============================================================

with st.expander("How to interpret this page"):
    st.markdown(
        f"""
        - **Modal price** is the reported modal price stored in the active conflict-aware market view.
        - The aggregate trend is the daily median across every observation matching the sidebar filters. It is not a single-mandi quote unless the filters identify one mandi and one variety/grade.
        - **Same-state peer median** is calculated from other eligible markets in {state or 'the selected state'} for the same commodity, variety, grade and arrival date. The selected mandi is excluded.
        - **All-India peer median** is calculated from other eligible markets across India for the same commodity, variety, grade and arrival date. It includes markets in the selected state but excludes the selected mandi.
        - A peer median is shown only when at least three distinct other markets have an eligible, positive and finite modal price for that date.
        - **Premium / discount** = (selected mandi modal price ÷ peer median − 1) × 100. It measures a price difference, not profit or net realisation. It is suppressed when the selected-market row is not forecast-target-eligible.
        - **Forecast-target eligible** means the observation passed the project's target-price eligibility rules. It does not guarantee that a future forecast will be accurate.
        - Conflict and range-disagreement flags are retained for transparency. Review them before interpreting individual records.
        - Historical observations are not guaranteed selling prices and do not include transport, commission, wastage or other selling costs.
        """
    )

st.caption(
    "MandiMitra is a market-information and decision-support tool. "
    "Historical prices and model estimates are not guaranteed selling prices."
)
