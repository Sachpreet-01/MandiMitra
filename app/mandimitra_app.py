from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from hashlib import sha1
from math import isfinite
from pathlib import Path
import re
import sys
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calculator_logic import calculate_net_realisation  # noqa: E402
from cloud_data_bootstrap import ensure_cloud_data, get_data_bundle_url  # noqa: E402
from src.data_contracts import FORECAST_REQUIRED_COLUMNS  # noqa: E402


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

try:
    APP_TIMEZONE = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    APP_TIMEZONE = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)
cloud_release = ensure_cloud_data(
    PROJECT_ROOT,
    get_data_bundle_url(),
)

if cloud_release is not None:
    DATABASE_PATH = Path(cloud_release["database_path"])
    PREDICTIONS_DIRECTORY = Path(
        cloud_release["predictions_directory"]
    )

DATA_RELEASE_ID = (
    cloud_release["release_id"]
    if cloud_release is not None
    else "local"
)

# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --mm-paper: #F6F1E7;
            --mm-card: #FFFDF8;
            --mm-ink: #1F2A24;
            --mm-deep: #173F32;
            --mm-green: #1F5D46;
            --mm-leaf: #3E8E63;
            --mm-sage: #E8F0E5;
            --mm-gold: #D49A1E;
            --mm-muted: #526257;
            --mm-line: #DED5C4;
            --mm-pink: #F7C9D8;
            --mm-red: #B74735;
        }

        html, body, .stApp {
            font-family: 'Manrope', 'Segoe UI', system-ui, sans-serif;
            color: var(--mm-ink);
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 92% -8%, rgba(212,154,30,.10), transparent 60%),
                radial-gradient(700px 380px at -5% 12%, rgba(62,142,99,.07), transparent 60%),
                var(--mm-paper);
        }

        .block-container {
            padding-top: 1.55rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        header.stAppHeader,
        header[data-testid="stHeader"] {
            background: linear-gradient(90deg, #F5F0E5 0%, #E8F0E5 100%) !important;
            border-bottom: 2px solid var(--mm-gold) !important;
            box-shadow: 0 2px 10px rgba(23,63,50,.07) !important;
        }

        header.stAppHeader [data-testid="stToolbar"] {
            background: transparent !important;
        }

        header.stAppHeader svg {
            color: var(--mm-deep) !important;
            fill: var(--mm-deep) !important;
        }

        header.stAppHeader [data-testid="stAppDeployButton"] {
            background: var(--mm-deep) !important;
            color: var(--mm-card) !important;
            border: 1px solid var(--mm-gold) !important;
            border-radius: 30px !important;
        }

        header.stAppHeader [data-testid="stAppDeployButton"] * {
            color: var(--mm-card) !important;
        }

        /* Sidebar: all navigation and filters remain in this pane. */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E8F0E5 0%, #F5F0E5 100%) !important;
            border-right: 1px solid #C5D5C4 !important;
            min-width: 290px !important;
        }

        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            background: transparent !important;
            padding: 1.15rem 1rem 2rem !important;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: var(--mm-deep) !important;
            font-family: 'Fraunces', Georgia, serif !important;
            font-weight: 700 !important;
        }

        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #244B3B !important;
            opacity: 1 !important;
        }

        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            font-weight: 800 !important;
            font-size: .82rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
            gap: .4rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
            background: #FFFDF8 !important;
            border: 1px solid #CBD9C9 !important;
            border-radius: 12px !important;
            padding: .62rem .78rem !important;
            margin-bottom: .18rem !important;
            box-shadow: 0 2px 6px rgba(23,63,50,.05);
            transition: background .18s ease, border-color .18s ease;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label,
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label * {
            color: var(--mm-deep) !important;
            opacity: 1 !important;
            font-weight: 700 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
            background: #E5F0E3 !important;
            border-color: #6C9879 !important;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
            background: #DDEBDD !important;
            border-color: #477B59 !important;
            box-shadow: inset 4px 0 0 var(--mm-gold), 0 3px 9px rgba(23,63,50,.08);
        }

        [data-testid="stSidebar"] input[type="radio"],
        [data-testid="stSidebar"] input[type="checkbox"] {
            accent-color: #24734E !important;
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] button[aria-label="Open"] {
            background: var(--mm-pink) !important;
            color: var(--mm-deep) !important;
            border: 0 !important;
            border-left: 1px solid #E5AFC0 !important;
            border-radius: 0 8px 8px 0 !important;
        }

        [data-testid="stSidebar"] [data-testid="stSelectbox"] button[aria-label="Open"] svg {
            color: var(--mm-deep) !important;
            fill: var(--mm-deep) !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: #FFFDF8 !important;
            border: 1px solid #C5D5C4 !important;
            border-radius: 10px !important;
            min-height: 43px !important;
            box-shadow: none !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"],
        [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] * {
            color: var(--mm-deep) !important;
        }

        [data-testid="stSidebar"] input:not([type="radio"]):not([type="checkbox"]) {
            background: #FFFDF8 !important;
            color: var(--mm-deep) !important;
            border-color: #C5D5C4 !important;
            border-radius: 9px !important;
        }

        [data-testid="stSidebar"] [data-testid="stDateInput"] input {
            font-size: .84rem !important;
            padding-left: .55rem !important;
            padding-right: .55rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stCheckbox"] > label {
            background: #FFFDF8 !important;
            border: 1px solid #D5DFD1 !important;
            border-radius: 10px !important;
            padding: .5rem .62rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stCheckbox"] label,
        [data-testid="stSidebar"] [data-testid="stCheckbox"] label * {
            color: #244B3B !important;
            opacity: 1 !important;
            font-weight: 600 !important;
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #52685A !important;
            font-size: .79rem !important;
            line-height: 1.45 !important;
        }

        [data-testid="stSidebar"] hr {
            border-color: #C5D5C4 !important;
        }

        /* Page hierarchy and reusable content styles. */
        .mm-kicker {
            color: #986A08;
            font-size: .70rem;
            font-weight: 800;
            letter-spacing: .17em;
            text-transform: uppercase;
            margin-top: .35rem;
        }

        .mm-section-title {
            color: var(--mm-deep);
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.15;
            margin: .12rem 0 .28rem;
        }

        .mm-description {
            color: var(--mm-muted);
            font-size: .91rem;
            line-height: 1.5;
            margin-bottom: .75rem;
        }

        [data-testid="stMetric"] {
            background: var(--mm-card);
            border: 1px solid var(--mm-line);
            border-radius: 15px;
            padding: 13px 15px;
            min-height: 100px;
            overflow: visible !important;
            box-shadow: 0 8px 22px -22px rgba(18,61,46,.5);
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] * {
            color: #46564B !important;
            font-weight: 700 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div,
        [data-testid="stMetricValue"] * {
            color: var(--mm-deep) !important;
            font-size: clamp(1.1rem, 1.55vw, 1.65rem) !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
        }

        /* Prevent truncation in main-area selectboxes (e.g., Snapshot date). */
        .block-container [data-testid="stSelectbox"] {
            min-width: 240px !important;
        }

        .block-container [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            min-width: 240px !important;
        }

        .block-container [data-testid="stSelectbox"] [data-baseweb="select"] > div > div:first-child {
            flex: 1 1 auto !important;
            min-width: 0 !important;
            overflow: visible !important;
        }

        .block-container [data-testid="stSelectbox"] [data-baseweb="select"] > div > div:first-child > div {
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
            max-width: none !important;
        }

        [data-testid="stCaptionContainer"] {
            color: var(--mm-muted) !important;
        }

        [data-testid="stVegaLiteChart"],
        [data-testid="stDataFrame"] {
            background: var(--mm-card) !important;
            border: 1px solid var(--mm-line) !important;
            border-radius: 14px !important;
            overflow: hidden !important;
        }

        .stButton > button,
        .stDownloadButton > button {
            background: var(--mm-green) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--mm-green) !important;
            border-radius: 9px !important;
            font-weight: 700 !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background: var(--mm-deep) !important;
            color: #FFFFFF !important;
        }

        div[data-testid="stExpander"] {
            background: rgba(255,253,248,.82);
            border: 1px solid var(--mm-line);
            border-radius: 12px;
        }

        @media (max-width: 850px) {
            .block-container { padding-top: 1rem; }
            .mm-section-title { font-size: 1.65rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SHARED DATABASE HELPERS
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
def get_database_bounds(data_release_id: str) -> tuple[date, date, int]:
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


@st.cache_data(ttl=600, show_spinner=False)
def get_commodities(data_release_id: str) -> list[str]:
    """Return distinct canonical commodities from the active database."""
    result = query_dataframe(
        f"""
        SELECT DISTINCT Canonical_Commodity AS value
        FROM {VIEW_NAME}
        WHERE Canonical_Commodity IS NOT NULL
        ORDER BY value
        """
    )
    return result["value"].dropna().astype(str).tolist()


@st.cache_data(ttl=600, show_spinner=False, max_entries=256)
def get_filter_options(data_release_id: str,
    column: str,
    commodity: str,
    state: str | None = None,
    district: str | None = None,
    market: str | None = None,
    variety: str | None = None,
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
        "isfinite(Modal_Price)",
    ]
    parameters: list[Any] = [commodity]
    for field, value in [
        ("State", state),
        ("District", district),
        ("Market", market),
        ("Variety", variety),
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
        "isfinite(Modal_Price)",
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


@st.cache_data(ttl=300, show_spinner=False, max_entries=64)
def query_market_overview(data_release_id: str,
    where_clause: str,
    query_parameters: tuple[Any, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch summary statistics, daily trend, and recent records for Page 1."""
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
            Arrival_Date, State, District, Market, Variety, Grade,
            Min_Price, Max_Price, Modal_Price, Forecast_Target_Eligible,
            Price_Quality_Status, Has_Modal_Price_Conflict,
            Has_Range_Disagreement, Source_Observation_Count
        FROM {VIEW_NAME}
        WHERE {where_clause}
        ORDER BY Arrival_Date DESC, State, District, Market, Variety, Grade
        LIMIT 500
    """

    params = list(query_parameters)
    summary = query_dataframe(summary_sql, params)
    trend = query_dataframe(trend_sql, params)
    records = query_dataframe(records_sql, params)
    return summary, trend, records


@st.cache_data(ttl=300, show_spinner="Calculating mandi peer prices...", max_entries=24)
def query_market_peer_history(data_release_id: str,
    where_clause: str,
    query_parameters: tuple[Any, ...],
    selected_state: str,
    selected_district: str,
    selected_market: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Compare one selected mandi with same-state and all-India peers.

    Exact commodity, variety, grade and date matches are used. The selected
    physical mandi is excluded from both peer groups. Each benchmark requires
    at least three distinct other physical markets.
    """
    sql = f"""
    WITH selected_rows AS (
        SELECT
            Canonical_Commodity, State, District, Market, Variety, Grade,
            Arrival_Date, Modal_Price, Forecast_Target_Eligible,
            Price_Quality_Status, Has_Modal_Price_Conflict, Has_Range_Disagreement
        FROM {VIEW_NAME}
        WHERE {where_clause}
          AND State = ? AND District = ? AND Market = ?
    ),
    selected_peer_keys AS (
        SELECT DISTINCT Canonical_Commodity, Variety, Grade, Arrival_Date
        FROM selected_rows
    ),
    peer_group_stats AS (
        SELECT
            k.Canonical_Commodity,
            k.Variety,
            k.Grade,
            k.Arrival_Date,
            MEDIAN(d.Modal_Price) FILTER (WHERE d.State = ?) AS Raw_State_Peer_Median_Price,
            COUNT(DISTINCT (d.State, d.District, d.Market)) FILTER (WHERE d.State = ?) AS State_Peer_Market_Count,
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
          AND NOT (d.State = ? AND d.District = ? AND d.Market = ?)
        GROUP BY k.Canonical_Commodity, k.Variety, k.Grade, k.Arrival_Date
    )
    SELECT
        s.*,
        CASE WHEN p.State_Peer_Market_Count >= 3
             THEN p.Raw_State_Peer_Median_Price END AS State_Peer_Median_Price,
        COALESCE(p.State_Peer_Market_Count, 0) AS State_Peer_Market_Count,
        CASE WHEN p.National_Peer_Market_Count >= 3
             THEN p.Raw_National_Peer_Median_Price END AS National_Peer_Median_Price,
        COALESCE(p.National_Peer_Market_Count, 0) AS National_Peer_Market_Count,
        CASE
            WHEN s.Forecast_Target_Eligible = TRUE
             AND s.Modal_Price > 0 AND isfinite(s.Modal_Price)
             AND p.State_Peer_Market_Count >= 3
             AND p.Raw_State_Peer_Median_Price > 0
            THEN 100.0 * (s.Modal_Price / p.Raw_State_Peer_Median_Price - 1)
        END AS State_Premium_Discount_Pct,
        CASE
            WHEN s.Forecast_Target_Eligible = TRUE
             AND s.Modal_Price > 0 AND isfinite(s.Modal_Price)
             AND p.National_Peer_Market_Count >= 3
             AND p.Raw_National_Peer_Median_Price > 0
            THEN 100.0 * (s.Modal_Price / p.Raw_National_Peer_Median_Price - 1)
        END AS National_Premium_Discount_Pct
    FROM selected_rows AS s
    LEFT JOIN peer_group_stats AS p
      ON p.Canonical_Commodity = s.Canonical_Commodity
     AND p.Variety = s.Variety
     AND p.Grade = s.Grade
     AND p.Arrival_Date = s.Arrival_Date
    ORDER BY s.Arrival_Date
    """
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
# SHARED PRESENTATION HELPERS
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
    numeric = float(value)
    if not isfinite(numeric):
        return "n/a"
    return f"₹{numeric:,.{decimals}f}"


def format_date(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{pd.Timestamp(value):%d %b %Y}"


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
    if value is None or pd.isna(value) or not isfinite(float(value)):
        return "n/a"
    return f"{float(value):+.2f}%"


def percentage_above_median(frame: pd.DataFrame, column: str) -> float | None:
    valid = frame[column].dropna()
    if valid.empty:
        return None
    return float((valid > 0).mean() * 100)


# ============================================================
# CALCULATOR DATA HELPERS
# ============================================================


@st.cache_data(ttl=300, show_spinner=False, max_entries=128)
def get_calculator_series_options(data_release_id: str,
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
        "Arrival_Date IS NOT NULL",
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
def get_calculator_market_prices(data_release_id: str,
    commodity: str,
    variety: str,
    grade: str,
) -> pd.DataFrame:
    """Get the latest eligible positive modal price for each physical mandi."""
    frame = query_dataframe(
        f"""
        SELECT State, District, Market, Arrival_Date, Modal_Price
        FROM {VIEW_NAME}
        WHERE Canonical_Commodity = ?
          AND Variety = ?
          AND Grade = ?
          AND Forecast_Target_Eligible = TRUE
          AND Arrival_Date IS NOT NULL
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
    frame = frame.dropna(subset=["Arrival_Date"]).copy()
    if frame.empty:
        return frame
    for column in ["State", "District", "Market"]:
        frame[column] = frame[column].astype(str)
    frame["Label"] = frame["Market"] + " · " + frame["District"] + ", " + frame["State"]
    return frame.sort_values("Label").reset_index(drop=True)


# ============================================================
# PAGE 1: HISTORICAL MARKET EXPLORER
# ============================================================


def render_historical_market_explorer() -> None:
    """Historical prices, selected-mandi peer comparisons and observations."""
    try:
        first_available_date, latest_available_date, total_active_rows = get_database_bounds(DATA_RELEASE_ID)
    except Exception as exc:
        st.error("MandiMitra could not open the active market database.")
        st.exception(exc)
        st.stop()

    section(
        "MARKET OVERVIEW",
        "Historical mandi prices",
        "Explore reported prices and compare a selected mandi with state and national markets.",
    )
    st.caption(
        f"Data through {latest_available_date:%d %b %Y}"
        f"  ·  {total_active_rows / 1_000_000:.2f}M records"
        f"  ·  Coverage since {first_available_date:%d %b %Y}"
    )
    st.caption("Historical government reports · Not live market quotes")

    # Filters live in the sidebar; their query semantics are unchanged.
    st.sidebar.divider()
    st.sidebar.subheader("Market filters")
    st.sidebar.caption("Choose a commodity and narrow the market location.")

    commodity_options = get_commodities(DATA_RELEASE_ID)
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

    state_options = get_filter_options(DATA_RELEASE_ID, "State", commodity)
    state_choice = st.sidebar.selectbox("State", ["All India"] + state_options)
    state = None if state_choice == "All India" else state_choice

    district = None
    if state is not None:
        district_options = get_filter_options(DATA_RELEASE_ID, "District", commodity, state=state)
        district_choice = st.sidebar.selectbox("District", ["All districts"] + district_options)
        district = None if district_choice == "All districts" else district_choice
    else:
        st.sidebar.caption("Choose a state to narrow by district and market.")

    market = None
    if state is not None and district is not None:
        market_options = get_filter_options(DATA_RELEASE_ID, "Market", commodity, state=state, district=district)
        market_choice = st.sidebar.selectbox("Market", ["All markets"] + market_options)
        market = None if market_choice == "All markets" else market_choice
    elif state is not None:
        st.sidebar.caption("Choose a district to narrow the market list.")

    variety_options = get_filter_options(DATA_RELEASE_ID,
        "Variety", commodity, state=state, district=district, market=market
    )
    variety_choice = st.sidebar.selectbox("Variety", ["All varieties"] + variety_options)
    variety = None if variety_choice == "All varieties" else variety_choice

    grade_options = get_filter_options(DATA_RELEASE_ID,
        "Grade",
        commodity,
        state=state,
        district=district,
        market=market,
        variety=variety,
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
        st.caption("Select both a start date and an end date to view prices.")
        st.stop()
    start_date, end_date = selected_date_range
    if start_date > end_date:
        st.sidebar.error("Start date must be on or before end date.")
        st.stop()

    eligible_only = st.sidebar.checkbox(
        "Show only forecast-target-eligible prices",
        value=True,
        help=(
            "Peer calculations always use eligible, positive, finite prices. "
            "Premium comparisons are hidden when the selected-market row itself is not eligible."
        ),
    )
    st.sidebar.caption("Read-only historical data")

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

    try:
        with st.spinner("Loading market overview..."):
            summary, trend, records = query_market_overview(DATA_RELEASE_ID,
                where_clause=where_clause,
                query_parameters=tuple(query_parameters),
            )
    except Exception as exc:
        st.error("The market query could not be completed.")
        st.exception(exc)
        st.stop()

    summary_row = summary.iloc[0]
    observation_count = int(summary_row["observation_count"] or 0)
    if observation_count == 0:
        st.caption("No observations match these filters. Broaden the date range or location selection.")
        st.stop()

    latest_observation_text = format_date(summary_row["latest_observation"])

    section("MARKET SNAPSHOT", "Price overview")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Observations", f"{observation_count:,}")
    metric_columns[1].metric("Markets", f"{int(summary_row['market_count']):,}")
    metric_columns[2].metric("Reporting days", f"{int(summary_row['reporting_days']):,}")
    metric_columns[3].metric("Median modal price", rupees(summary_row["median_modal_price"]))
    st.caption(
        f"{start_date:%d %b %Y} – {end_date:%d %b %Y}"
        f"  ·  Latest report: {latest_observation_text}"
    )

    conflict_rows = int(summary_row["modal_conflict_rows"] or 0)
    range_rows = int(summary_row["range_disagreement_rows"] or 0)
    if conflict_rows or range_rows:
        with st.expander("Data-quality flags", expanded=False):
            quality_columns = st.columns(2)
            quality_columns[0].metric("Modal-price conflicts", f"{conflict_rows:,}")
            quality_columns[1].metric("Price-range disagreements", f"{range_rows:,}")
            st.caption("Flags are retained for transparency. Review them when interpreting individual records.")

    st.divider()
    section("PRICE TREND", "Daily modal price")
    if not trend.empty:
        trend = trend.copy()
        trend["Arrival_Date"] = pd.to_datetime(trend["Arrival_Date"])
        chart_data = trend[["Arrival_Date", "Median_Modal_Price"]].copy()
        historical_chart = (
            alt.Chart(chart_data)
            .mark_line()
            .encode(
                x=alt.X(
                    "Arrival_Date:T",
                    title="Arrival date",
                    axis=alt.Axis(
                        tickCount={"interval": "week", "step": 2},
                        format="%b %d",
                        labelAngle=-30,
                    ),
                ),
                y=alt.Y(
                    "Median_Modal_Price:Q",
                    title="Daily median modal price (₹ per quintal)",
                ),
                tooltip=[
                    alt.Tooltip(
                        "Arrival_Date:T",
                        title="Arrival date",
                        format="%d %b %Y",
                    ),
                    alt.Tooltip(
                        "Median_Modal_Price:Q",
                        title="Median modal price (₹)",
                        format=",.2f",
                    ),
                ],
            )
            .properties(height=340)
        )

        st.altair_chart(historical_chart, width="stretch")
        with st.expander("Daily trend statistics", expanded=False):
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
            st.dataframe(
                display_trend,
                width="stretch",
                hide_index=True,
                column_config={
                    "Arrival date": st.column_config.DateColumn(format="DD MMM YYYY", width=135),
                    "Median modal price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                    "25th percentile (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                    "75th percentile (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                },
            )
    else:
        st.caption("No daily observations are available for this selection.")

    st.divider()
    section("MANDI COMPARISON", "Compare with other markets")
    if state is None or district is None or market is None:
        st.caption("Select a state, district and market in the sidebar to compare this mandi with its peers.")
    else:
        with st.spinner("Calculating state and national peer prices..."):
            try:
                peer_history = query_market_peer_history(DATA_RELEASE_ID,
                    where_clause=where_clause,
                    query_parameters=tuple(query_parameters),
                    selected_state=state,
                    selected_district=district,
                    selected_market=market,
                    start_date=start_date,
                    end_date=end_date,
                )
            except Exception as exc:
                st.error("The peer comparison could not be completed.")
                st.exception(exc)
                st.stop()

        if peer_history.empty:
            st.caption("No observations are available for this mandi and date range.")
        else:
            peer_history = peer_history.copy()
            peer_history["Series_Label"] = (
                peer_history["Variety"].astype(str) + " · " + peer_history["Grade"].astype(str)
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
                    "Variety and grade",
                    series_options,
                    index=series_options.index(selected_series_label),
                    help="Peer comparisons match one exact variety and grade.",
                )

            peer_series = peer_history.loc[
                peer_history["Series_Label"] == selected_series_label
            ].copy().sort_values("Arrival_Date")

            valid_state_days = peer_series.dropna(subset=["State_Peer_Median_Price"])
            valid_national_days = peer_series.dropna(subset=["National_Peer_Median_Price"])
            state_comparable_days = int(len(valid_state_days))
            national_comparable_days = int(len(valid_national_days))

            median_state_premium = (
                float(valid_state_days["State_Premium_Discount_Pct"].median())
                if state_comparable_days and valid_state_days["State_Premium_Discount_Pct"].notna().any()
                else None
            )
            median_national_premium = (
                float(valid_national_days["National_Premium_Discount_Pct"].median())
                if national_comparable_days and valid_national_days["National_Premium_Discount_Pct"].notna().any()
                else None
            )

            st.caption(f"{format_market_label(state, district, market)} · {commodity} · {selected_series_label}")
            peer_metrics = st.columns(4)
            peer_metrics[0].metric("Selected-mandi reports", f"{len(peer_series):,}")
            peer_metrics[1].metric("Comparable state days", f"{state_comparable_days:,}")
            peer_metrics[2].metric(f"Median vs {state}", metric_percentage(median_state_premium))
            peer_metrics[3].metric("Median vs India", metric_percentage(median_national_premium))

            days_above_state = percentage_above_median(valid_state_days, "State_Premium_Discount_Pct")
            days_above_national = percentage_above_median(valid_national_days, "National_Premium_Discount_Pct")

            with st.expander("Peer coverage details", expanded=False):
                state_peer_summary = "no qualifying days"
                if state_comparable_days:
                    counts = valid_state_days["State_Peer_Market_Count"].astype(int)
                    state_peer_summary = f"median {counts.median():.0f} markets/day; range {counts.min()}–{counts.max()}"
                national_peer_summary = "no qualifying days"
                if national_comparable_days:
                    counts = valid_national_days["National_Peer_Market_Count"].astype(int)
                    national_peer_summary = f"median {counts.median():.0f} markets/day; range {counts.min()}–{counts.max()}"
                st.write(f"Comparable all-India days: {national_comparable_days:,}")
                st.write(f"Days above state peer median: {'n/a' if days_above_state is None else f'{days_above_state:.1f}%'}")
                st.write(f"Days above all-India peer median: {'n/a' if days_above_national is None else f'{days_above_national:.1f}%'}")
                st.write(f"Same-state sample: {state_peer_summary}")
                st.write(f"National sample: {national_peer_summary}")
                st.caption("Each benchmark requires at least three distinct other eligible physical markets on the same date.")

            if not eligible_only and (~peer_series["Forecast_Target_Eligible"].fillna(False)).any():
                st.caption("Some selected-mandi rows are not forecast eligible; premium/discount values are suppressed for those rows.")
            if state_comparable_days == 0 or national_comparable_days == 0:
                missing_benchmarks = []
                if state_comparable_days == 0:
                    missing_benchmarks.append(f"state benchmark ({state})")
                if national_comparable_days == 0:
                    missing_benchmarks.append("all-India benchmark")
                st.caption("Insufficient peer coverage for: " + " and ".join(missing_benchmarks) + ".")

            st.markdown("**Mandi price vs peer medians**")
            price_chart = peer_series[[
                "Arrival_Date", "Modal_Price", "State_Peer_Median_Price", "National_Peer_Median_Price"
            ]].copy().rename(
                columns={
                    "Modal_Price": "Selected mandi",
                    "State_Peer_Median_Price": f"{state} peers",
                    "National_Peer_Median_Price": "All-India peers",
                }
            )
            st.line_chart(
                price_chart,
                x="Arrival_Date",
                y=["Selected mandi", f"{state} peers", "All-India peers"],
                x_label="Arrival date",
                y_label="Modal price (₹ per quintal)",
                width="stretch",
            )

            with st.expander("Premium or discount vs peers", expanded=False):
                premium_chart = peer_series[[
                    "Arrival_Date", "State_Premium_Discount_Pct", "National_Premium_Discount_Pct"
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
                    width="stretch",
                )

            peer_table = peer_series[[
                "Arrival_Date", "Modal_Price", "State_Peer_Median_Price",
                "State_Premium_Discount_Pct", "State_Peer_Market_Count",
                "National_Peer_Median_Price", "National_Premium_Discount_Pct",
                "National_Peer_Market_Count", "Forecast_Target_Eligible",
                "Has_Modal_Price_Conflict", "Has_Range_Disagreement",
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

            with st.expander("Daily peer-comparison data", expanded=False):
                st.dataframe(
                    peer_table,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Arrival date": st.column_config.DateColumn(format="DD MMM YYYY", width=135),
                        "Selected mandi modal price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                        f"{state} peer median (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                        f"Premium / discount vs {state} (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "All-India peer median (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                        "Premium / discount vs India (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                )

            copy_key = "peer_copy_" + sha1(
                f"{commodity}|{start_date:%Y%m%d}|{end_date:%Y%m%d}|"
                f"{state}|{district}|{market}|{selected_series_label}|{eligible_only}".encode("utf-8")
            ).hexdigest()[:16]
            with st.expander("Copy peer data", expanded=False):
                st.text_area(
                    "Copyable peer-comparison CSV (up to 500 newest rows)",
                    value=peer_table.head(500).to_csv(index=False),
                    height=200,
                    key=copy_key,
                )
            csv_download(
                peer_table,
                f"mandimitra_peer_comparison_{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv",
                "peer_comparison_csv",
                "Download peer comparison CSV",
            )

    st.divider()
    section("RECENT OBSERVATIONS", "Latest matching market records")
    if records.empty:
        st.caption("No matching records are available.")
    else:
        records = records.copy()
        records["Arrival_Date"] = pd.to_datetime(records["Arrival_Date"])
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
            width="stretch",
            hide_index=True,
            column_config={
                "Arrival date": st.column_config.DateColumn(format="DD MMM YYYY", width=135),
                "Minimum price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Maximum price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Modal price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            },
        )
        csv_download(
            display_records,
            f"mandimitra_{commodity.lower().replace(' ', '_')}_{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv",
            "observations_csv",
            "Download recent observations CSV",
        )

    with st.expander("How to interpret this page", expanded=False):
        st.markdown(
            """
            - **Modal price** is the reported modal price stored in the active conflict-aware market view.
            - The trend is the daily median across all observations matching the filters; it is not a single-mandi quote unless one mandi and one variety/grade are selected.
            - Same-state and all-India peer medians match the same commodity, variety, grade and arrival date. The selected mandi is excluded from both groups.
            - A peer median requires at least three distinct other markets with eligible, positive and finite prices on that date.
            - **Premium / discount** = (selected mandi modal price ÷ peer median − 1) × 100. It measures a price difference, not profit or net realisation.
            - Forecast-target eligibility is a data-quality and coverage screen, not a guarantee of forecast accuracy.
            - Conflict and range-disagreement flags are retained for transparency. Review them when interpreting individual records.
            - Historical observations are not live quotes or guaranteed selling prices and do not include transport, commission, wastage or other selling costs.
            """
        )
    st.caption("MandiMitra provides historical market information and decision support, not guaranteed selling prices.")


# ============================================================
# PAGE 2: FORECAST EXPLORER
# ============================================================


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
    """Load and validate a saved forecast Parquet without modifying project data."""
    del modified_ns
    connection = duckdb.connect(database=":memory:")
    try:
        frame = connection.execute("SELECT * FROM read_parquet(?)", [path_string]).fetchdf()
    finally:
        connection.close()

    missing = sorted(FORECAST_REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError("Saved forecast is missing required columns: " + ", ".join(missing))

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
    """Display saved LightGBM forecasts with concise freshness and quality details."""
    section(
        "MARKET INTELLIGENCE",
        "Price forecasts",
        "Short-term modal-price estimates for individual mandis across India.",
    )

    snapshot_paths = list_forecast_snapshot_paths()

    if not snapshot_paths:
        st.caption(
            "No saved forecast snapshots are available. "
            "Run the forecasting inference pipeline first."
        )
        st.stop()

    # Build the snapshot labels before displaying the selector.
    snapshot_labels: dict[str, str] = {}

    for snapshot_path in snapshot_paths:
        suffix = snapshot_path.stem.rsplit("_", 1)[-1]

        try:
            snapshot_date = pd.to_datetime(
                suffix, format="%Y%m%d"
            ).date()
            label = f"{snapshot_date:%d %b %Y}"
        except (TypeError, ValueError):
            label = snapshot_path.stem

        if label in snapshot_labels:
            label = f"{label} · {snapshot_path.name}"

        snapshot_labels[label] = str(snapshot_path)

    st.markdown("#### Forecast snapshot")

    snapshot_column, _ = st.columns([2, 3])

    with snapshot_column:
        snapshot_label = st.selectbox(
            "Snapshot date",
            list(snapshot_labels.keys()),
            index=0,
            key="forecast_snapshot_selector",
            width="stretch",
            help=(
                "Choose a saved forecast batch. "
                "Only dates with generated forecast archives appear here. "
                "A date missing from this list may still have historical mandi "
                "price records; it simply means no forecast was generated for that date. "
                "The snapshot date is when the forecast was generated, "
                "not the forecast target date."),
        )

    snapshot_path = Path(snapshot_labels[snapshot_label])
    st.sidebar.divider()
    st.sidebar.subheader("Forecast filters")

    try:
        forecasts = load_forecast_snapshot(str(snapshot_path), snapshot_path.stat().st_mtime_ns)
    except Exception as exc:
        st.error("MandiMitra could not read this forecast snapshot.")
        st.exception(exc)
        st.stop()

    if forecasts.empty:
        st.caption("This snapshot contains no forecast rows.")
        st.stop()

    snapshot_dates = forecasts["Data_Snapshot_Date"].dropna().dt.date.unique().tolist()
    if len(snapshot_dates) == 1:
        data_snapshot_date = snapshot_dates[0]
    elif snapshot_dates:
        data_snapshot_date = max(snapshot_dates)
        st.warning("This archive contains more than one snapshot date. The latest recorded date is shown.")
    else:
        data_snapshot_date = None
        st.warning("This archive has no valid snapshot date. Check its provenance before using the estimates.")

    today = datetime.now(APP_TIMEZONE).date()
    if data_snapshot_date is not None:
        snapshot_age_days = (today - data_snapshot_date).days

        if snapshot_age_days < 0:
            snapshot_age_text = "future dated"
        else:
            day_unit = "day" if snapshot_age_days == 1 else "days"
            snapshot_age_text = f"{snapshot_age_days} {day_unit} old"

        st.caption(f"Saved forecast archive | {snapshot_age_text}")

        with st.expander("Snapshot details", expanded=False):
            st.caption(f"Archive: {snapshot_path.name}")
            st.caption(
                "These predictions are saved estimates; opening the page "
                "does not recalculate them."
            )

        if snapshot_age_days > 1:
            st.warning(
                "This snapshot is more than one day old. "
                "Check each target date before interpreting a forecast."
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
        help="Target dates are read from the saved prediction rows.",
    )
    working = forecasts.loc[forecasts["Horizon_Days"] == horizon].copy()
    if working.empty:
        st.caption("No predictions are available for this horizon.")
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
        st.error("The selected commodity does not match the rows returned by the snapshot.")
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
        key=f"forecast_district_{commodity}_{state_choice}",
    )
    if district_choice != "All districts":
        working = working.loc[working["District"].astype(str) == district_choice].copy()

    market_options = forecast_option_values(working, "Market")
    market_choice = st.sidebar.selectbox(
        "Market", ["All markets"] + market_options,
        key=f"forecast_market_{commodity}_{state_choice}_{district_choice}",
    )
    if market_choice != "All markets":
        working = working.loc[working["Market"].astype(str) == market_choice].copy()

    variety_options = forecast_option_values(working, "Variety")
    variety_choice = st.sidebar.selectbox(
        "Variety", ["All varieties"] + variety_options,
        key=f"forecast_variety_{commodity}_{state_choice}_{district_choice}_{market_choice}",
    )
    if variety_choice != "All varieties":
        working = working.loc[working["Variety"].astype(str) == variety_choice].copy()

    grade_options = forecast_option_values(working, "Grade")
    grade_choice = st.sidebar.selectbox(
        "Grade", ["All grades"] + grade_options,
        key=f"forecast_grade_{commodity}_{state_choice}_{district_choice}_{market_choice}_{variety_choice}",
    )
    if grade_choice != "All grades":
        working = working.loc[working["Grade"].astype(str) == grade_choice].copy()

    tier_options = forecast_option_values(working, "Forecasting_Tier")
    tier_choice = st.sidebar.selectbox(
        "Coverage tier", ["All tiers"] + tier_options,
        key=f"forecast_tier_{commodity}_{horizon}",
    )
    if tier_choice != "All tiers":
        working = working.loc[working["Forecasting_Tier"].astype(str) == tier_choice].copy()

    hide_unseen = st.sidebar.checkbox(
        "Hide unseen categories",
        value=False,
        key="forecast_hide_unseen",
        help="Exclude rows containing categories not represented in the saved model vocabularies.",
    )
    if hide_unseen:
        working = working.loc[~working["Has_Unseen_Categories"].fillna(False)].copy()

    if working.empty:
        st.caption("No forecasts match these filters. Broaden one or more selections.")
        st.stop()

    # Fail closed if a widget-state or filtering mismatch occurs.
    if not working["Horizon_Days"].astype(int).eq(int(horizon)).all():
        st.error("Forecast horizon mismatch detected. No results will be displayed.")
        st.stop()
    actual_commodities = working["Canonical_Commodity"].dropna().astype(str).unique().tolist()
    if actual_commodities != [commodity]:
        st.error("Forecast commodity mismatch detected. No results will be displayed.")
        st.stop()

    st.caption(f"{commodity} · {int(horizon)}-day forecast · {state_choice}")

    working["Target_Status"] = working["Target_Date"].apply(
        lambda value: forecast_target_status(value, today)
    )
    working["Has_Unseen_Categories"] = working["Has_Unseen_Categories"].fillna(False).astype(bool)

    valid_predictions = working.loc[
        working["Predicted_Price"].map(
            lambda value: pd.notna(value) and isfinite(float(value)) and float(value) > 0
        )
    ].copy()
    if valid_predictions.empty:
        st.caption("Matching rows do not contain valid positive predicted prices.")
        st.stop()

    represented_markets = valid_predictions[["State", "District", "Market"]].drop_duplicates().shape[0]
    median_predicted_price = float(valid_predictions["Predicted_Price"].median())
    change_values = valid_predictions["Estimated_Change_Percent"].dropna()
    median_estimated_change = float(change_values.median()) if not change_values.empty else None
    unseen_count = int(valid_predictions["Has_Unseen_Categories"].sum())

    section("SAVED FORECASTS", f"{commodity} · {horizon}-day outlook")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Predictions", f"{len(valid_predictions):,}")
    metric_columns[1].metric("Markets", f"{represented_markets:,}")
    metric_columns[2].metric("Median predicted price", rupees(median_predicted_price))
    metric_columns[3].metric(
        "Median price movement",
        metric_percentage(median_estimated_change),
    )

    target_dates = valid_predictions["Target_Date"].dropna().dt.date
    if not target_dates.empty:
        if target_dates.nunique() == 1:
            target_text = f"Target date · {target_dates.iloc[0]:%d %b %Y}"
        else:
            min_target = min(target_dates)
            max_target = max(target_dates)
            if min_target.year == max_target.year:
                target_text = f"Targets · {min_target:%d %b} – {max_target:%d %b %Y}"
            else:
                target_text = f"Targets · {min_target:%d %b %Y} – {max_target:%d %b %Y}"
        status_counts = valid_predictions["Target_Status"].value_counts()
        status_text = ", ".join(f"{label}: {count:,}" for label, count in status_counts.items())
        st.caption(f"{target_text}  ·  {status_text}")

    past_targets = int((valid_predictions["Target_Status"] == "Target date passed").sum())
    if past_targets:
        st.warning(
            f"{past_targets:,} saved forecasts have target dates in the past. "
            "They remain available for outcome evaluation, not as current estimates."
        )

    if unseen_count:
        st.warning(
            f"{unseen_count:,} of {len(valid_predictions):,} visible forecasts include at least one category unseen during model training."
        )

    origin_ages = valid_predictions["Days_Since_Last_Eligible"].dropna().astype(int)
    model_versions = forecast_option_values(valid_predictions, "Model_Version")
    best_iterations = sorted(
        int(value) for value in valid_predictions["Model_Best_Iteration"].dropna().unique()
    )
    with st.expander("Forecast details", expanded=False):
        st.write(f"Model version: {', '.join(model_versions) if model_versions else 'not recorded'}")
        st.write(f"Best iteration(s): {', '.join(map(str, best_iterations)) if best_iterations else 'not recorded'}")
        if not origin_ages.empty:
            st.write(f"Origin-report age: median {origin_ages.median():.0f} days; maximum {origin_ages.max()} days before snapshot.")
            older_than_seven_days = int((origin_ages > 7).sum())
            if older_than_seven_days:
                st.warning(
                    f"{older_than_seven_days:,} forecasts use an origin observation more than seven days before the snapshot. "
                    "Review the origin date before interpreting them."
                )
        st.caption("Coverage tier describes historical reporting frequency, not model confidence. Forecasts are point estimates, not prediction intervals.")

    exact_series_keys = ["Canonical_Commodity", "State", "District", "Market", "Variety", "Grade"]
    one_series = valid_predictions[exact_series_keys].drop_duplicates().shape[0] == 1
    if one_series and len(valid_predictions) == 1:
        row = valid_predictions.iloc[0]
        st.divider()
        section("INDIVIDUAL FORECAST", f"{row['Market']} · {row['District']}, {row['State']}")
        st.caption(f"{row['Canonical_Commodity']} · {row['Variety']} · {row['Grade']}")
        change_pct = row["Estimated_Change_Percent"]
        delta_text = (
            None
            if pd.isna(change_pct) or not isfinite(float(change_pct))
            else f"{float(change_pct):+.2f}%"
        )
        detail_columns = st.columns(4)
        detail_columns[0].metric("Predicted price", rupees(row["Predicted_Price"]))
        detail_columns[1].metric("Origin price", rupees(row["Origin_Price"]))
        detail_columns[2].metric("Expected movement", rupees(row["Estimated_Change"]), delta=delta_text)
        detail_columns[3].metric("Persistence baseline", rupees(row["Persistence_Prediction"]))
        days_since_text = "n/a" if pd.isna(row["Days_Since_Last_Eligible"]) else str(int(row["Days_Since_Last_Eligible"]))
        st.caption(
            f"Origin {format_date(row['Origin_Date'])} · "
            f"Target {format_date(row['Target_Date'])} · "
            f"{days_since_text} day(s) since last eligible report · {row['Forecasting_Tier']} coverage"
        )
        comparison = pd.DataFrame(
            {
                "Price (₹ per quintal)": [
                    row["Origin_Price"],
                    row["Persistence_Prediction"],
                    row["Predicted_Price"],
                ]
            },
            index=["Origin price", "Persistence", "Model estimate"],
        ).dropna()
        if not comparison.empty:
            st.bar_chart(comparison, y="Price (₹ per quintal)", width="stretch")
        unseen_fields = [
            label for column, label in UNSEEN_CATEGORY_COLUMNS.items()
            if column in row.index and bool(row[column])
        ]
        if unseen_fields:
            st.warning("Unseen model categories: " + ", ".join(unseen_fields))

    st.divider()
    section("FORECAST TABLE", "Market-level estimates")
    display_columns = [
        "Canonical_Commodity", "State", "District", "Market", "Variety", "Grade",
        "Forecasting_Tier", "Origin_Date", "Origin_Price", "Days_Since_Last_Eligible",
        "Target_Date", "Horizon_Days", "Predicted_Price", "Persistence_Prediction",
        "Estimated_Change", "Estimated_Change_Percent", "Unseen_Category_Count",
        "Has_Unseen_Categories", "Target_Status",
    ]
    if unseen_count:
        display_columns.extend(column for column in UNSEEN_CATEGORY_COLUMNS if column in valid_predictions.columns)
    display_columns = [column for column in display_columns if column in valid_predictions.columns]

    display_frame = valid_predictions[display_columns].copy().rename(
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
        width="stretch",
        hide_index=True,
        column_config={
            "Origin date": st.column_config.DateColumn(format="DD MMM YYYY", width=135),
            "Target date": st.column_config.DateColumn(format="DD MMM YYYY", width=135),
            "Origin price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Model estimate (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Persistence baseline (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )
    if len(display_frame) > 500:
        st.caption(f"Showing 500 of {len(display_frame):,} forecasts. The CSV download includes every matching row.")

    snapshot_suffix = data_snapshot_date.strftime("%Y%m%d") if data_snapshot_date else "unknown"
    csv_download(
        display_frame,
        f"mandimitra_forecasts_{commodity.lower().replace(' ', '_')}_{horizon}d_{snapshot_suffix}.csv",
        "forecast_results_csv",
        "Download forecast results CSV",
    )

    with st.expander("How to read these forecasts", expanded=False):
        st.markdown(
            """
            - **Origin price** is the selected market-series modal price at the origin observation date.
            - **Model estimate** is the LightGBM estimate for the exact saved target date. It is not a guaranteed selling price.
            - **Persistence baseline** carries the origin price forward unchanged. It provides a simple reference, not a second model forecast.
            - **Estimated movement** is the model estimate minus the origin price, shown in rupees and as a percentage.
            - **Coverage tier** describes historical reporting coverage, not a probability or confidence score.
            - **Origin date** and reporting age show how old the source observation is. Different markets can have different origin dates in one snapshot.
            - **Unseen categories** identify values not represented in the model's saved training vocabulary and deserve extra caution.
            - Outputs are point estimates, not prediction intervals. Forecasts use saved daily snapshots, not intraday prices.
            """
        )


# ============================================================
# PAGE 3: NET REALISATION CALCULATOR
# ============================================================


def render_net_realisation_calculator() -> None:
    """Compare estimated proceeds across markets using user-entered assumptions."""
    section(
        "SELLING DECISION SUPPORT",
        "Net realisation",
        "Compare what may remain after wastage, commission, transport and other costs.",
    )

    try:
        _, latest_available_date, _ = get_database_bounds(DATA_RELEASE_ID)
    except Exception as exc:
        st.error("The calculator could not read the active market database.")
        st.exception(exc)
        return

    st.caption(f"Historical price references through {latest_available_date:%d %b %Y} · You control the assumptions")

    commodities = get_commodities(DATA_RELEASE_ID)
    if not commodities:
        st.caption("No commodities are available in the active database.")
        return

    section("1 · PRODUCE", "Choose your produce")
    produce_columns = st.columns(3)
    commodity = produce_columns[0].selectbox("Commodity", commodities, key="calc_commodity")
    varieties = get_calculator_series_options(DATA_RELEASE_ID, commodity, "Variety")
    if not varieties:
        st.caption("No eligible varieties are available for this commodity.")
        return
    variety = produce_columns[1].selectbox("Variety", varieties, key=f"calc_variety_{commodity}")
    grades = get_calculator_series_options(DATA_RELEASE_ID, commodity, "Grade", variety=variety)
    if not grades:
        st.caption("No eligible grades are available for this variety.")
        return
    grade = produce_columns[2].selectbox("Grade", grades, key=f"calc_grade_{commodity}_{variety}")

    latest = get_calculator_market_prices(DATA_RELEASE_ID, commodity, variety, grade)
    if latest.empty:
        st.caption("No eligible positive market prices are available for this produce selection.")
        return

    section("2 · QUANTITY & MARKETS", "Choose quantity and mandis")
    quantity_columns = st.columns([1, 1, 2])
    unit = quantity_columns[0].radio(
        "Unit",
        ["Quintal (100 kg)", "Kilogram"],
        horizontal=False,
        key="calc_unit",
    )
    per_kg = unit == "Kilogram"
    unit_word = "kg" if per_kg else "quintal"
    quantity = quantity_columns[1].number_input(
        f"Quantity ({unit_word})",
        min_value=0.01,
        value=1000.0 if per_kg else 10.0,
        step=50.0 if per_kg else 1.0,
        format="%.2f",
        key=f"calc_quantity_{unit_word}",
    )
    state_options = ["All India"] + sorted(latest["State"].unique().tolist())
    state_filter = quantity_columns[2].selectbox(
        "Market region", state_options,
        key=f"calc_state_filter_{commodity}_{variety}_{grade}",
    )
    market_pool = latest if state_filter == "All India" else latest.loc[latest["State"] == state_filter]
    available_labels = market_pool["Label"].tolist()
    chosen_markets = st.multiselect(
        "Compare two to five markets",
        available_labels,
        max_selections=5,
        key="calc_selected_markets_" + sha1(
            f"{commodity}|{variety}|{grade}|{state_filter}".encode("utf-8")
        ).hexdigest()[:12],
        help="Choose realistic selling options for your produce and transport situation.",
    )
    if len(chosen_markets) < 2:
        st.caption("Choose at least two mandis to calculate a comparison.")
        return

    market_selection_token = sha1("|".join(chosen_markets).encode("utf-8")).hexdigest()[:12]
    reference_market = st.selectbox(
        "Reference mandi",
        chosen_markets,
        key=f"calc_reference_market_{market_selection_token}",
        help="Market-to-market differences are measured against this reference.",
    )

    section("3 · YOUR ASSUMPTIONS", "Set expected prices and costs")
    st.caption("Historical modal prices are editable starting points. Enter realistic expected selling prices and costs.")

    result_rows: list[dict[str, Any]] = []
    for market_index, label in enumerate(chosen_markets):
        market_record = latest.loc[latest["Label"] == label].iloc[0]
        historical_price_per_quintal = float(market_record["Modal_Price"])
        historical_price = historical_price_per_quintal / 100.0 if per_kg else historical_price_per_quintal
        report_timestamp = pd.Timestamp(market_record["Arrival_Date"])
        report_date = report_timestamp.date()
        age_days = max((latest_available_date - report_date).days, 0)
        input_key = sha1(
            f"{commodity}|{variety}|{grade}|{unit_word}|{label}|{report_date.isoformat()}".encode("utf-8")
        ).hexdigest()[:16]

        with st.expander(label, expanded=(market_index == 0)):
            st.caption(f"Reference modal price: {rupees(historical_price_per_quintal)} per quintal · {report_date:%d %b %Y}")
            if age_days > 30:
                st.warning(f"Reference observation is {age_days} days behind the database end date. Check a fresher local quote.")

            price_columns = st.columns(3)
            expected_price = price_columns[0].number_input(
                f"Expected price (₹/{unit_word})",
                min_value=0.0,
                value=round(historical_price, 2),
                step=1.0 if per_kg else 50.0,
                format="%.2f",
                key=f"calc_price_{input_key}",
            )
            transport_cost = price_columns[1].number_input(
                "Transport (₹ total)",
                min_value=0.0,
                value=0.0,
                step=100.0,
                key=f"calc_transport_{input_key}",
            )
            other_costs = price_columns[2].number_input(
                "Other costs (₹ total)",
                min_value=0.0,
                value=0.0,
                step=100.0,
                key=f"calc_other_{input_key}",
            )
            fee_columns = st.columns(2)
            commission_percent = fee_columns[0].number_input(
                "Commission and fees (%)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.5,
                key=f"calc_commission_{input_key}",
            )
            wastage_percent = fee_columns[1].number_input(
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
                "Price reference date": report_timestamp,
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
    expected_price_column = f"Expected price (₹/{unit_word})"
    break_even_column = f"Break-even selling price (₹/{unit_word})"
    reference_net = float(results.loc[results["Market"] == reference_market, net_column].iloc[0])
    results["Difference vs reference market (₹)"] = results[net_column] - reference_net
    results = results.sort_values(net_column, ascending=False).reset_index(drop=True)
    results.insert(0, "Rank by estimated net", range(1, len(results) + 1))

    st.divider()
    section("4 · COMPARISON", "Estimated net realisation")
    best = results.iloc[0]
    best_columns = st.columns(3)
    best_columns[0].metric("Highest estimated net", rupees(best[net_column]))
    best_columns[1].metric(f"Net per original {unit_word}", rupees(best[per_unit_column]))
    if len(results) > 1:
        second = results.iloc[1]
        best_columns[2].metric("Difference vs next mandi", rupees(float(best[net_column] - second[net_column])))
    else:
        best_columns[2].metric("Difference vs next mandi", "n/a")
    st.caption(f"Highest calculated net: {best['Market']} · Reference mandi: {reference_market}. Results use only the assumptions entered above.")

    display_results = results.copy()
    st.dataframe(
        display_results,
        width="stretch",
        hide_index=True,
        column_config={
            "Historical modal price (₹/quintal)": st.column_config.NumberColumn(format="₹%.2f"),
            "Price reference date": st.column_config.DateColumn(format="DD MMM YYYY", width=135),
            expected_price_column: st.column_config.NumberColumn(format="₹%.2f"),
            net_column: st.column_config.NumberColumn(format="₹%.2f"),
            per_unit_column: st.column_config.NumberColumn(format="₹%.2f"),
            break_even_column: st.column_config.NumberColumn(format="₹%.2f"),
            "Gross sales after wastage (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Commission and fees (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Transport cost (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Other costs (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Difference vs reference market (₹)": st.column_config.NumberColumn(format="₹%.2f"),
        },
    )
    st.bar_chart(results.set_index("Market")[[net_column]], y=net_column, width="stretch")

    file_slug = "_".join(
        re.sub(r"[^a-z0-9_-]+", "_", value.lower()).strip("_")
        for value in [commodity, variety, grade]
    )
    csv_export = display_results.copy()
    csv_export["Price reference date"] = pd.to_datetime(csv_export["Price reference date"]).dt.strftime("%Y-%m-%d")
    csv_download(
        csv_export,
        f"mandimitra_net_realisation_{file_slug}.csv",
        "calculator_results_csv",
        "Download net realisation CSV",
    )

    with st.expander("Calculation method and assumptions", expanded=False):
        st.markdown(
            f"""
            - Quantity sold = quantity available × (1 − wastage percentage).
            - Gross sales = quantity sold × expected selling price per {unit_word}.
            - Commission and fees = gross sales × commission percentage.
            - Estimated net = gross sales − commission and fees − transport − other costs.
            - Net per original unit divides estimated net by the quantity initially available, including assumed loss.
            - Break-even price estimates the selling price needed to cover costs after wastage and commission.
            - Historical modal prices only prefill editable price inputs. Replace them with a realistic expected buyer price.
            - The calculator cannot verify crop quality, grade acceptance, buyer demand, market access or actual transport costs.
            """
        )


# ============================================================
# PAGE 4: METHODOLOGY & LIMITATIONS
# ============================================================


def render_methodology_page() -> None:
    """Explain data provenance, calculations, forecasting and limitations."""
    section(
        "PROJECT TRANSPARENCY",
        "Methodology & limitations",
        "How MandiMitra prepares market comparisons, forecasts prices and estimates net proceeds.",
    )

    try:
        first_date, latest_date, total_rows = get_database_bounds(DATA_RELEASE_ID)
        status_columns = st.columns(3)
        status_columns[0].metric("Coverage begins", first_date.strftime("%d %b %Y"))
        status_columns[1].metric("Latest arrival date", latest_date.strftime("%d %b %Y"))
        status_columns[2].metric("Market records", f"{total_rows:,}")
    except Exception:
        st.caption("Live database status is unavailable. Methodology notes remain available below.")

    with st.expander("Data source and daily refresh", expanded=True):
        st.markdown(
            """
            MandiMitra uses finalized daily agricultural market-price observations published through India's **data.gov.in / AGMARKNET** reporting system.

            - Records include commodity, state, district, market, variety, grade, arrival date and reported minimum, maximum and modal prices.
            - Source observations are normalized and reconciled into a conflict-aware daily market view. Conflicting price tuples and range disagreements remain visible as quality flags.
            - The app reads the active DuckDB view in read-only mode. Opening a page does not ingest data, train models or run inference.
            - Daily refresh is an operator-run batch process. It is not an intraday or continuous price feed.
            - An individual mandi may report less recently than the database-wide latest date. Check each observation date.
            """
        )

    with st.expander("Historical comparisons", expanded=False):
        st.markdown(
            """
            For each arrival date, MandiMitra matches the same canonical commodity, variety and grade across reporting markets.

            - The selected physical mandi is identified by State + District + Market and excluded from its own peer group.
            - The state benchmark uses other eligible physical markets in the selected state.
            - The all-India benchmark uses other eligible physical markets across India, including the selected state but excluding the selected mandi.
            - A peer median requires at least three distinct other physical markets with eligible, positive and finite modal prices on that exact date.
            - Premium / discount = (selected mandi modal price ÷ peer median − 1) × 100. It is a price difference, not profit or net realisation.
            """
        )

    with st.expander("Forecasting methodology and coverage tiers", expanded=False):
        st.markdown(
            """
            The forecasting task estimates a future modal price for the same exact market series: canonical commodity + state + district + market + variety + grade.

            - Separate LightGBM models are used for 1-, 3- and 7-calendar-day horizons.
            - Models predict log relative movement from the origin modal price. The predicted price is reconstructed as `origin modal price × exp(predicted relative movement)`.
            - Model outputs are saved in dated Parquet archives. The Forecast Explorer displays saved predictions; it does not retrain or recalculate them when opened.
            - The selected modelling population requires a recent eligible observation (no more than 30 days old) and a 90th-percentile reporting gap no greater than 7 days.
            - Reporting tiers use eligible observations in the previous 365 days: Limited (30–89), Standard (90–179) and Strong (180 or more). Tiers describe reporting coverage, not prediction confidence.
            - Unseen model categories are flagged because those values were not represented in the saved training vocabularies.
            - Forecasts are point estimates, not prediction intervals.
            """
        )

    performance = pd.DataFrame(
        [
            {"Horizon": "1 day", "Persistence WAPE": 5.0866, "LightGBM WAPE": 5.0579, "Relative WAPE improvement": 0.565},
            {"Horizon": "3 days", "Persistence WAPE": 7.4264, "LightGBM WAPE": 7.3795, "Relative WAPE improvement": 0.631},
            {"Horizon": "7 days", "Persistence WAPE": 9.7987, "LightGBM WAPE": 9.8246, "Relative WAPE improvement": -0.264},
        ]
    )
    with st.expander("Held-out model performance", expanded=False):
        st.caption("Weighted absolute percentage error (WAPE, %) against a persistence baseline that carries the origin price forward unchanged.")
        st.dataframe(
            performance,
            width="stretch",
            hide_index=True,
            column_config={
                "Persistence WAPE": st.column_config.NumberColumn(format="%.4f%%"),
                "LightGBM WAPE": st.column_config.NumberColumn(format="%.4f%%"),
                "Relative WAPE improvement": st.column_config.NumberColumn(format="%+.3f%%"),
            },
        )
        st.caption("The model was slightly better than persistence at 1 and 3 days, but slightly worse at 7 days. Improvements were modest; it does not outperform the baseline at every horizon.")

    with st.expander("Net realisation calculation", expanded=False):
        st.markdown(
            """
            The calculator starts from the latest eligible historical modal price for each selected market and exact commodity/variety/grade. Users can edit the expected selling price and enter quantity, commission, wastage, transport and other costs.

            - Quantity sold = quantity available × (1 − wastage %).
            - Gross sales = quantity sold × expected selling price.
            - Fees = gross sales × commission %.
            - Estimated net = gross sales − fees − transport − other costs.

            All inputs are scenario assumptions. The calculator cannot verify the buyer's offer, produce quality, market access, demand or realized transport costs.
            """
        )

    with st.expander("Limitations and responsible use", expanded=False):
        st.markdown(
            """
            - Historical modal prices are reported observations, not live or intraday quotes and not guaranteed prices available to an individual farmer.
            - Missing market reporting dates remain missing; MandiMitra does not invent or interpolate daily prices.
            - Peer comparisons require exact commodity, variety, grade and date matches. Some markets and dates will not have enough peer coverage.
            - Forecast eligibility is a coverage and quality screen, not proof that the next report will arrive or that a forecast will be accurate.
            - Forecasts may be less reliable for unseen categories, sparse series, unusual market shocks or changed reporting behaviour.
            - The current app does not ingest weather, arrivals, crop acreage, policy changes, transport disruptions, buyer demand or farmer-specific quality as model inputs.
            - No result is guaranteed selling advice or guaranteed profit. Check current local market conditions and actual buyer terms.
            """
        )

    st.caption("MandiMitra is an agricultural market information and decision-support project. It presents historical reports, model estimates and user-entered scenarios with their limitations.")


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
    key="workspace_navigation",
)

if selected_page == "Historical Market Explorer":
    render_historical_market_explorer()
elif selected_page == "Forecast Explorer":
    render_forecast_explorer()
elif selected_page == "Net Realisation Calculator":
    render_net_realisation_calculator()
else:
    render_methodology_page()