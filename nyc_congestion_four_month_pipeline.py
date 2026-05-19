#!/usr/bin/env python3
"""
NYC congestion pricing project pipeline (four-month enhanced version)

This version extends the prior enhanced pipeline to use four HVFHV parquet files:
- 2024-01 (year-over-year January comparison baseline)
- 2024-12 (short-run pre-policy launch baseline)
- 2025-01 (policy launch month)
- 2026-01 (one-year follow-up)

It produces three analysis windows:
1. short_run_launch      : 2024-12 + 2025-01
2. yoy_january           : 2024-01 + 2025-01
3. one_year_followup     : 2025-01 + 2026-01

Outputs include:
- descriptive figures for each window
- main OLS regressions for speed and counts for each window
- event study and placebo for short-run launch window
- heterogeneity for the short-run launch window
- MTA aggregate robustness charts / tables
- DOT optional validation (kept optional and not central)
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile

import duckdb

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR
MPLCONFIG_DIR = PROJECT_ROOT / ".matplotlib-cache"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

MAX_NEW_HVHV_MONTHS_TO_DOWNLOAD = 3
START_WITH_MONTHS = ["2025-02", "2025-03", "2025-04"]
MONTHLY_HVHV_SAMPLE_RATE = 0.004
MONTHLY_HVHV_RANDOM_SEED = 290
HVFHV_2025_PANEL_MONTHS = [f"2025-{month:02d}" for month in range(1, 13)]

CONFIG = {
    "hv_2024_01_path": "fhvhv_tripdata_2024-01.parquet",
    "hv_2024_12_path": "fhvhv_tripdata_2024-12.parquet",
    "hv_2025_01_path": "fhvhv_tripdata_2025-01.parquet",
    "hv_2026_01_path": "fhvhv_tripdata_2026-01.parquet",
    "dot_speed_path": "DotTraffic Speed.csv",
    "weather_daily_path": None,
    "mta_cbd_speeds_path": "mta_cbd_taxi_fhv_speeds.csv",
    "mta_cbd_trips_path": "mta_cbd_taxi_fhv_trips.csv",

    "output_dir": "project_outputs_four_month",
    "sample_rows_per_file": 100_000,
    "max_rows_for_trip_regression": 60_000,
    "dot_sample_rows": 40_000,
    "save_intermediate_files": True,

    "policy_start": "2025-01-05",
    "placebo_policy_start": "2024-12-20",
    "event_window_days": 21,
    "peak_hours": [7, 8, 9, 16, 17, 18, 19],
    "mta_keep_months": ["2024-12-01", "2025-01-01"],
    "mta_trip_service_type": "fhvhv",

    "cbd_zone_ids": [
        4, 12, 13, 24, 41, 42, 43, 45, 48, 50, 68, 74, 75, 79, 87,
        88, 90, 100, 103, 104, 105, 107, 113, 114, 116, 120, 125,
        127, 128, 137, 140, 141, 142, 143, 144, 148, 151, 152, 158,
        161, 162, 163, 164, 166, 170, 186, 194, 202, 209, 211, 224,
        229, 230, 231, 232, 233, 234, 236, 237, 238, 239, 246, 249,
        261, 262, 263,
    ],

    "dot_keep_boroughs": ["Manhattan"],
    "dot_speed_min": 1.0,
    "dot_speed_max": 80.0,

    "enable_transit_ridehail_analysis": True,
    "enable_transit_ridership_download": True,
    "max_transit_ridership_rows": 300_000,
    "mta_required_ridership_months": ["2024-01", "2024-12", "2025-01", "2026-01"],
    "mta_monthly_panel_start": "2024-01",
    "max_monthly_ridership_rows": 1_000,
    "max_new_hvhv_months_to_download": MAX_NEW_HVHV_MONTHS_TO_DOWNLOAD,
    "start_with_months": START_WITH_MONTHS,
    "hvhv_2025_panel_months": HVFHV_2025_PANEL_MONTHS,
    "monthly_hvhv_sample_rate": MONTHLY_HVHV_SAMPLE_RATE,
    "monthly_hvhv_random_seed": MONTHLY_HVHV_RANDOM_SEED,
    "monthly_ridehail_sample_percent": MONTHLY_HVHV_SAMPLE_RATE * 100.0,
    "monthly_ridehail_sample_seed": MONTHLY_HVHV_RANDOM_SEED,
    "max_hvhv_download_mb": 700,
    "hvhv_download_url_template": "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{month}.parquet",
    "monthly_sample_dir": "monthly_samples",
    "max_download_mb": 200,
    "request_timeout": 60,
    "transit_input_dir": "transit_inputs",
    "transit_fig_dir": "outputs/transit_ridehail",
    "transit_table_dir": "outputs/tables",
    "taxi_zone_transit_proximity_path": "transit_inputs/taxi_zone_transit_proximity.csv",
    "nyct_subway_gtfs_stops_path": "transit_inputs/nyct_subway_gtfs/stops.txt",
    "mta_subway_gtfs_url": "https://web.mta.info/developers/data/nyct/subway/google_transit.zip",
    "nyc_taxi_zones_geojson_url": "https://data.cityofnewyork.org/resource/8meu-9t5y.geojson?$limit=5000",
    "mta_subway_hourly_ridership_api": "https://data.ny.gov/resource/wujg-7c2s.json",
    "mta_subway_hourly_ridership_metadata": "https://data.ny.gov/api/views/wujg-7c2s",
    "mta_subway_hourly_ridership_2025_api": "https://data.ny.gov/resource/5wq4-mkjj.json",
    "mta_subway_hourly_ridership_2025_metadata": "https://data.ny.gov/api/views/5wq4-mkjj",
}

DEFAULT_MAJOR_HUB_ZONE_NAMES = {
    12: "World Trade Center / Battery Park",
    13: "World Trade Center / Battery Park",
    48: "Port Authority / Times Square",
    50: "Port Authority / Times Square",
    65: "Downtown Brooklyn / Jay St-MetroTech",
    87: "Fulton Center / WTC",
    88: "Fulton Center / WTC",
    97: "Atlantic Terminal / Fort Greene",
    100: "Penn Station / Bryant Park",
    107: "Union Square / Gramercy",
    129: "Jackson Heights / Roosevelt Ave",
    130: "Jamaica Center / Sutphin",
    146: "Long Island City / Queens Plaza",
    148: "Delancey-Essex / Lower East Side",
    161: "Grand Central / Times Square",
    162: "Grand Central / Midtown East",
    164: "Penn Station / Midtown South",
    170: "Grand Central / Murray Hill",
    179: "Long Island City / Court Square",
    181: "Atlantic-Barclays / Park Slope",
    186: "Penn Station / Moynihan",
    189: "Atlantic-Barclays / Prospect Heights",
    209: "Fulton Center / Seaport",
    230: "Port Authority / Times Square",
    232: "Lower East Side / Two Bridges",
    234: "Union Square / Flatiron",
    246: "Hudson Yards / Penn Station",
    255: "Williamsburg / Bedford-Lorimer",
    256: "Williamsburg / Marcy-Bedford",
    261: "World Trade Center / Tribeca",
}

MAJOR_TRANSIT_HUB_NAME_PATTERNS = [
    "times sq", "42 st", "port authority", "grand central", "penn station",
    "34 st", "herald sq", "fulton", "world trade", "wtc", "atlantic",
    "barclays", "jay st", "metrotech", "union sq", "jackson hts",
    "roosevelt av", "jamaica", "sutphin", "queens plaza", "court sq",
    "bedford", "marcy", "delancey", "essex", "hudson yards",
]

MONTH_SPECS = [
    ("hv_2024_01_path", "2024-01", "pre_january_baseline"),
    ("hv_2024_12_path", "2024-12", "pre_launch_baseline"),
    ("hv_2025_01_path", "2025-01", "policy_launch_month"),
    ("hv_2026_01_path", "2026-01", "one_year_followup_month"),
]

WINDOWS = {
    "short_run_launch": {
        "allowed_source_months": ["2024-12", "2025-01"],
        "window_post_col": "window_post",
        "title": "Short-run launch window: Dec 2024 vs Jan 2025",
        "policy_line_date": "2025-01-05",
    },
    "yoy_january": {
        "allowed_source_months": ["2024-01", "2025-01"],
        "window_post_col": "window_post",
        "title": "Year-over-year January window: Jan 2024 vs Jan 2025",
        "policy_line_date": "2025-01-05",
    },
    "one_year_followup": {
        "allowed_source_months": ["2025-01", "2026-01"],
        "window_post_col": "window_post",
        "title": "One-year follow-up: Jan 2025 vs Jan 2026",
        "policy_line_date": None,
    },
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def project_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def root_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def config_path(config_key: str) -> Path:
    return project_path(CONFIG[config_key])



def print_banner(msg: str) -> None:
    print("\n" + "=" * 80)
    print(msg)
    print("=" * 80)



def save_plot(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)



def winsorize_series(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    return s.clip(lower=lo, upper=hi)



def get_parquet_columns(parquet_path: str) -> List[str]:
    con = duckdb.connect()
    try:
        cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}')").fetch_df()["column_name"].tolist()
    finally:
        con.close()
    return cols



def sample_hvfhv_parquet(parquet_path: str, out_parquet: Path, sample_rows: int, month_tag: str, month_role: str) -> pd.DataFrame:
    print_banner(f"Sampling {parquet_path} -> {out_parquet.name}")

    available_cols = set(get_parquet_columns(parquet_path))
    fee_col = "cbd_congestion_fee" if "cbd_congestion_fee" in available_cols else None
    if fee_col is None and "congestion_surcharge" in available_cols:
        fee_col = "congestion_surcharge"

    if fee_col is None:
        fee_select = "CAST(NULL AS DOUBLE) AS cbd_congestion_fee"
        print("No cbd_congestion_fee / congestion_surcharge column found. Filling cbd_congestion_fee with null.")
    elif fee_col == "cbd_congestion_fee":
        fee_select = "cbd_congestion_fee"
        print("Using fee column: cbd_congestion_fee")
    else:
        fee_select = f"{fee_col} AS cbd_congestion_fee"
        print(f"Using fee column: {fee_col} -> cbd_congestion_fee")

    sql = f"""
    SELECT
        pickup_datetime,
        dropoff_datetime,
        PULocationID,
        DOLocationID,
        hvfhs_license_num,
        trip_miles,
        trip_time,
        base_passenger_fare,
        tolls,
        bcf,
        sales_tax,
        congestion_surcharge,
        airport_fee,
        tips,
        driver_pay,
        {fee_select}
    FROM read_parquet('{parquet_path}')
    USING SAMPLE reservoir({sample_rows} ROWS) REPEATABLE(42)
    """

    con = duckdb.connect()
    try:
        df = con.execute(sql).fetch_df()
    finally:
        con.close()

    df["source_month_tag"] = month_tag
    df["source_month_role"] = month_role
    if CONFIG["save_intermediate_files"]:
        df.to_parquet(out_parquet, index=False)
    print(f"Sampled rows: {len(df):,}")
    return df



def clean_hvfhv(df: pd.DataFrame, cbd_zone_ids: Iterable[int], policy_start: str, placebo_policy_start: str) -> pd.DataFrame:
    print_banner("Cleaning HVFHV sample and constructing project variables")

    out = df.copy()
    out["pickup_datetime"] = pd.to_datetime(out["pickup_datetime"], errors="coerce")
    out["dropoff_datetime"] = pd.to_datetime(out["dropoff_datetime"], errors="coerce")
    out["trip_time_min_from_clock"] = (out["dropoff_datetime"] - out["pickup_datetime"]).dt.total_seconds() / 60.0
    out["trip_time_min"] = pd.to_numeric(out["trip_time"], errors="coerce") / 60.0
    bad_trip_time = out["trip_time_min"].isna() | (out["trip_time_min"] <= 0)
    out.loc[bad_trip_time, "trip_time_min"] = out.loc[bad_trip_time, "trip_time_min_from_clock"]

    numeric_cols = [
        "trip_miles", "base_passenger_fare", "tolls", "bcf", "sales_tax",
        "congestion_surcharge", "airport_fee", "tips", "driver_pay", "cbd_congestion_fee"
    ]
    for col in numeric_cols:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["PULocationID"] = pd.to_numeric(out["PULocationID"], errors="coerce")
    out["DOLocationID"] = pd.to_numeric(out["DOLocationID"], errors="coerce")
    provider_map = {"HV0003": "Uber", "HV0005": "Lyft"}
    out["provider"] = out["hvfhs_license_num"].map(provider_map).fillna(out["hvfhs_license_num"].fillna("Other"))

    out["trip_date"] = pd.to_datetime(out["pickup_datetime"].dt.date)
    out["hour"] = out["pickup_datetime"].dt.hour
    out["dow"] = out["pickup_datetime"].dt.dayofweek
    out["month"] = out["pickup_datetime"].dt.month
    out["year"] = out["pickup_datetime"].dt.year
    out["is_weekend"] = out["dow"].isin([5, 6]).astype(int)
    out["peak_flag"] = out["hour"].isin(CONFIG["peak_hours"]).astype(int)

    policy_dt = pd.Timestamp(policy_start)
    placebo_dt = pd.Timestamp(placebo_policy_start)
    out["post_policy"] = (out["pickup_datetime"] >= policy_dt).astype(int)
    out["placebo_post"] = (out["pickup_datetime"] >= placebo_dt).astype(int)
    out["event_day"] = (out["trip_date"] - policy_dt.normalize()).dt.days
    out["placebo_event_day"] = (out["trip_date"] - placebo_dt.normalize()).dt.days

    cbd_zone_ids = set(int(x) for x in cbd_zone_ids)
    out["pu_in_cbd"] = out["PULocationID"].isin(cbd_zone_ids).astype(int)
    out["do_in_cbd"] = out["DOLocationID"].isin(cbd_zone_ids).astype(int)
    out["cbd_related"] = ((out["pu_in_cbd"] == 1) | (out["do_in_cbd"] == 1)).astype(int)
    out["cbd_endpoint_type"] = np.select(
        [
            (out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 1),
            (out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 0),
            (out["pu_in_cbd"] == 0) & (out["do_in_cbd"] == 1),
        ],
        ["both_cbd", "pickup_cbd_only", "dropoff_cbd_only"],
        default="non_cbd",
    )

    out["trip_miles"] = pd.to_numeric(out["trip_miles"], errors="coerce")
    out["speed_mph"] = out["trip_miles"] / (out["trip_time_min"] / 60.0)
    out["time_per_mile_min"] = out["trip_time_min"] / out["trip_miles"]

    before = len(out)
    out = out.dropna(subset=["pickup_datetime", "trip_miles", "trip_time_min", "speed_mph", "PULocationID", "DOLocationID"])
    out = out[(out["trip_miles"] > 0.2) & (out["trip_miles"] < 100)]
    out = out[(out["trip_time_min"] >= 1) & (out["trip_time_min"] <= 120)]
    out = out[(out["speed_mph"] >= 2) & (out["speed_mph"] <= 60)]
    out = out[(out["time_per_mile_min"] > 0) & (out["time_per_mile_min"] < 60)]

    out["speed_mph_w"] = winsorize_series(out["speed_mph"])
    out["trip_time_min_w"] = winsorize_series(out["trip_time_min"])
    out["time_per_mile_min_w"] = winsorize_series(out["time_per_mile_min"])

    out["window_short_run_launch"] = out["source_month_tag"].isin(WINDOWS["short_run_launch"]["allowed_source_months"]).astype(int)
    out["window_yoy_january"] = out["source_month_tag"].isin(WINDOWS["yoy_january"]["allowed_source_months"]).astype(int)
    out["window_one_year_followup"] = out["source_month_tag"].isin(WINDOWS["one_year_followup"]["allowed_source_months"]).astype(int)

    # window-specific post indicators
    out["short_run_post"] = (out["source_month_tag"] == "2025-01").astype(int)
    out["yoy_january_post"] = (out["source_month_tag"] == "2025-01").astype(int)
    out["one_year_followup_post"] = (out["source_month_tag"] == "2026-01").astype(int)

    after = len(out)
    print(f"Rows before cleaning: {before:,}")
    print(f"Rows after cleaning : {after:,}")
    print(f"Rows removed        : {before - after:,}")
    return out.reset_index(drop=True)



def build_daily_hour_panel(clean_df: pd.DataFrame) -> pd.DataFrame:
    panel = (
        clean_df
        .groupby([
            "trip_date", "hour", "dow", "is_weekend", "peak_flag", "provider",
            "post_policy", "placebo_post", "cbd_related", "cbd_endpoint_type", "event_day",
            "source_month_tag", "source_month_role", "year",
            "window_short_run_launch", "window_yoy_january", "window_one_year_followup",
            "short_run_post", "yoy_january_post", "one_year_followup_post",
        ], as_index=False)
        .agg(
            trip_count=("speed_mph", "size"),
            median_speed_mph=("speed_mph_w", "median"),
            mean_speed_mph=("speed_mph_w", "mean"),
            median_trip_time_min=("trip_time_min_w", "median"),
            median_time_per_mile_min=("time_per_mile_min_w", "median"),
            mean_cbd_fee=("cbd_congestion_fee", "mean"),
        )
    )
    panel["log_trip_count"] = np.log1p(panel["trip_count"])
    return panel



def detect_weather_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols = {c.lower(): c for c in df.columns}

    def pick(cands: List[str]) -> Optional[str]:
        for cand in cands:
            for k, v in cols.items():
                if cand == k or cand in k:
                    return v
        return None

    return {
        "date": pick(["date", "day", "datetime"]),
        "prcp": pick(["prcp", "precipitation", "precip", "rain"]),
        "snow": pick(["snow", "snowfall", "snwd", "snow_depth"]),
        "tavg": pick(["tavg", "avg_temp", "temperature", "temp", "tmean"]),
        "tmax": pick(["tmax", "max_temp"]),
        "tmin": pick(["tmin", "min_temp"]),
    }



def process_weather_data(weather_path: str, out_dir: Path) -> Optional[pd.DataFrame]:
    print_banner("Processing optional daily weather data")
    df = pd.read_csv(weather_path)
    colmap = detect_weather_columns(df)
    if not colmap["date"]:
        print("Could not detect weather date column. Skipping weather step.")
        return None

    out = pd.DataFrame()
    out["trip_date"] = pd.to_datetime(df[colmap["date"]], errors="coerce").dt.floor("D")

    if colmap["prcp"]:
        out["weather_prcp"] = pd.to_numeric(df[colmap["prcp"]], errors="coerce").fillna(0)
    else:
        out["weather_prcp"] = 0.0
    if colmap["snow"]:
        out["weather_snow"] = pd.to_numeric(df[colmap["snow"]], errors="coerce").fillna(0)
    else:
        out["weather_snow"] = 0.0

    temp_candidates = []
    for c in [colmap["tavg"], colmap["tmax"], colmap["tmin"]]:
        if c:
            temp_candidates.append(pd.to_numeric(df[c], errors="coerce"))
    if temp_candidates:
        temp_df = pd.concat(temp_candidates, axis=1)
        out["weather_temp"] = temp_df.mean(axis=1)
    else:
        out["weather_temp"] = np.nan

    out = out.dropna(subset=["trip_date"]).groupby("trip_date", as_index=False).agg(
        weather_prcp=("weather_prcp", "mean"),
        weather_snow=("weather_snow", "mean"),
        weather_temp=("weather_temp", "mean"),
    )
    out["weather_rain_flag"] = (out["weather_prcp"] > 0).astype(int)
    out["weather_snow_flag"] = (out["weather_snow"] > 0).astype(int)
    out.to_csv(out_dir / "weather_daily_clean.csv", index=False)
    return out



def merge_weather(clean_df: pd.DataFrame, panel: pd.DataFrame, weather_df: Optional[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if weather_df is None:
        return clean_df, panel
    clean_df = clean_df.merge(weather_df, on="trip_date", how="left")
    panel = panel.merge(weather_df, on="trip_date", how="left")
    for col in ["weather_prcp", "weather_snow", "weather_temp", "weather_rain_flag", "weather_snow_flag"]:
        if col not in clean_df.columns:
            clean_df[col] = np.nan
        if col not in panel.columns:
            panel[col] = np.nan
    return clean_df, panel



def subset_for_window(clean_df: pd.DataFrame, panel: pd.DataFrame, window_key: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    flag_col = {
        "short_run_launch": "window_short_run_launch",
        "yoy_january": "window_yoy_january",
        "one_year_followup": "window_one_year_followup",
    }[window_key]
    clean_sub = clean_df[clean_df[flag_col] == 1].copy()
    panel_sub = panel[panel[flag_col] == 1].copy()
    post_col = {
        "short_run_launch": "short_run_post",
        "yoy_january": "yoy_january_post",
        "one_year_followup": "one_year_followup_post",
    }[window_key]
    clean_sub["window_post"] = clean_sub[post_col]
    panel_sub["window_post"] = panel_sub[post_col]
    return clean_sub, panel_sub, post_col



def plot_daily_speed(panel: pd.DataFrame, out_dir: Path, window_key: str) -> None:
    daily = panel.groupby(["trip_date", "cbd_related"], as_index=False).agg(median_speed_mph=("median_speed_mph", "mean"))
    fig, ax = plt.subplots(figsize=(11, 5))
    for cbd_val, label in [(1, "CBD-related"), (0, "Non-CBD")]:
        sub = daily[daily["cbd_related"] == cbd_val].sort_values("trip_date")
        ax.plot(sub["trip_date"], sub["median_speed_mph"], label=label)
    policy_line = WINDOWS[window_key]["policy_line_date"]
    if policy_line:
        ax.axvline(pd.Timestamp(policy_line), linestyle="--")
    ax.set_title(f"Daily median trip speed | {window_key}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Median speed (mph)")
    ax.legend()
    save_plot(fig, out_dir / f"{window_key}_fig_01_daily_median_speed.png")



def plot_daily_counts(panel: pd.DataFrame, out_dir: Path, window_key: str) -> None:
    daily = panel.groupby(["trip_date", "cbd_related"], as_index=False).agg(trip_count=("trip_count", "sum"))
    fig, ax = plt.subplots(figsize=(11, 5))
    for cbd_val, label in [(1, "CBD-related"), (0, "Non-CBD")]:
        sub = daily[daily["cbd_related"] == cbd_val].sort_values("trip_date")
        ax.plot(sub["trip_date"], sub["trip_count"], label=label)
    policy_line = WINDOWS[window_key]["policy_line_date"]
    if policy_line:
        ax.axvline(pd.Timestamp(policy_line), linestyle="--")
    ax.set_title(f"Daily trip counts | {window_key}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Trips")
    ax.legend()
    save_plot(fig, out_dir / f"{window_key}_fig_02_daily_trip_counts.png")



def plot_hourly_heatmap(clean_df: pd.DataFrame, out_dir: Path, window_key: str) -> None:
    tmp = clean_df.groupby(["is_weekend", "hour"], as_index=False).agg(median_speed_mph=("speed_mph_w", "median"))
    tmp["day_type"] = tmp["is_weekend"].map({0: "Weekday", 1: "Weekend"})
    piv = tmp.pivot(index="day_type", columns="hour", values="median_speed_mph")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    im = ax.imshow(piv.values, aspect="auto")
    ax.set_title(f"Median speed by hour and day type | {window_key}")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns)
    ax.set_xlabel("Hour of day")
    fig.colorbar(im, ax=ax, label="mph")
    save_plot(fig, out_dir / f"{window_key}_fig_03_hourly_speed_heatmap.png")



def plot_provider_comparison(clean_df: pd.DataFrame, out_dir: Path, window_key: str) -> None:
    tmp = clean_df.groupby(["provider", "cbd_related"], as_index=False).agg(median_speed_mph=("speed_mph_w", "median"), trips=("speed_mph_w", "size"))
    tmp["label"] = tmp["provider"] + " | CBD=" + tmp["cbd_related"].astype(str)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(tmp["label"], tmp["median_speed_mph"])
    ax.set_title(f"Provider comparison: median speed | {window_key}")
    ax.set_ylabel("Median speed (mph)")
    ax.set_xlabel("Provider group")
    ax.tick_params(axis="x", rotation=45)
    save_plot(fig, out_dir / f"{window_key}_fig_04_provider_speed_comparison.png")



def build_event_study_daily(panel: pd.DataFrame, value_col: str, window_days: int) -> pd.DataFrame:
    df = panel[(panel["event_day"] >= -window_days) & (panel["event_day"] <= window_days)].copy()
    daily = df.groupby(["event_day", "cbd_related"], as_index=False).agg(value=(value_col, "mean"))
    piv = daily.pivot(index="event_day", columns="cbd_related", values="value").reset_index()
    piv.columns = ["event_day", "non_cbd", "cbd"]
    piv["gap_cbd_minus_non_cbd"] = piv["cbd"] - piv["non_cbd"]
    return piv



def plot_event_study_speed(panel: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    daily = build_event_study_daily(panel, "median_speed_mph", CONFIG["event_window_days"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["event_day"], daily["cbd"], label="CBD-related")
    ax.plot(daily["event_day"], daily["non_cbd"], label="Non-CBD")
    ax.axvline(0, linestyle="--")
    ax.set_title("Event-study: daily median speed around policy start")
    ax.set_xlabel("Days relative to Jan 5, 2025")
    ax.set_ylabel("Median speed (mph)")
    ax.legend()
    save_plot(fig, out_dir / "short_run_launch_fig_06_event_study_speed.png")
    daily.to_csv(out_dir / "short_run_launch_event_study_daily_speed.csv", index=False)
    return daily



def plot_event_study_counts(panel: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    daily = build_event_study_daily(panel, "trip_count", CONFIG["event_window_days"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["event_day"], daily["cbd"], label="CBD-related")
    ax.plot(daily["event_day"], daily["non_cbd"], label="Non-CBD")
    ax.axvline(0, linestyle="--")
    ax.set_title("Event-study: daily trip counts around policy start")
    ax.set_xlabel("Days relative to Jan 5, 2025")
    ax.set_ylabel("Trips")
    ax.legend()
    save_plot(fig, out_dir / "short_run_launch_fig_07_event_study_counts.png")
    daily.to_csv(out_dir / "short_run_launch_event_study_daily_counts.csv", index=False)
    return daily



def run_count_regression(panel: pd.DataFrame, out_dir: Path, window_key: str) -> None:
    print_banner(f"Running count regression | {window_key}")
    weather_terms = " + weather_prcp + weather_snow + weather_temp" if "weather_prcp" in panel.columns else ""
    formula = f"log_trip_count ~ window_post * cbd_related + C(hour) + C(dow) + C(provider){weather_terms}"
    model = smf.ols(formula, data=panel).fit(cov_type="HC1")
    (out_dir / f"{window_key}_reg_count_ols.txt").write_text(model.summary().as_text(), encoding="utf-8")
    pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "se": model.bse.values,
        "pvalue": model.pvalues.values,
    }).to_csv(out_dir / f"{window_key}_reg_count_ols_coefficients.csv", index=False)



def run_trip_speed_regression(clean_df: pd.DataFrame, out_dir: Path, max_rows: int, window_key: str) -> None:
    print_banner(f"Running trip-level speed regression | {window_key}")
    df = clean_df.sample(n=min(len(clean_df), max_rows), random_state=42).copy()
    df["log_speed"] = np.log(df["speed_mph_w"])
    weather_terms = " + weather_prcp + weather_snow + weather_temp" if "weather_prcp" in df.columns else ""
    formula = f"log_speed ~ window_post * cbd_related + C(hour) + C(dow) + C(provider){weather_terms}"
    model = smf.ols(formula, data=df).fit(cov_type="HC1")
    (out_dir / f"{window_key}_reg_trip_speed_ols.txt").write_text(model.summary().as_text(), encoding="utf-8")
    pd.DataFrame({
        "term": model.params.index,
        "coef": model.params.values,
        "se": model.bse.values,
        "pvalue": model.pvalues.values,
    }).to_csv(out_dir / f"{window_key}_reg_trip_speed_ols_coefficients.csv", index=False)



def run_event_study_regressions(clean_df: pd.DataFrame, panel: pd.DataFrame, out_dir: Path) -> None:
    print_banner("Running event-study regressions | short_run_launch")
    df = clean_df[(clean_df["event_day"] >= -CONFIG["event_window_days"]) & (clean_df["event_day"] <= CONFIG["event_window_days"])].copy()
    df = df[df["event_day"] != -1].copy()
    df["event_day_str"] = df["event_day"].astype(int).astype(str)
    df["log_speed"] = np.log(df["speed_mph_w"])
    formula_speed = "log_speed ~ C(event_day_str, Treatment(reference='-2')) * cbd_related + C(hour) + C(dow) + C(provider)"
    model_speed = smf.ols(formula_speed, data=df).fit(cov_type="HC1")
    (out_dir / "short_run_launch_reg_event_study_speed.txt").write_text(model_speed.summary().as_text(), encoding="utf-8")

    pan = panel[(panel["event_day"] >= -CONFIG["event_window_days"]) & (panel["event_day"] <= CONFIG["event_window_days"])].copy()
    pan = pan[pan["event_day"] != -1].copy()
    pan["event_day_str"] = pan["event_day"].astype(int).astype(str)
    formula_count = "log_trip_count ~ C(event_day_str, Treatment(reference='-2')) * cbd_related + C(hour) + C(dow) + C(provider)"
    model_count = smf.ols(formula_count, data=pan).fit(cov_type="HC1")
    (out_dir / "short_run_launch_reg_event_study_count.txt").write_text(model_count.summary().as_text(), encoding="utf-8")

    rows = []
    for term, coef in model_speed.params.items():
        if "cbd_related" in term and "event_day_str" in term:
            rows.append({"term": term, "coef": coef, "se": model_speed.bse[term], "pvalue": model_speed.pvalues[term], "model": "speed"})
    for term, coef in model_count.params.items():
        if "cbd_related" in term and "event_day_str" in term:
            rows.append({"term": term, "coef": coef, "se": model_count.bse[term], "pvalue": model_count.pvalues[term], "model": "count"})
    pd.DataFrame(rows).to_csv(out_dir / "short_run_launch_event_study_interaction_coefficients.csv", index=False)



def run_heterogeneity(clean_df: pd.DataFrame, out_dir: Path, max_rows: int) -> None:
    print_banner("Running heterogeneity regressions | short_run_launch")
    base = clean_df.sample(n=min(len(clean_df), max_rows), random_state=42).copy()
    base["log_speed"] = np.log(base["speed_mph_w"])

    specs = {
        "weekday_only": base[base["is_weekend"] == 0],
        "weekend_only": base[base["is_weekend"] == 1],
        "peak_only": base[base["peak_flag"] == 1],
        "offpeak_only": base[base["peak_flag"] == 0],
        "uber_only": base[base["provider"] == "Uber"],
        "lyft_only": base[base["provider"] == "Lyft"],
    }

    rows = []
    for name, df in specs.items():
        if len(df) < 500:
            continue
        model = smf.ols("log_speed ~ window_post * cbd_related + C(hour) + C(dow)", data=df).fit(cov_type="HC1")
        rows.append({
            "sample": name,
            "n": len(df),
            "interaction_coef": model.params.get("window_post:cbd_related", np.nan),
            "interaction_se": model.bse.get("window_post:cbd_related", np.nan),
            "interaction_pvalue": model.pvalues.get("window_post:cbd_related", np.nan),
        })

    endpoint_summary = (
        clean_df.groupby(["window_post", "cbd_endpoint_type"], as_index=False)
        .agg(
            trips=("speed_mph_w", "size"),
            median_speed_mph=("speed_mph_w", "median"),
            median_trip_time_min=("trip_time_min_w", "median"),
        )
    )
    endpoint_summary.to_csv(out_dir / "short_run_launch_heterogeneity_endpoint_summary.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "short_run_launch_heterogeneity_speed_interactions.csv", index=False)



def run_placebo_tests(clean_df: pd.DataFrame, panel: pd.DataFrame, out_dir: Path, max_rows: int) -> None:
    print_banner("Running placebo tests | short_run_launch")
    df = clean_df[clean_df["pickup_datetime"] < pd.Timestamp(CONFIG["policy_start"])].copy()
    df = df.sample(n=min(len(df), max_rows), random_state=42)
    df["log_speed"] = np.log(df["speed_mph_w"])
    speed_model = smf.ols("log_speed ~ placebo_post * cbd_related + C(hour) + C(dow) + C(provider)", data=df).fit(cov_type="HC1")

    pan = panel[panel["trip_date"] < pd.Timestamp(CONFIG["policy_start"])].copy()
    count_model = smf.ols("log_trip_count ~ placebo_post * cbd_related + C(hour) + C(dow) + C(provider)", data=pan).fit(cov_type="HC1")

    rows = []
    for label, model, term in [
        ("speed_placebo", speed_model, "placebo_post:cbd_related"),
        ("count_placebo", count_model, "placebo_post:cbd_related"),
    ]:
        rows.append({
            "model": label,
            "term": term,
            "coef": model.params.get(term, np.nan),
            "se": model.bse.get(term, np.nan),
            "pvalue": model.pvalues.get(term, np.nan),
        })
    pd.DataFrame(rows).to_csv(out_dir / "short_run_launch_placebo_test_results.csv", index=False)
    (out_dir / "short_run_launch_reg_placebo_speed.txt").write_text(speed_model.summary().as_text(), encoding="utf-8")
    (out_dir / "short_run_launch_reg_placebo_count.txt").write_text(count_model.summary().as_text(), encoding="utf-8")



def detect_dot_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols_lower = {c.lower(): c for c in df.columns}

    def find_first(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            for k, v in cols_lower.items():
                if cand == k or cand in k:
                    return v
        return None

    return {
        "datetime": find_first(["data_as_of", "timestamp", "datetime", "date", "measurement_tstamp"]),
        "speed": find_first(["speed", "avg_speed", "average_speed"]),
        "travel_time": find_first(["traveltime", "travel_time", "avg_travel_time"]),
        "borough": find_first(["borough"]),
        "link_name": find_first(["linkname", "link_name", "street", "segment_name"]),
    }



def process_dot_data(dot_path: str, out_dir: Path) -> Optional[pd.DataFrame]:
    print_banner("Processing optional DOT traffic speed data")
    dot = pd.read_csv(dot_path)
    original_rows = len(dot)
    if len(dot) > CONFIG["dot_sample_rows"]:
        dot = dot.sample(n=CONFIG["dot_sample_rows"], random_state=42).copy()
        print(f"DOT rows sampled down from {original_rows:,} to {len(dot):,}")
    else:
        print(f"DOT rows kept as-is: {len(dot):,}")
    if CONFIG["save_intermediate_files"]:
        dot.to_csv(out_dir / "dot_sample_small.csv", index=False)

    colmap = detect_dot_columns(dot)
    if not colmap["datetime"] or not colmap["speed"]:
        print("Could not detect DOT datetime/speed columns automatically. Skipping DOT step.")
        return None

    dt_col = colmap["datetime"]
    speed_col = colmap["speed"]
    borough_col = colmap["borough"]
    link_col = colmap["link_name"]

    dot[dt_col] = pd.to_datetime(dot[dt_col], errors="coerce")
    dot[speed_col] = pd.to_numeric(dot[speed_col], errors="coerce")
    dot = dot.dropna(subset=[dt_col, speed_col])
    dot = dot[(dot[speed_col] >= CONFIG["dot_speed_min"]) & (dot[speed_col] <= CONFIG["dot_speed_max"])]
    if borough_col is not None:
        dot = dot[dot[borough_col].isin(CONFIG["dot_keep_boroughs"])]

    dot["trip_date"] = dot[dt_col].dt.floor("D")
    dot["hour"] = dot[dt_col].dt.hour
    dot["post_policy"] = (dot[dt_col] >= pd.Timestamp(CONFIG["policy_start"])).astype(int)
    dot["link_name_clean"] = dot[link_col].astype(str) if link_col else "Unknown"
    daily = dot.groupby(["trip_date", "hour", "post_policy", "link_name_clean"], as_index=False).agg(mean_speed_mph=(speed_col, "mean"))
    daily.to_csv(out_dir / "dot_daily_hour_speeds.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_df = daily.groupby(["trip_date", "post_policy"], as_index=False)["mean_speed_mph"].mean()
    for pval, label in [(0, "Pre-policy"), (1, "Post-policy")]:
        sub = plot_df[plot_df["post_policy"] == pval].sort_values("trip_date")
        ax.plot(sub["trip_date"], sub["mean_speed_mph"], label=label)
    ax.set_title("DOT corridor speed validation")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean speed (mph)")
    ax.legend()
    save_plot(fig, out_dir / "fig_dot_daily_speed_validation.png")
    return daily



def detect_mta_cols(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols = {c.lower(): c for c in df.columns}

    def pick(cands: List[str]) -> Optional[str]:
        for cand in cands:
            for k, v in cols.items():
                if cand == k or cand in k:
                    return v
        return None

    return {
        "month": pick(["month", "date"]),
        "zone": pick(["zone", "area"]),
        "service_type": pick(["service type", "service_type", "service"]),
        "speed": pick(["zonal speed", "speed", "average_speed", "avg_speed"]),
        "trips": pick(["trips", "trip_count", "avg_daily_trips"]),
        "day_type": pick(["day type", "day_type"]),
        "time_period": pick(["time period", "time_period", "period"]),
        "cbd_relation": pick(["cbd relation", "cbd_relation", "relation"]),
    }



def process_mta_aggregate_dataset(csv_path: str, out_dir: Path, dataset_kind: str) -> Optional[pd.DataFrame]:
    print_banner(f"Processing optional MTA aggregate {dataset_kind} data")
    df = pd.read_csv(csv_path)
    colmap = detect_mta_cols(df)
    if not colmap["month"]:
        print(f"Could not detect month column in MTA {dataset_kind} dataset. Skipping.")
        return None

    df["month"] = pd.to_datetime(df[colmap["month"]], errors="coerce")
    df = df.dropna(subset=["month"])
    keep_months = set(pd.to_datetime(CONFIG["mta_keep_months"]))
    df = df[df["month"].isin(keep_months)].copy()

    keep_cols = ["month"]
    for key in ["zone", "service_type", "day_type", "time_period", "speed", "trips", "cbd_relation"]:
        if colmap.get(key):
            keep_cols.append(colmap[key])
    out = df[keep_cols].copy()
    rename_map = {v: k for k, v in colmap.items() if v in out.columns}
    out = out.rename(columns=rename_map)

    if dataset_kind == "speeds":
        out = out.sort_values(["zone", "month"]) if "zone" in out.columns else out.sort_values("month")
        out.to_csv(out_dir / "mta_aggregate_speeds_clean.csv", index=False)

        fig, ax = plt.subplots(figsize=(8.5, 5))
        if "zone" in out.columns:
            for zone, g in out.groupby("zone"):
                ax.plot(g["month"], pd.to_numeric(g["speed"], errors="coerce"), marker="o", label=str(zone))
            ax.legend()
        else:
            ax.plot(out["month"], pd.to_numeric(out["speed"], errors="coerce"), marker="o")
        ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--")
        ax.set_title("MTA aggregate CBD taxi/FHV speeds")
        ax.set_xlabel("Month")
        ax.set_ylabel("Speed")
        save_plot(fig, out_dir / "fig_08_mta_aggregate_speeds.png")
        return out

    if dataset_kind == "trips":
        if "service_type" in out.columns:
            out = out[out["service_type"].astype(str).str.lower() == CONFIG["mta_trip_service_type"]].copy()
        out.to_csv(out_dir / "mta_aggregate_trips_clean.csv", index=False)

        if "cbd_relation" in out.columns:
            summary = out.groupby(["month", "cbd_relation"], as_index=False).agg(trips=("trips", "sum"))
            summary = summary.sort_values(["cbd_relation", "month"])
            summary.to_csv(out_dir / "mta_aggregate_trips_summary.csv", index=False)

            fig, ax = plt.subplots(figsize=(10, 5))
            for rel, g in summary.groupby("cbd_relation"):
                ax.plot(g["month"], pd.to_numeric(g["trips"], errors="coerce"), marker="o", label=str(rel))
            ax.legend()
        else:
            summary = out.groupby(["month"], as_index=False).agg(trips=("trips", "sum"))
            summary.to_csv(out_dir / "mta_aggregate_trips_summary.csv", index=False)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(summary["month"], pd.to_numeric(summary["trips"], errors="coerce"), marker="o")

        ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--")
        ax.set_title("MTA aggregate FHVHV trips by CBD relation")
        ax.set_xlabel("Month")
        ax.set_ylabel("Trips")
        save_plot(fig, out_dir / "fig_09_mta_aggregate_trips.png")
        return out

    return None



def export_summary_tables(clean_df: pd.DataFrame, panel: pd.DataFrame, out_dir: Path) -> None:
    print_banner("Exporting summary tables")
    pd.DataFrame({
        "metric": [
            "rows_clean", "share_post_policy", "share_cbd_related", "median_speed_mph",
            "median_trip_time_min", "median_time_per_mile_min",
        ],
        "value": [
            len(clean_df), clean_df["post_policy"].mean(), clean_df["cbd_related"].mean(),
            clean_df["speed_mph_w"].median(), clean_df["trip_time_min_w"].median(),
            clean_df["time_per_mile_min_w"].median(),
        ]
    }).to_csv(out_dir / "summary_overall.csv", index=False)

    clean_df.groupby(["source_month_tag", "cbd_related", "provider"], as_index=False).agg(
        trips=("speed_mph_w", "size"),
        median_speed_mph=("speed_mph_w", "median"),
        median_trip_time_min=("trip_time_min_w", "median"),
        median_time_per_mile_min=("time_per_mile_min_w", "median"),
        mean_cbd_fee=("cbd_congestion_fee", "mean"),
    ).to_csv(out_dir / "summary_by_group.csv", index=False)

    panel.head(3000).to_csv(out_dir / "panel_preview.csv", index=False)



def write_project_readme(out_dir: Path) -> None:
    lines = [
        "Outputs created by nyc_congestion_four_month_pipeline.py",
        "",
        "Analysis windows:",
        "- short_run_launch      : 2024-12 + 2025-01",
        "- yoy_january           : 2024-01 + 2025-01",
        "- one_year_followup     : 2025-01 + 2026-01",
        "",
        "Core outputs:",
        "- short_run_launch_fig_01_daily_median_speed.png",
        "- short_run_launch_fig_02_daily_trip_counts.png",
        "- short_run_launch_fig_06_event_study_speed.png",
        "- short_run_launch_fig_07_event_study_counts.png",
        "- short_run_launch_heterogeneity_speed_interactions.csv",
        "- short_run_launch_placebo_test_results.csv",
        "- yoy_january_reg_trip_speed_ols_coefficients.csv",
        "- one_year_followup_reg_trip_speed_ols_coefficients.csv",
        "- fig_08_mta_aggregate_speeds.png",
        "- fig_09_mta_aggregate_trips.png",
        "- outputs/tables/composition_deep_dive_summary.csv",
        "- outputs/tables/reliability_deep_dive_summary.csv",
        "- outputs/tables/who_benefits_speed_summary.csv",
        "- outputs/tables/deep_dive_regression_key_coefficients.csv",
        "- outputs/transit_ridehail/fig_composition_by_cbd_relation.png",
        "- outputs/transit_ridehail/fig_slow_trip_share_prepost.png",
        "- outputs/transit_ridehail/fig_speed_gain_by_segment.png",
    ]
    (out_dir / "README_four_month_outputs.txt").write_text("\n".join(lines), encoding="utf-8")



def run_window_analyses(clean_sub: pd.DataFrame, panel_sub: pd.DataFrame, out_dir: Path, window_key: str) -> None:
    plot_daily_speed(panel_sub, out_dir, window_key)
    plot_daily_counts(panel_sub, out_dir, window_key)
    plot_hourly_heatmap(clean_sub, out_dir, window_key)
    plot_provider_comparison(clean_sub, out_dir, window_key)
    run_count_regression(panel_sub, out_dir, window_key)
    run_trip_speed_regression(clean_sub, out_dir, CONFIG["max_rows_for_trip_regression"], window_key)

    if window_key == "short_run_launch":
        plot_event_study_speed(panel_sub, out_dir)
        plot_event_study_counts(panel_sub, out_dir)
        run_event_study_regressions(clean_sub, panel_sub, out_dir)
        run_heterogeneity(clean_sub, out_dir, CONFIG["max_rows_for_trip_regression"])
        run_placebo_tests(clean_sub, panel_sub, out_dir, CONFIG["max_rows_for_trip_regression"])


# ---------------------------------------------------------------------------
# Transit / ride-hailing extension
# ---------------------------------------------------------------------------

def transit_input_dir() -> Path:
    return config_path("transit_input_dir")


def monthly_sample_dir() -> Path:
    return config_path("monthly_sample_dir")


def transit_fig_dir() -> Path:
    return root_path(CONFIG["transit_fig_dir"])


def transit_table_dir() -> Path:
    return root_path(CONFIG["transit_table_dir"])


def transit_summary_path() -> Path:
    return transit_fig_dir() / "transit_ridehail_summary.md"


def transit_warn(msg: str, warnings: List[str]) -> None:
    warnings.append(msg)
    print(f"[WARN] {msg}")


def pick_column(cols: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    lower_to_actual = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_to_actual:
            return lower_to_actual[cand.lower()]
    for cand in candidates:
        cand_l = cand.lower()
        for c in cols:
            if cand_l in c.lower():
                return c
    return None


def normalize_binary_col(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    out = s.copy()
    if out.dtype == object:
        out = out.astype(str).str.strip().str.lower().map({
            "1": 1, "true": 1, "yes": 1, "y": 1, "near": 1,
            "0": 0, "false": 0, "no": 0, "n": 0, "far": 0,
        })
    return pd.to_numeric(out, errors="coerce").fillna(0).astype(int)


def fetch_url_bytes(url: str, max_mb: int, timeout: int, warnings: List[str], label: str) -> Optional[bytes]:
    max_bytes = int(max_mb * 1024 * 1024)
    try:
        head_req = Request(url, method="HEAD", headers={"User-Agent": "nyc-congestion-project/1.0"})
        with urlopen(head_req, timeout=timeout) as resp:
            size = resp.headers.get("Content-Length")
            if size and int(size) > max_bytes:
                transit_warn(f"Skipping {label}: Content-Length is {int(size) / 1024 / 1024:.1f} MB > {max_mb} MB.", warnings)
                return None
    except Exception as exc:
        print(f"[INFO] Could not verify size for {label} with HEAD ({exc}); continuing with streaming limit.")

    try:
        req = Request(url, headers={"User-Agent": "nyc-congestion-project/1.0"})
        chunks: List[bytes] = []
        total = 0
        with urlopen(req, timeout=timeout) as resp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    transit_warn(f"Skipping {label}: streamed download exceeded {max_mb} MB.", warnings)
                    return None
                chunks.append(chunk)
        return b"".join(chunks)
    except Exception as exc:
        transit_warn(f"Could not download {label}: {exc}", warnings)
        return None


def safe_download_file(url: str, dest: Path, max_mb: int, timeout: int, warnings: List[str], label: str) -> bool:
    ensure_dir(dest.parent)
    payload = fetch_url_bytes(url, max_mb, timeout, warnings, label)
    if payload is None:
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    print(f"[INFO] Downloaded {label} -> {dest}")
    return True


def download_gtfs_stops_if_needed(stops_path: Path, warnings: List[str]) -> bool:
    if stops_path.exists():
        return True
    ensure_dir(stops_path.parent)
    payload = fetch_url_bytes(
        str(CONFIG["mta_subway_gtfs_url"]),
        int(CONFIG["max_download_mb"]),
        int(CONFIG["request_timeout"]),
        warnings,
        "MTA NYCT subway GTFS zip",
    )
    if payload is None:
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            member = next((name for name in zf.namelist() if name.lower().endswith("stops.txt")), None)
            if member is None:
                transit_warn("MTA GTFS zip did not contain stops.txt; using fallback coarse hub proxy.", warnings)
                return False
            stops_path.write_bytes(zf.read(member))
        print(f"[INFO] Extracted only stops.txt -> {stops_path}")
        return True
    except Exception as exc:
        transit_warn(f"Could not extract stops.txt from MTA GTFS zip: {exc}", warnings)
        return False


def load_gtfs_stops(stops_path: Path, warnings: List[str]) -> Optional[pd.DataFrame]:
    if not download_gtfs_stops_if_needed(stops_path, warnings):
        return None
    try:
        stops = pd.read_csv(stops_path)
    except Exception as exc:
        transit_warn(f"Could not read GTFS stops.txt: {exc}", warnings)
        return None

    stop_id_col = pick_column(stops.columns, ["stop_id"])
    name_col = pick_column(stops.columns, ["stop_name", "station_name"])
    lat_col = pick_column(stops.columns, ["stop_lat", "latitude", "lat"])
    lon_col = pick_column(stops.columns, ["stop_lon", "longitude", "lon", "lng"])
    location_type_col = pick_column(stops.columns, ["location_type"])
    parent_col = pick_column(stops.columns, ["parent_station"])
    if not name_col or not lat_col or not lon_col:
        transit_warn("GTFS stops.txt is missing stop_name/stop_lat/stop_lon fields; using fallback coarse hub proxy.", warnings)
        return None

    out = stops.copy()
    out["stop_lat_clean"] = pd.to_numeric(out[lat_col], errors="coerce")
    out["stop_lon_clean"] = pd.to_numeric(out[lon_col], errors="coerce")
    out = out.dropna(subset=["stop_lat_clean", "stop_lon_clean"])
    if location_type_col:
        loc_type = pd.to_numeric(out[location_type_col], errors="coerce")
        station_rows = out[loc_type == 1].copy()
        if len(station_rows) >= 50:
            out = station_rows
        elif parent_col:
            out = out[out[parent_col].isna() | (out[parent_col].astype(str).str.len() == 0)].copy()
    out = out.rename(columns={name_col: "stop_name"})
    if stop_id_col:
        out = out.rename(columns={stop_id_col: "stop_id"})
    else:
        out["stop_id"] = np.arange(len(out)).astype(str)
    return out[["stop_id", "stop_name", "stop_lat_clean", "stop_lon_clean"]].drop_duplicates()


def download_taxi_zone_geojson_if_needed(geojson_path: Path, warnings: List[str]) -> bool:
    if geojson_path.exists():
        return True
    return safe_download_file(
        str(CONFIG["nyc_taxi_zones_geojson_url"]),
        geojson_path,
        int(CONFIG["max_download_mb"]),
        int(CONFIG["request_timeout"]),
        warnings,
        "NYC Taxi Zones GeoJSON",
    )


def read_taxi_zone_geometry(input_dir: Path, warnings: List[str]):
    try:
        import geopandas as gpd
    except Exception as exc:
        transit_warn(f"geopandas is unavailable ({exc}). Using fallback coarse hub proxy, not exact subway proximity.", warnings)
        return None

    candidates = [
        input_dir / "taxi_zones.geojson",
        input_dir / "taxi_zones.parquet",
        input_dir / "taxi_zones_4326.parquet",
    ]
    local = next((p for p in candidates if p.exists()), None)
    if local is None:
        geojson_path = input_dir / "taxi_zones.geojson"
        if not download_taxi_zone_geojson_if_needed(geojson_path, warnings):
            transit_warn("Using fallback coarse hub proxy, not exact subway proximity.", warnings)
            return None
        local = geojson_path

    try:
        if local.suffix.lower() == ".parquet":
            gdf = gpd.read_parquet(local)
        else:
            gdf = gpd.read_file(local)
    except Exception as exc:
        transit_warn(f"Could not read taxi zone geometry from {local}: {exc}. Using fallback coarse hub proxy.", warnings)
        return None

    loc_col = pick_column(gdf.columns, ["LocationID", "location_id", "locationid", "objectid", "shape_leng"])
    if loc_col is None:
        transit_warn("Taxi zone geometry is missing a LocationID-like column; using fallback coarse hub proxy.", warnings)
        return None
    gdf = gdf.rename(columns={loc_col: "LocationID"}).copy()
    gdf["LocationID"] = pd.to_numeric(gdf["LocationID"], errors="coerce")
    gdf = gdf.dropna(subset=["LocationID", "geometry"]).copy()
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    return gdf[["LocationID", "geometry"]].drop_duplicates("LocationID")


def hub_flag_for_station_name(name: str, distance_mi: float) -> int:
    if not np.isfinite(distance_mi) or distance_mi > 0.5:
        return 0
    lowered = str(name).lower()
    return int(any(pattern in lowered for pattern in MAJOR_TRANSIT_HUB_NAME_PATTERNS))


def compute_exact_zone_transit_proximity(input_dir: Path, proximity_path: Path, warnings: List[str]) -> Optional[pd.DataFrame]:
    stops_path = config_path("nyct_subway_gtfs_stops_path")
    stops = load_gtfs_stops(stops_path, warnings)
    zones = read_taxi_zone_geometry(input_dir, warnings)
    if stops is None or zones is None:
        return None

    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except Exception as exc:
        transit_warn(f"geopandas/shapely unavailable while computing proximity ({exc}). Using fallback coarse hub proxy.", warnings)
        return None

    try:
        zones_2263 = zones.to_crs(epsg=2263)
        stops_gdf = gpd.GeoDataFrame(
            stops.copy(),
            geometry=[Point(xy) for xy in zip(stops["stop_lon_clean"], stops["stop_lat_clean"])],
            crs="EPSG:4326",
        ).to_crs(epsg=2263)
        stop_points = list(stops_gdf.geometry)
        stop_names = stops_gdf["stop_name"].astype(str).tolist()
        rows = []
        for _, zone in zones_2263.iterrows():
            centroid = zone.geometry.centroid
            distances_ft = np.array([centroid.distance(pt) for pt in stop_points], dtype=float)
            if len(distances_ft) == 0:
                continue
            idx = int(np.nanargmin(distances_ft))
            distance_mi = float(distances_ft[idx] / 5280.0)
            nearest_name = stop_names[idx]
            rows.append({
                "LocationID": int(zone["LocationID"]),
                "near_subway_025mi": int(distance_mi <= 0.25),
                "near_subway_050mi": int(distance_mi <= 0.50),
                "near_major_transit_hub": hub_flag_for_station_name(nearest_name, distance_mi),
                "transit_hub_name": nearest_name,
                "nearest_subway_distance_mi": distance_mi,
                "proximity_source": "auto_generated_exact_subway_centroid_distance",
            })
        out = pd.DataFrame(rows).sort_values("LocationID")
        if out.empty:
            transit_warn("Exact subway proximity computation returned no rows; using fallback coarse hub proxy.", warnings)
            return None
        ensure_dir(proximity_path.parent)
        out.to_csv(proximity_path, index=False)
        print(f"[INFO] Auto-generated taxi-zone subway proximity -> {proximity_path}")
        return out
    except Exception as exc:
        transit_warn(f"Could not compute exact taxi-zone to subway proximity: {exc}. Using fallback coarse hub proxy.", warnings)
        return None


def load_user_proximity_crosswalk(proximity_path: Path, location_ids: List[int], warnings: List[str]) -> Optional[pd.DataFrame]:
    if not proximity_path.exists():
        return None

    print_banner(f"Loading transit proximity crosswalk: {proximity_path}")
    try:
        raw = pd.read_csv(proximity_path)
    except Exception as exc:
        transit_warn(f"Could not read {proximity_path}: {exc}. Using fallback coarse hub proxy.", warnings)
        return None
    loc_col = pick_column(raw.columns, ["LocationID", "location_id", "locationid", "zone_id", "taxi_zone_id"])
    if loc_col is None:
        transit_warn("taxi_zone_transit_proximity.csv lacks LocationID; using fallback coarse hub proxy.", warnings)
        return None

    near_025_col = pick_column(raw.columns, ["near_subway_025mi", "near_subway", "near_subway_0_25mi", "subway_025mi", "near_transit_025mi"])
    near_050_col = pick_column(raw.columns, ["near_subway_050mi", "near_subway_0_50mi", "subway_050mi", "near_transit_050mi"])
    hub_col = pick_column(raw.columns, ["near_major_transit_hub", "major_transit_hub", "near_hub"])
    hub_name_col = pick_column(raw.columns, ["transit_hub_name", "hub_name", "nearest_station", "station_name", "stop_name"])
    distance_col = pick_column(raw.columns, ["nearest_subway_distance_mi", "distance_mi", "nearest_station_distance_mi"])
    source_col = pick_column(raw.columns, ["proximity_source", "source"])

    out = pd.DataFrame({"LocationID": pd.to_numeric(raw[loc_col], errors="coerce")})
    out = out.dropna(subset=["LocationID"]).copy()
    raw = raw.loc[out.index].copy()
    out["LocationID"] = out["LocationID"].astype(int)
    out["near_subway_025mi"] = normalize_binary_col(raw[near_025_col]) if near_025_col else 0
    out["near_subway_050mi"] = normalize_binary_col(raw[near_050_col]) if near_050_col else out["near_subway_025mi"]
    out["near_major_transit_hub"] = normalize_binary_col(raw[hub_col]) if hub_col else out["near_subway_025mi"]
    out["transit_hub_name"] = raw[hub_name_col].fillna("").astype(str) if hub_name_col else ""
    out["nearest_subway_distance_mi"] = pd.to_numeric(raw[distance_col], errors="coerce") if distance_col else np.nan
    out["proximity_source"] = raw[source_col].fillna("user_supplied_taxi_zone_transit_proximity").astype(str) if source_col else "user_supplied_taxi_zone_transit_proximity"

    full = pd.DataFrame({"LocationID": sorted(set(location_ids))})
    out = full.merge(out.drop_duplicates("LocationID"), on="LocationID", how="left")
    for col in ["near_subway_025mi", "near_subway_050mi", "near_major_transit_hub"]:
        out[col] = out[col].fillna(0).astype(int)
    out["transit_hub_name"] = out["transit_hub_name"].fillna("")
    out["nearest_subway_distance_mi"] = pd.to_numeric(out["nearest_subway_distance_mi"], errors="coerce")
    out["proximity_source"] = out["proximity_source"].fillna("user_supplied_taxi_zone_transit_proximity")
    return out


def build_fallback_hub_crosswalk(location_ids: List[int]) -> pd.DataFrame:
    print("[INFO] Using fallback coarse hub proxy, not exact subway proximity.")
    out = pd.DataFrame({"LocationID": sorted(set(int(x) for x in location_ids if pd.notna(x)))})
    out["near_major_transit_hub"] = out["LocationID"].isin(DEFAULT_MAJOR_HUB_ZONE_NAMES).astype(int)
    out["near_subway_025mi"] = out["near_major_transit_hub"]
    out["near_subway_050mi"] = out["near_major_transit_hub"]
    out["transit_hub_name"] = out["LocationID"].map(DEFAULT_MAJOR_HUB_ZONE_NAMES).fillna("")
    out["nearest_subway_distance_mi"] = np.nan
    out["proximity_source"] = "fallback_coarse_hub_proxy"
    return out


def build_or_load_proximity_crosswalk(clean_df: pd.DataFrame, warnings: List[str]) -> Tuple[pd.DataFrame, str]:
    input_dir = transit_input_dir()
    ensure_dir(input_dir)
    location_ids = (
        pd.concat([clean_df["PULocationID"], clean_df["DOLocationID"]], ignore_index=True)
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    proximity_path = config_path("taxi_zone_transit_proximity_path")
    crosswalk = load_user_proximity_crosswalk(proximity_path, location_ids, warnings)
    if crosswalk is None:
        crosswalk = compute_exact_zone_transit_proximity(input_dir, proximity_path, warnings)
        if crosswalk is not None:
            crosswalk = load_user_proximity_crosswalk(proximity_path, location_ids, warnings)
    if crosswalk is None:
        crosswalk = build_fallback_hub_crosswalk(location_ids)
    source = str(crosswalk["proximity_source"].dropna().iloc[0])
    crosswalk.to_csv(transit_table_dir() / "transit_zone_proximity_crosswalk_used.csv", index=False)
    return crosswalk, source


def add_transit_proxy_variables(df: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    pu = crosswalk.add_prefix("pu_").rename(columns={"pu_LocationID": "PULocationID"})
    do = crosswalk.add_prefix("do_").rename(columns={"do_LocationID": "DOLocationID"})
    out = df.merge(pu, on="PULocationID", how="left").merge(do, on="DOLocationID", how="left")

    for prefix in ["pu", "do"]:
        for col in ["near_subway_025mi", "near_subway_050mi", "near_major_transit_hub"]:
            full_col = f"{prefix}_{col}"
            out[full_col] = out[full_col].fillna(0).astype(int)
        out[f"{prefix}_transit_hub_name"] = out[f"{prefix}_transit_hub_name"].fillna("")

    out["pu_near_subway"] = out["pu_near_subway_025mi"]
    out["do_near_subway"] = out["do_near_subway_025mi"]
    out["first_mile_proxy"] = out["do_near_subway"].astype(int)
    out["last_mile_proxy"] = out["pu_near_subway"].astype(int)
    out["near_transit"] = (
        (out["pu_near_subway"] == 1)
        | (out["do_near_subway"] == 1)
        | (out["pu_near_major_transit_hub"] == 1)
        | (out["do_near_major_transit_hub"] == 1)
    ).astype(int)
    out["any_near_transit_proxy"] = out["near_transit"]

    out["cbd_inbound"] = ((out["pu_in_cbd"] == 0) & (out["do_in_cbd"] == 1)).astype(int)
    out["cbd_outbound"] = ((out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 0)).astype(int)
    out["within_cbd"] = ((out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 1)).astype(int)
    out["non_cbd"] = ((out["pu_in_cbd"] == 0) & (out["do_in_cbd"] == 0)).astype(int)
    out["cbd_relation"] = np.select(
        [out["within_cbd"] == 1, out["cbd_outbound"] == 1, out["cbd_inbound"] == 1],
        ["within_cbd", "cbd_outbound", "cbd_inbound"],
        default="non_cbd",
    )
    out["day_type"] = np.where(out["is_weekend"] == 1, "weekend", "weekday")
    out["time_period"] = np.where(out["peak_flag"] == 1, "peak", "off_peak")
    return out


def aggregate_proxy_counts(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    out = (
        df.groupby(group_cols, as_index=False)
        .agg(
            total_trips=("pickup_datetime", "size"),
            first_mile_count=("first_mile_proxy", "sum"),
            last_mile_count=("last_mile_proxy", "sum"),
            any_near_transit_count=("any_near_transit_proxy", "sum"),
        )
    )
    out["first_mile_share"] = out["first_mile_count"] / out["total_trips"]
    out["last_mile_share"] = out["last_mile_count"] / out["total_trips"]
    out["any_near_transit_share"] = out["any_near_transit_count"] / out["total_trips"]
    return out


def build_transit_daily_outputs(df: pd.DataFrame) -> pd.DataFrame:
    daily = aggregate_proxy_counts(df, ["trip_date", "post_policy", "event_day"]).sort_values("trip_date")
    daily.to_csv(transit_table_dir() / "transit_ridehail_daily_proxy_counts.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily["trip_date"], daily["first_mile_count"], label="First-mile proxy: dropoff near transit")
    ax.plot(daily["trip_date"], daily["last_mile_count"], label="Last-mile proxy: pickup near transit")
    ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
    ax.set_title("Daily first-mile and last-mile proxy counts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sample trip count")
    ax.legend()
    save_plot(fig, transit_fig_dir() / "fig_daily_first_last_proxy_counts.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily["trip_date"], daily["first_mile_share"], label="First-mile share")
    ax.plot(daily["trip_date"], daily["last_mile_share"], label="Last-mile share")
    ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
    ax.set_title("First-mile vs last-mile proxy share over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Share of sampled trips")
    ax.legend()
    save_plot(fig, transit_fig_dir() / "fig_first_last_proxy_share_over_time.png")
    return daily


def transit_prepost_summary(df: pd.DataFrame, group_cols: List[str], table_name: str) -> pd.DataFrame:
    out = aggregate_proxy_counts(df, group_cols + ["post_policy"])
    out["period"] = np.where(out["post_policy"] == 1, "post_policy", "pre_policy")
    out.to_csv(transit_table_dir() / table_name, index=False)
    return out


def plot_transit_prepost_bars(summary: pd.DataFrame, group_col: str, title: str, path: Path) -> None:
    if summary.empty:
        return
    plot_df = summary.copy()
    plot_df[group_col] = plot_df[group_col].astype(str)
    groups = sorted(plot_df[group_col].unique())
    x = np.arange(len(groups))
    width = 0.18
    metrics = [("first_mile_share", "First-mile"), ("last_mile_share", "Last-mile")]
    fig, ax = plt.subplots(figsize=(max(9, len(groups) * 1.3), 5))
    offsets = [-1.5, -0.5, 0.5, 1.5]
    idx = 0
    for metric, metric_label in metrics:
        for period in ["pre_policy", "post_policy"]:
            vals = []
            for group in groups:
                row = plot_df[(plot_df[group_col] == group) & (plot_df["period"] == period)]
                vals.append(float(row[metric].iloc[0]) if len(row) else 0.0)
            ax.bar(x + offsets[idx] * width, vals, width=width, label=f"{metric_label} | {period.replace('_', ' ')}")
            idx += 1
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Share of sampled trips")
    ax.legend(fontsize=8, ncol=2)
    save_plot(fig, path)


def build_transit_segment_outputs(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    provider = transit_prepost_summary(df, ["provider"], "transit_ridehail_by_provider.csv")
    peak = transit_prepost_summary(df, ["time_period"], "transit_ridehail_by_peak_offpeak.csv")
    cbd = transit_prepost_summary(df, ["cbd_relation"], "transit_ridehail_by_cbd_relation.csv")
    day_type = transit_prepost_summary(df, ["day_type"], "transit_ridehail_by_weekday_weekend.csv")
    plot_transit_prepost_bars(provider, "provider", "First/last-mile proxy shares by provider", transit_fig_dir() / "fig_proxy_shares_by_provider.png")
    plot_transit_prepost_bars(peak, "time_period", "First/last-mile proxy shares by peak/off-peak", transit_fig_dir() / "fig_proxy_shares_by_peak_offpeak.png")
    plot_transit_prepost_bars(cbd, "cbd_relation", "First/last-mile proxy shares by CBD relation", transit_fig_dir() / "fig_proxy_shares_by_cbd_relation.png")
    return {"provider": provider, "peak": peak, "cbd_relation": cbd, "day_type": day_type}


def export_model(model, txt_path: Path, csv_path: Path, model_name: str) -> pd.DataFrame:
    txt_path.write_text(model.summary().as_text(), encoding="utf-8")
    out = pd.DataFrame({
        "model": model_name,
        "term": model.params.index,
        "coef": model.params.values,
        "se": model.bse.values,
        "pvalue": model.pvalues.values,
    })
    out.to_csv(csv_path, index=False)
    return out


def build_transit_hourly_proxy_panel(df: pd.DataFrame) -> pd.DataFrame:
    panel = aggregate_proxy_counts(
        df,
        ["trip_date", "hour", "dow", "is_weekend", "peak_flag", "provider", "post_policy", "event_day", "cbd_related", "cbd_relation"],
    )
    panel["log_total_trips"] = np.log1p(panel["total_trips"])
    panel["log_first_mile_count"] = np.log1p(panel["first_mile_count"])
    panel["log_last_mile_count"] = np.log1p(panel["last_mile_count"])
    for col in ["hour", "dow", "is_weekend", "peak_flag", "post_policy", "event_day", "cbd_related"]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce").astype(int)
    panel.to_csv(transit_table_dir() / "transit_ridehail_hourly_proxy_panel.csv", index=False)
    return panel


def run_transit_proxy_regressions(panel: pd.DataFrame) -> pd.DataFrame:
    print_banner("Running transit first/last-mile proxy regressions")
    outputs = []
    specs = [
        ("reg_first_mile_share", "first_mile_share ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
        ("reg_last_mile_share", "last_mile_share ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
        ("reg_first_mile_log_count", "log_first_mile_count ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
        ("reg_last_mile_log_count", "log_last_mile_count ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
    ]
    for name, formula in specs:
        model = smf.ols(formula, data=panel).fit(cov_type="HC1")
        outputs.append(export_model(model, transit_table_dir() / f"{name}.txt", transit_table_dir() / f"{name}_coefficients.csv", name))

    long = panel[["trip_date", "hour", "dow", "provider", "post_policy", "cbd_related", "first_mile_count", "last_mile_count"]].melt(
        id_vars=["trip_date", "hour", "dow", "provider", "post_policy", "cbd_related"],
        value_vars=["first_mile_count", "last_mile_count"],
        var_name="proxy_type",
        value_name="proxy_count",
    )
    long["proxy_type"] = long["proxy_type"].map({"first_mile_count": "first_mile", "last_mile_count": "last_mile"})
    long["log_proxy_count"] = np.log1p(long["proxy_count"])
    model = smf.ols(
        "log_proxy_count ~ post_policy * C(proxy_type) * cbd_related + C(hour) + C(dow) + C(provider)",
        data=long,
    ).fit(cov_type="HC1")
    outputs.append(export_model(model, transit_table_dir() / "reg_first_vs_last_log_count.txt", transit_table_dir() / "reg_first_vs_last_log_count_coefficients.csv", "reg_first_vs_last_log_count"))

    coefs = pd.concat(outputs, ignore_index=True)
    key = coefs[coefs["term"].str.contains("post_policy", regex=False) | coefs["term"].str.contains("proxy_type", regex=False)].copy()
    key.to_csv(transit_table_dir() / "transit_ridehail_regression_key_coefficients.csv", index=False)
    return key


def build_transit_event_study_outputs(df: pd.DataFrame) -> pd.DataFrame:
    window_days = int(CONFIG["event_window_days"])
    event = df[(df["event_day"] >= -window_days) & (df["event_day"] <= window_days)].copy()
    daily = aggregate_proxy_counts(event, ["event_day", "trip_date"]).sort_values("event_day")
    daily.to_csv(transit_table_dir() / "transit_ridehail_event_study_daily.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["event_day"], daily["first_mile_count"], marker="o", label="First-mile proxy")
    ax.plot(daily["event_day"], daily["last_mile_count"], marker="o", label="Last-mile proxy")
    ax.axvline(0, linestyle="--", color="black", linewidth=1)
    ax.set_title("Event-study proxy counts around congestion pricing launch")
    ax.set_xlabel("Days relative to Jan 5, 2025")
    ax.set_ylabel("Sample trip count")
    ax.legend()
    save_plot(fig, transit_fig_dir() / "fig_event_study_first_last_proxy_counts.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["event_day"], daily["first_mile_share"], marker="o", label="First-mile share")
    ax.plot(daily["event_day"], daily["last_mile_share"], marker="o", label="Last-mile share")
    ax.axvline(0, linestyle="--", color="black", linewidth=1)
    ax.set_title("Event-study proxy shares around congestion pricing launch")
    ax.set_xlabel("Days relative to Jan 5, 2025")
    ax.set_ylabel("Share of sampled trips")
    ax.legend()
    save_plot(fig, transit_fig_dir() / "fig_event_study_first_last_proxy_shares.png")
    return daily


def construct_transit_fare_variables(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    fare_cols = ["base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "tips", "driver_pay", "cbd_congestion_fee"]
    for col in fare_cols:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["cbd_congestion_fee_incremental"] = np.where(out["source_month_tag"].isin(["2025-01", "2026-01"]), out["cbd_congestion_fee"].fillna(0), 0.0)
    components = ["base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "tips", "cbd_congestion_fee_incremental"]
    out["reconstructed_total_passenger_cost"] = out[components].fillna(0).sum(axis=1)
    out.loc[out["base_passenger_fare"].isna(), "reconstructed_total_passenger_cost"] = np.nan
    out["fare_per_mile"] = out["reconstructed_total_passenger_cost"] / pd.to_numeric(out["trip_miles"], errors="coerce")
    out["fare_per_minute"] = out["reconstructed_total_passenger_cost"] / pd.to_numeric(out["trip_time_min"], errors="coerce")
    keep = (
        out["reconstructed_total_passenger_cost"].notna()
        & (out["reconstructed_total_passenger_cost"] > 0)
        & np.isfinite(out["fare_per_mile"])
        & np.isfinite(out["fare_per_minute"])
        & (out["fare_per_mile"] > 0)
        & (out["fare_per_minute"] > 0)
    )
    out = out[keep].copy()
    for col in ["reconstructed_total_passenger_cost", "fare_per_mile", "fare_per_minute", "driver_pay"]:
        out[f"{col}_w"] = winsorize_series(out[col])
    out["log_reconstructed_total_passenger_cost"] = np.log(out["reconstructed_total_passenger_cost_w"])
    out["log_fare_per_mile"] = np.log(out["fare_per_mile_w"])
    out["log_fare_per_minute"] = np.log(out["fare_per_minute_w"])
    return out


def build_transit_fare_outputs(fare_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["post_policy", "provider", "cbd_relation", "any_near_transit_proxy", "first_mile_proxy", "last_mile_proxy"]
    fare_summary = (
        fare_df.groupby(group_cols, as_index=False)
        .agg(
            trips=("pickup_datetime", "size"),
            mean_reconstructed_total_passenger_cost=("reconstructed_total_passenger_cost", "mean"),
            median_reconstructed_total_passenger_cost=("reconstructed_total_passenger_cost", "median"),
            mean_fare_per_mile=("fare_per_mile", "mean"),
            median_fare_per_mile=("fare_per_mile", "median"),
            mean_fare_per_minute=("fare_per_minute", "mean"),
            median_fare_per_minute=("fare_per_minute", "median"),
            mean_cbd_congestion_fee=("cbd_congestion_fee_incremental", "mean"),
            mean_driver_pay=("driver_pay", "mean"),
        )
    )
    fare_summary["period"] = np.where(fare_summary["post_policy"] == 1, "post_policy", "pre_policy")
    fare_summary.to_csv(transit_table_dir() / "fare_summary_by_provider_cbd_near_transit.csv", index=False)

    cbd = fare_df.groupby(["post_policy", "cbd_relation"], as_index=False).agg(
        median_reconstructed_total_passenger_cost=("reconstructed_total_passenger_cost", "median")
    )
    cbd["period"] = np.where(cbd["post_policy"] == 1, "post_policy", "pre_policy")
    relations = ["non_cbd", "cbd_inbound", "cbd_outbound", "within_cbd"]
    x = np.arange(len(relations))
    width = 0.32
    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, period in enumerate(["pre_policy", "post_policy"]):
        vals = []
        for rel in relations:
            row = cbd[(cbd["period"] == period) & (cbd["cbd_relation"] == rel)]
            vals.append(float(row["median_reconstructed_total_passenger_cost"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + (idx - 0.5) * width, vals, width=width, label=period.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(relations, rotation=25, ha="right")
    ax.set_title("Median reconstructed passenger cost by CBD relation")
    ax.set_ylabel("Dollars")
    ax.legend()
    save_plot(fig, transit_fig_dir() / "fig_fare_total_cost_by_cbd_relation.png")
    return fare_summary


def run_transit_fare_regressions(fare_df: pd.DataFrame) -> pd.DataFrame:
    print_banner("Running transit fare / price regressions")
    outputs = []
    specs = [
        ("fare_log_total_cbd", "log_reconstructed_total_passenger_cost ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
        ("fare_log_per_mile_cbd", "log_fare_per_mile ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
        ("fare_log_per_minute_cbd", "log_fare_per_minute ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)"),
        ("fare_log_total_provider", "log_reconstructed_total_passenger_cost ~ post_policy * cbd_related * C(provider) + C(hour) + C(dow)"),
        ("fare_log_total_cbd_relation", "log_reconstructed_total_passenger_cost ~ post_policy * C(cbd_relation, Treatment(reference='non_cbd')) + C(hour) + C(dow) + C(provider)"),
        ("fare_log_total_near_transit", "log_reconstructed_total_passenger_cost ~ post_policy * cbd_related * any_near_transit_proxy + C(hour) + C(dow) + C(provider)"),
        ("fare_log_total_first_last", "log_reconstructed_total_passenger_cost ~ post_policy * first_mile_proxy + post_policy * last_mile_proxy + C(hour) + C(dow) + C(provider)"),
    ]
    for name, formula in specs:
        model = smf.ols(formula, data=fare_df).fit(cov_type="HC1")
        outputs.append(export_model(model, transit_table_dir() / f"{name}.txt", transit_table_dir() / f"{name}_coefficients.csv", name))
    coefs = pd.concat(outputs, ignore_index=True)
    key = coefs[coefs["term"].str.contains("post_policy", regex=False)].copy()
    key.to_csv(transit_table_dir() / "fare_regression_key_coefficients.csv", index=False)
    return key


# ---------------------------------------------------------------------------
# Composition / reliability / speed-benefit deep dive
# ---------------------------------------------------------------------------

def build_deep_dive_dataset(clean_df: pd.DataFrame) -> pd.DataFrame:
    out = clean_df[clean_df["source_month_tag"].isin(["2024-12", "2025-01"])].copy()
    out["pickup_datetime"] = pd.to_datetime(out["pickup_datetime"], errors="coerce")
    out["trip_date"] = pd.to_datetime(out["trip_date"], errors="coerce").dt.floor("D")
    out = out.dropna(subset=["pickup_datetime", "trip_date", "trip_miles", "trip_time_min", "speed_mph", "time_per_mile_min"]).copy()

    for col in ["PULocationID", "DOLocationID", "hour", "dow", "is_weekend", "peak_flag", "post_policy", "pu_in_cbd", "do_in_cbd", "cbd_related"]:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)

    out["post_policy"] = (out["pickup_datetime"] >= pd.Timestamp(CONFIG["policy_start"])).astype(int)
    out["weekday_flag"] = (out["dow"] < 5).astype(int)
    out["period"] = np.where(out["post_policy"] == 1, "post_policy", "pre_policy")
    out["cbd_relation"] = np.select(
        [
            (out["pu_in_cbd"] == 0) & (out["do_in_cbd"] == 1),
            (out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 0),
            (out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 1),
        ],
        ["cbd_inbound", "cbd_outbound", "within_cbd"],
        default="non_cbd",
    )

    out["trip_distance_bin"] = pd.cut(
        out["trip_miles"],
        bins=[-np.inf, 2.0, 6.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype(str)
    out["trip_duration_bin"] = pd.cut(
        out["trip_time_min"],
        bins=[-np.inf, 10.0, 25.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype(str)

    out["slow_trip"] = (out["speed_mph"] < 5).astype(int)
    out["very_slow_trip"] = (out["speed_mph"] < 3).astype(int)
    tpm75 = out["time_per_mile_min"].quantile(0.75)
    tpm90 = out["time_per_mile_min"].quantile(0.90)
    out["high_time_per_mile"] = (out["time_per_mile_min"] > tpm75).astype(int)
    out["high_time_per_mile_p90"] = (out["time_per_mile_min"] > tpm90).astype(int)

    fare_cols = ["base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "tips", "cbd_congestion_fee"]
    has_fare = any(col in out.columns for col in fare_cols)
    if has_fare:
        for col in fare_cols:
            if col not in out.columns:
                out[col] = np.nan
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out["cbd_congestion_fee_incremental"] = np.where(out["source_month_tag"].isin(["2025-01", "2026-01"]), out["cbd_congestion_fee"].fillna(0), 0.0)
        components = ["base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "tips", "cbd_congestion_fee_incremental"]
        out["reconstructed_total_passenger_cost"] = out[components].fillna(0).sum(axis=1)
        out.loc[out["base_passenger_fare"].isna(), "reconstructed_total_passenger_cost"] = np.nan
        cost75 = out["reconstructed_total_passenger_cost"].quantile(0.75)
        out["expensive_trip"] = np.where(out["reconstructed_total_passenger_cost"].notna(), (out["reconstructed_total_passenger_cost"] > cost75).astype(int), np.nan)
    else:
        out["reconstructed_total_passenger_cost"] = np.nan
        out["expensive_trip"] = np.nan

    out["speed_mph_w"] = out["speed_mph_w"] if "speed_mph_w" in out.columns else winsorize_series(out["speed_mph"])
    out["trip_time_min_w"] = out["trip_time_min_w"] if "trip_time_min_w" in out.columns else winsorize_series(out["trip_time_min"])
    out["time_per_mile_min_w"] = out["time_per_mile_min_w"] if "time_per_mile_min_w" in out.columns else winsorize_series(out["time_per_mile_min"])
    out["log_speed"] = np.log(out["speed_mph_w"])
    out["log_trip_miles"] = np.log(out["trip_miles"])
    out["log_trip_time_min"] = np.log(out["trip_time_min_w"])
    return out.reset_index(drop=True)


def _period_label(post_policy: int) -> str:
    return "post_policy" if int(post_policy) == 1 else "pre_policy"


def build_composition_deep_dive_outputs(df: pd.DataFrame) -> pd.DataFrame:
    relation_order = ["non_cbd", "cbd_inbound", "cbd_outbound", "within_cbd"]
    period_totals = df.groupby("post_policy").size().rename("period_total_trips")
    relation = (
        df.groupby(["post_policy", "cbd_relation"], as_index=False)
        .agg(
            trips=("speed_mph", "size"),
            median_trip_miles=("trip_miles", "median"),
            median_trip_time_min=("trip_time_min", "median"),
            peak_trip_share=("peak_flag", "mean"),
            long_trip_share=("trip_distance_bin", lambda s: (s == "long").mean()),
            expensive_trip_share=("expensive_trip", "mean"),
        )
    )
    relation["period_total_trips"] = relation["post_policy"].map(period_totals)
    relation["trip_share"] = relation["trips"] / relation["period_total_trips"]
    relation["period"] = relation["post_policy"].map(_period_label)
    relation["summary_level"] = "cbd_relation"

    overall = (
        df.groupby("post_policy", as_index=False)
        .agg(
            trips=("speed_mph", "size"),
            median_trip_miles=("trip_miles", "median"),
            median_trip_time_min=("trip_time_min", "median"),
            peak_trip_share=("peak_flag", "mean"),
            long_trip_share=("trip_distance_bin", lambda s: (s == "long").mean()),
            expensive_trip_share=("expensive_trip", "mean"),
        )
    )
    overall["period_total_trips"] = overall["trips"]
    overall["trip_share"] = 1.0
    overall["period"] = overall["post_policy"].map(_period_label)
    overall["summary_level"] = "overall"
    overall["cbd_relation"] = "all"

    out = pd.concat([relation, overall], ignore_index=True)
    out = out[
        [
            "summary_level", "period", "post_policy", "cbd_relation", "trips",
            "period_total_trips", "trip_share", "median_trip_miles",
            "median_trip_time_min", "peak_trip_share", "long_trip_share",
            "expensive_trip_share",
        ]
    ]
    out.to_csv(transit_table_dir() / "composition_deep_dive_summary.csv", index=False)

    plot_df = relation.copy()
    plot_df["cbd_relation"] = pd.Categorical(plot_df["cbd_relation"], relation_order, ordered=True)
    plot_df = plot_df.sort_values(["cbd_relation", "post_policy"])
    x = np.arange(len(relation_order))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, post in enumerate([0, 1]):
        vals = []
        for rel in relation_order:
            row = plot_df[(plot_df["post_policy"] == post) & (plot_df["cbd_relation"] == rel)]
            vals.append(float(row["trip_share"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + (idx - 0.5) * width, vals, width=width, label=_period_label(post).replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(relation_order, rotation=25, ha="right")
    ax.set_ylabel("Share of sampled trips")
    ax.set_title("Trip composition by CBD relation")
    ax.legend()
    save_plot(fig, transit_fig_dir() / "fig_composition_by_cbd_relation.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, metric, ylabel, title in [
        (axes[0], "median_trip_miles", "Median trip miles", "Distance"),
        (axes[1], "median_trip_time_min", "Median trip time (min)", "Duration"),
    ]:
        for idx, post in enumerate([0, 1]):
            vals = []
            for rel in relation_order:
                row = plot_df[(plot_df["post_policy"] == post) & (plot_df["cbd_relation"] == rel)]
                vals.append(float(row[metric].iloc[0]) if len(row) else 0.0)
            ax.bar(x + (idx - 0.5) * width, vals, width=width, label=_period_label(post).replace("_", " "))
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(relation_order, rotation=25, ha="right")
    axes[1].legend()
    save_plot(fig, transit_fig_dir() / "fig_trip_distance_duration_prepost.png")
    return out


def build_reliability_deep_dive_outputs(df: pd.DataFrame) -> pd.DataFrame:
    relation_order = ["non_cbd", "cbd_inbound", "cbd_outbound", "within_cbd"]

    def summarize(group: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "trips": len(group),
            "trip_time_p50": group["trip_time_min"].quantile(0.50),
            "trip_time_p75": group["trip_time_min"].quantile(0.75),
            "trip_time_p90": group["trip_time_min"].quantile(0.90),
            "speed_p50": group["speed_mph"].quantile(0.50),
            "speed_p75": group["speed_mph"].quantile(0.75),
            "speed_p90": group["speed_mph"].quantile(0.90),
            "time_per_mile_p50": group["time_per_mile_min"].quantile(0.50),
            "time_per_mile_p75": group["time_per_mile_min"].quantile(0.75),
            "time_per_mile_p90": group["time_per_mile_min"].quantile(0.90),
            "slow_trip_share": group["slow_trip"].mean(),
            "very_slow_trip_share": group["very_slow_trip"].mean(),
            "high_time_per_mile_share": group["high_time_per_mile"].mean(),
            "high_time_per_mile_p90_share": group["high_time_per_mile_p90"].mean(),
        })

    relation = df.groupby(["post_policy", "cbd_relation"]).apply(summarize).reset_index()
    relation["period"] = relation["post_policy"].map(_period_label)
    relation["summary_level"] = "cbd_relation"

    overall = df.groupby("post_policy").apply(summarize).reset_index()
    overall["period"] = overall["post_policy"].map(_period_label)
    overall["summary_level"] = "overall"
    overall["cbd_relation"] = "all"

    out = pd.concat([relation, overall], ignore_index=True)
    out = out[
        [
            "summary_level", "period", "post_policy", "cbd_relation", "trips",
            "trip_time_p50", "trip_time_p75", "trip_time_p90",
            "speed_p50", "speed_p75", "speed_p90",
            "time_per_mile_p50", "time_per_mile_p75", "time_per_mile_p90",
            "slow_trip_share", "very_slow_trip_share",
            "high_time_per_mile_share", "high_time_per_mile_p90_share",
        ]
    ]
    out.to_csv(transit_table_dir() / "reliability_deep_dive_summary.csv", index=False)

    plot_df = relation.copy()
    plot_df["cbd_relation"] = pd.Categorical(plot_df["cbd_relation"], relation_order, ordered=True)
    plot_df = plot_df.sort_values(["cbd_relation", "post_policy"])
    x = np.arange(len(relation_order))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for ax, metric, title in [
        (axes[0], "slow_trip_share", "Slow trips: speed < 5 mph"),
        (axes[1], "very_slow_trip_share", "Very slow trips: speed < 3 mph"),
    ]:
        for idx, post in enumerate([0, 1]):
            vals = []
            for rel in relation_order:
                row = plot_df[(plot_df["post_policy"] == post) & (plot_df["cbd_relation"] == rel)]
                vals.append(float(row[metric].iloc[0]) if len(row) else 0.0)
            ax.bar(x + (idx - 0.5) * width, vals, width=width, label=_period_label(post).replace("_", " "))
        ax.set_title(title)
        ax.set_ylabel("Share of trips")
        ax.set_xticks(x)
        ax.set_xticklabels(relation_order, rotation=25, ha="right")
    axes[1].legend()
    save_plot(fig, transit_fig_dir() / "fig_slow_trip_share_prepost.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, post, title in [(axes[0], 0, "Pre policy"), (axes[1], 1, "Post policy")]:
        sub = plot_df[plot_df["post_policy"] == post]
        for metric, label in [("trip_time_p50", "p50"), ("trip_time_p75", "p75"), ("trip_time_p90", "p90")]:
            vals = []
            for rel in relation_order:
                row = sub[sub["cbd_relation"] == rel]
                vals.append(float(row[metric].iloc[0]) if len(row) else np.nan)
            ax.plot(relation_order, vals, marker="o", label=label)
        ax.set_title(title)
        ax.set_xlabel("CBD relation")
        ax.tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("Trip time percentile (minutes)")
    axes[1].legend()
    save_plot(fig, transit_fig_dir() / "fig_reliability_percentiles.png")
    return out


def build_who_benefits_outputs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add_segment(segment_type: str, data: pd.DataFrame, col: str, labels: Optional[Dict[object, str]] = None) -> None:
        if data.empty:
            return
        tmp = (
            data.groupby([col, "post_policy"], as_index=False)
            .agg(
                trips=("speed_mph", "size"),
                median_speed_mph=("speed_mph", "median"),
                p75_speed_mph=("speed_mph", lambda s: s.quantile(0.75)),
                median_trip_time_min=("trip_time_min", "median"),
                slow_trip_share=("slow_trip", "mean"),
            )
        )
        for seg, g in tmp.groupby(col):
            pre = g[g["post_policy"] == 0]
            post = g[g["post_policy"] == 1]
            if pre.empty or post.empty:
                continue
            seg_label = labels.get(seg, str(seg)) if labels else str(seg)
            pre_speed = float(pre["median_speed_mph"].iloc[0])
            post_speed = float(post["median_speed_mph"].iloc[0])
            rows.append({
                "segment_type": segment_type,
                "segment": seg_label,
                "pre_trips": int(pre["trips"].iloc[0]),
                "post_trips": int(post["trips"].iloc[0]),
                "pre_median_speed_mph": pre_speed,
                "post_median_speed_mph": post_speed,
                "speed_change_mph": post_speed - pre_speed,
                "speed_pct_change": (post_speed / pre_speed - 1.0) if pre_speed else np.nan,
                "pre_p75_speed_mph": float(pre["p75_speed_mph"].iloc[0]),
                "post_p75_speed_mph": float(post["p75_speed_mph"].iloc[0]),
                "pre_median_trip_time_min": float(pre["median_trip_time_min"].iloc[0]),
                "post_median_trip_time_min": float(post["median_trip_time_min"].iloc[0]),
                "pre_slow_trip_share": float(pre["slow_trip_share"].iloc[0]),
                "post_slow_trip_share": float(post["slow_trip_share"].iloc[0]),
            })

    add_segment("cbd_relation", df, "cbd_relation")
    cbd_only = df[df["cbd_related"] == 1].copy()
    add_segment("peak_period_cbd_related", cbd_only, "peak_flag", {0: "off_peak", 1: "peak"})
    add_segment("weekday_cbd_related", cbd_only, "weekday_flag", {0: "weekend", 1: "weekday"})
    add_segment("provider_cbd_related", cbd_only, "provider")
    add_segment("distance_bin_cbd_related", cbd_only, "trip_distance_bin")

    out = pd.DataFrame(rows).sort_values(["segment_type", "speed_pct_change"], ascending=[True, False])
    out.to_csv(transit_table_dir() / "who_benefits_speed_summary.csv", index=False)

    plot_df = out[out["segment_type"].isin([
        "cbd_relation", "peak_period_cbd_related", "weekday_cbd_related",
        "provider_cbd_related", "distance_bin_cbd_related",
    ])].copy()
    plot_df = plot_df[plot_df["segment"] != "non_cbd"].copy()
    plot_df["label"] = plot_df["segment_type"].str.replace("_cbd_related", "", regex=False).str.replace("_", " ", regex=False) + ": " + plot_df["segment"]
    plot_df = plot_df.sort_values("speed_pct_change", ascending=True).tail(16)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(plot_df) + 1.5)))
    ax.barh(plot_df["label"], plot_df["speed_pct_change"] * 100.0)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Median speed change, post vs pre (%)")
    ax.set_title("Who benefits most from speed gains?")
    save_plot(fig, transit_fig_dir() / "fig_speed_gain_by_segment.png")
    return out


def run_deep_dive_regressions(df: pd.DataFrame) -> pd.DataFrame:
    print_banner("Running composition / reliability deep-dive regressions")
    reg_df = df.sample(n=min(len(df), CONFIG["max_rows_for_trip_regression"]), random_state=42).copy()
    outputs = []
    specs = [
        (
            "deep_dive_log_speed_by_relation",
            "log_speed ~ post_policy * C(cbd_relation, Treatment(reference='non_cbd')) + log_trip_miles + C(hour) + C(dow) + C(provider)",
        ),
        (
            "deep_dive_slow_trip_lpm",
            "slow_trip ~ post_policy * cbd_related + C(trip_distance_bin) + C(hour) + C(dow) + C(provider)",
        ),
        (
            "deep_dive_high_time_per_mile_lpm",
            "high_time_per_mile ~ post_policy * cbd_related + C(trip_distance_bin) + C(hour) + C(dow) + C(provider)",
        ),
        (
            "deep_dive_log_trip_time",
            "log_trip_time_min ~ post_policy * cbd_related + log_trip_miles + C(hour) + C(dow) + C(provider)",
        ),
    ]
    for name, formula in specs:
        model = smf.ols(formula, data=reg_df).fit(cov_type="HC1")
        outputs.append(export_model(model, transit_table_dir() / f"{name}.txt", transit_table_dir() / f"{name}_coefficients.csv", name))
    coefs = pd.concat(outputs, ignore_index=True)
    key = coefs[coefs["term"].str.contains("post_policy", regex=False)].copy()
    key.to_csv(transit_table_dir() / "deep_dive_regression_key_coefficients.csv", index=False)
    return key


def run_composition_reliability_deep_dive(clean_df: pd.DataFrame) -> Dict[str, object]:
    print_banner("Running composition / reliability / speed-benefit deep dive")
    ensure_dir(transit_fig_dir())
    ensure_dir(transit_table_dir())
    deep_df = build_deep_dive_dataset(clean_df)
    composition = build_composition_deep_dive_outputs(deep_df)
    reliability = build_reliability_deep_dive_outputs(deep_df)
    benefits = build_who_benefits_outputs(deep_df)
    key_coefs = run_deep_dive_regressions(deep_df)
    return {
        "rows": int(len(deep_df)),
        "composition_rows": int(len(composition)),
        "reliability_rows": int(len(reliability)),
        "benefit_rows": int(len(benefits)),
        "regression_key_rows": int(len(key_coefs)),
    }


def fetch_json(url: str, params: Optional[Dict[str, str]], warnings: List[str], label: str) -> Optional[object]:
    full_url = url if not params else f"{url}?{urlencode(params)}"
    try:
        req = Request(full_url, headers={"User-Agent": "nyc-congestion-project/1.0"})
        with urlopen(req, timeout=int(CONFIG["request_timeout"])) as resp:
            payload = resp.read(int(CONFIG["max_download_mb"]) * 1024 * 1024 + 1)
            if len(payload) > int(CONFIG["max_download_mb"]) * 1024 * 1024:
                transit_warn(f"Skipping {label}: API response exceeded {CONFIG['max_download_mb']} MB.", warnings)
                return None
            return json.loads(payload.decode("utf-8"))
    except Exception as exc:
        transit_warn(f"Could not fetch {label}: {exc}", warnings)
        return None


def fetch_mta_ridership_metadata(warnings: List[str], metadata_url: Optional[str] = None, label: str = "MTA Subway Hourly Ridership metadata") -> Dict[str, Optional[str]]:
    meta = fetch_json(str(metadata_url or CONFIG["mta_subway_hourly_ridership_metadata"]), None, warnings, label)
    if not isinstance(meta, dict):
        return {}
    field_names = [c.get("fieldName") for c in meta.get("columns", []) if c.get("fieldName")]
    return {
        "timestamp": pick_column(field_names, ["transit_timestamp", "timestamp", "date_time", "datetime", "date"]),
        "mode": pick_column(field_names, ["transit_mode", "mode"]),
        "station": pick_column(field_names, ["station_complex", "station_complex_id", "station", "complex_id"]),
        "ridership": pick_column(field_names, ["ridership", "riders", "entries"]),
        "latitude": pick_column(field_names, ["latitude", "lat"]),
        "longitude": pick_column(field_names, ["longitude", "lon", "lng"]),
    }


def normalize_socrata_daily_ridership(rows: List[dict], station_col: str, date_col: str, rider_col: str, lat_col: Optional[str], lon_col: Optional[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out = pd.DataFrame()
    out["station_complex"] = df[station_col].astype(str) if station_col in df.columns else ""
    out["service_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.floor("D") if date_col in df.columns else pd.NaT
    out["ridership"] = pd.to_numeric(df[rider_col], errors="coerce") if rider_col in df.columns else np.nan
    if lat_col and lat_col in df.columns:
        out["latitude"] = pd.to_numeric(df[lat_col], errors="coerce")
    else:
        out["latitude"] = np.nan
    if lon_col and lon_col in df.columns:
        out["longitude"] = pd.to_numeric(df[lon_col], errors="coerce")
    else:
        out["longitude"] = np.nan
    return out.dropna(subset=["service_date", "ridership"])


def ridership_months(df: pd.DataFrame) -> List[str]:
    if df.empty or "service_date" not in df.columns:
        return []
    dates = pd.to_datetime(df["service_date"], errors="coerce")
    return sorted(dates.dt.strftime("%Y-%m").dropna().unique().tolist())


def required_ridership_windows() -> List[Tuple[str, str, str]]:
    windows = []
    for month in CONFIG["mta_required_ridership_months"]:
        start = pd.Period(month, freq="M").to_timestamp()
        end = start + pd.offsets.MonthBegin(1)
        windows.append((month, start.strftime("%Y-%m-%dT00:00:00"), end.strftime("%Y-%m-%dT00:00:00")))
    return windows


def month_range_strings(start_month: str, end_month: str) -> List[str]:
    start = pd.Period(start_month, freq="M")
    end = pd.Period(end_month, freq="M")
    if end < start:
        return []
    return [str(month) for month in pd.period_range(start, end, freq="M")]


def monthly_panel_target_months(clean_df: pd.DataFrame) -> List[str]:
    start_month = str(CONFIG["mta_monthly_panel_start"])
    months = pd.Series(dtype=str)
    if "source_month_tag" in clean_df.columns:
        months = clean_df["source_month_tag"].dropna().astype(str)
    if months.empty:
        end_month = max(CONFIG["mta_required_ridership_months"])
    else:
        end_month = str(months.max())
    return month_range_strings(start_month, end_month)


def monthly_ridership_api_windows(target_months: List[str]) -> List[Tuple[Dict[str, str], str, str]]:
    if not target_months:
        return []
    start = pd.Period(min(target_months), freq="M")
    end_exclusive = pd.Period(max(target_months), freq="M") + 1
    split = pd.Period("2025-01", freq="M")
    windows = []
    if start < split:
        legacy_end = min(end_exclusive, split)
        windows.append((
            ridership_endpoint_for_month(str(start)),
            start.to_timestamp().strftime("%Y-%m-%dT00:00:00"),
            legacy_end.to_timestamp().strftime("%Y-%m-%dT00:00:00"),
        ))
    if end_exclusive > split:
        modern_start = max(start, split)
        windows.append((
            ridership_endpoint_for_month(str(modern_start)),
            modern_start.to_timestamp().strftime("%Y-%m-%dT00:00:00"),
            end_exclusive.to_timestamp().strftime("%Y-%m-%dT00:00:00"),
        ))
    return windows


def ridership_endpoint_for_month(month: str) -> Dict[str, str]:
    if pd.Period(month, freq="M") >= pd.Period("2025-01", freq="M"):
        return {
            "api": str(CONFIG["mta_subway_hourly_ridership_2025_api"]),
            "metadata": str(CONFIG["mta_subway_hourly_ridership_2025_metadata"]),
            "label": "MTA Subway Hourly Ridership: Beginning 2025",
        }
    return {
        "api": str(CONFIG["mta_subway_hourly_ridership_api"]),
        "metadata": str(CONFIG["mta_subway_hourly_ridership_metadata"]),
        "label": "MTA Subway Hourly Ridership: 2020-2024",
    }


def try_fetch_mta_ridership_limited(warnings: List[str]) -> Tuple[Optional[pd.DataFrame], Dict[str, object]]:
    required_months = list(CONFIG["mta_required_ridership_months"])
    status: Dict[str, object] = {
        "enabled": bool(CONFIG["enable_transit_ridership_download"]),
        "attempted": False,
        "downloaded": False,
        "rows": 0,
        "query_type": None,
        "required_months": required_months,
        "available_months": [],
        "missing_months": required_months,
        "message": "",
    }
    if not CONFIG["enable_transit_ridership_download"]:
        status["message"] = "Disabled by config."
        return None, status

    out_path = transit_input_dir() / "mta_subway_hourly_ridership_limited.csv"
    if out_path.exists():
        try:
            df = pd.read_csv(out_path)
            df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce").dt.floor("D")
            available = ridership_months(df)
            missing = sorted(set(required_months) - set(available))
            if not missing:
                status.update({
                    "attempted": False,
                    "downloaded": True,
                    "rows": int(len(df)),
                    "query_type": "local_cached",
                    "available_months": available,
                    "missing_months": [],
                    "message": f"Loaded cached {out_path}; coverage months: {', '.join(available)}.",
                })
                return df, status
            transit_warn(
                f"Cached ridership file lacks required months {missing}; refreshing compact station-day extract from Socrata.",
                warnings,
            )
        except Exception as exc:
            transit_warn(f"Cached ridership file could not be read ({exc}); attempting API.", warnings)

    status["attempted"] = True
    max_rows = int(CONFIG["max_transit_ridership_rows"])
    all_rows: List[dict] = []
    fields_by_endpoint: Dict[str, Dict[str, Optional[str]]] = {}
    for month, start, end in required_ridership_windows():
        remaining = max_rows - len(all_rows)
        if remaining <= 0:
            transit_warn(f"Reached max_transit_ridership_rows={max_rows:,} before completing all required months.", warnings)
            break
        endpoint = ridership_endpoint_for_month(month)
        endpoint_key = endpoint["api"]
        if endpoint_key not in fields_by_endpoint:
            fields_by_endpoint[endpoint_key] = fetch_mta_ridership_metadata(warnings, endpoint["metadata"], f"{endpoint['label']} metadata")
        fields = fields_by_endpoint[endpoint_key]
        ts_col = fields.get("timestamp")
        station_col = fields.get("station")
        rider_col = fields.get("ridership")
        mode_col = fields.get("mode")
        lat_col = fields.get("latitude")
        lon_col = fields.get("longitude")
        if not ts_col or not station_col or not rider_col:
            status["message"] = f"Could not identify timestamp/station/ridership fields from Socrata metadata for {endpoint['label']}."
            transit_warn(str(status["message"]), warnings)
            return None, status
        date_expr = f"date_trunc_ymd({ts_col})"
        optional_select = ""
        if lat_col:
            optional_select += f", max({lat_col}) as latitude"
        if lon_col:
            optional_select += f", max({lon_col}) as longitude"
        where = f"{ts_col} >= '{start}' AND {ts_col} < '{end}'"
        if mode_col:
            where += f" AND lower({mode_col}) = 'subway'"
        params = {
            "$select": f"{station_col} as station_complex, {date_expr} as service_date, sum({rider_col}) as ridership{optional_select}",
            "$where": where,
            "$group": f"{station_col}, {date_expr}",
            "$order": f"service_date, {station_col}",
            "$limit": str(min(remaining, max_rows)),
        }
        rows = fetch_json(endpoint["api"], params, warnings, f"MTA ridership station-day aggregate {month} from {endpoint['label']}")
        if rows is None:
            status["message"] = "Aggregated Socrata query failed; ridership-enhanced analysis skipped."
            return None, status
        if not isinstance(rows, list):
            status["message"] = "Aggregated Socrata query returned non-list JSON; ridership-enhanced analysis skipped."
            transit_warn(str(status["message"]), warnings)
            return None, status
        if not rows:
            transit_warn(f"MTA ridership query returned no rows for {month}; this month may be unavailable in the API.", warnings)
        all_rows.extend(rows)

    ridership = normalize_socrata_daily_ridership(all_rows, "station_complex", "service_date", "ridership", "latitude", "longitude")
    if ridership.empty:
        status["message"] = "MTA ridership API returned no usable rows."
        transit_warn(str(status["message"]), warnings)
        return None, status
    ridership = ridership.head(max_rows).copy()
    ensure_dir(out_path.parent)
    ridership.to_csv(out_path, index=False)
    available = ridership_months(ridership)
    missing = sorted(set(required_months) - set(available))
    if missing:
        transit_warn(f"Saved ridership extract is still missing required months: {missing}.", warnings)
    status.update({
        "downloaded": True,
        "rows": int(len(ridership)),
        "query_type": "socrata_station_day_aggregate_by_month",
        "available_months": available,
        "missing_months": missing,
        "message": f"Saved compact station-day ridership query to {out_path}; coverage months: {', '.join(available) or 'none'}; missing: {', '.join(missing) or 'none'}.",
    })
    return ridership, status


def normalize_socrata_monthly_ridership(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["month", "monthly_subway_ridership"])
    df = pd.DataFrame(rows)
    month_col = "month_start" if "month_start" in df.columns else pick_column(df.columns.tolist(), ["month", "service_month", "date_trunc_ym"])
    rider_col = "monthly_subway_ridership" if "monthly_subway_ridership" in df.columns else pick_column(df.columns.tolist(), ["ridership", "riders", "entries"])
    if not month_col or not rider_col:
        return pd.DataFrame(columns=["month", "monthly_subway_ridership"])
    out = pd.DataFrame()
    out["month"] = pd.to_datetime(df[month_col], errors="coerce").dt.strftime("%Y-%m")
    out["monthly_subway_ridership"] = pd.to_numeric(df[rider_col], errors="coerce")
    out = out.dropna(subset=["month", "monthly_subway_ridership"])
    return out.groupby("month", as_index=False).agg(monthly_subway_ridership=("monthly_subway_ridership", "sum"))


def station_day_to_monthly_ridership(ridership_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if ridership_df is None or ridership_df.empty or "service_date" not in ridership_df.columns:
        return pd.DataFrame(columns=["month", "monthly_subway_ridership"])
    r = ridership_df.copy()
    r["service_date"] = pd.to_datetime(r["service_date"], errors="coerce")
    r["month"] = r["service_date"].dt.strftime("%Y-%m")
    r["ridership"] = pd.to_numeric(r["ridership"], errors="coerce")
    return (
        r.dropna(subset=["month", "ridership"])
        .groupby("month", as_index=False)
        .agg(monthly_subway_ridership=("ridership", "sum"))
    )


def try_fetch_mta_monthly_ridership_panel(
    clean_df: pd.DataFrame,
    ridership_df: Optional[pd.DataFrame],
    warnings: List[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    target_months = monthly_panel_target_months(clean_df)
    status: Dict[str, object] = {
        "enabled": bool(CONFIG["enable_transit_ridership_download"]),
        "attempted": False,
        "downloaded": False,
        "rows": 0,
        "query_type": None,
        "target_months": target_months,
        "available_months": [],
        "missing_months": target_months,
        "message": "",
    }
    out_path = transit_input_dir() / "mta_subway_monthly_ridership_panel.csv"

    if out_path.exists():
        try:
            cached = pd.read_csv(out_path)
            if {"month", "monthly_subway_ridership"}.issubset(cached.columns):
                cached["month"] = cached["month"].astype(str)
                cached["monthly_subway_ridership"] = pd.to_numeric(cached["monthly_subway_ridership"], errors="coerce")
                cached = cached.dropna(subset=["month", "monthly_subway_ridership"])
                available = sorted(cached["month"].unique().tolist())
                missing = sorted(set(target_months) - set(available))
                if not missing:
                    status.update({
                        "downloaded": True,
                        "rows": int(len(cached)),
                        "query_type": "local_cached_monthly",
                        "available_months": available,
                        "missing_months": [],
                        "message": f"Loaded cached monthly subway ridership panel {out_path}; coverage months: {', '.join(available)}.",
                    })
                    return cached, status
        except Exception as exc:
            transit_warn(f"Cached monthly subway ridership panel could not be read ({exc}); attempting API.", warnings)

    if not CONFIG["enable_transit_ridership_download"]:
        fallback = station_day_to_monthly_ridership(ridership_df)
        available = sorted(fallback["month"].astype(str).unique().tolist()) if not fallback.empty else []
        missing = sorted(set(target_months) - set(available))
        status.update({
            "downloaded": False,
            "rows": int(len(fallback)),
            "query_type": "station_day_cache_fallback",
            "available_months": available,
            "missing_months": missing,
            "message": "Monthly ridership API disabled; using station-day cache fallback where available.",
        })
        return fallback, status

    status["attempted"] = True
    all_rows: List[dict] = []
    fields_by_endpoint: Dict[str, Dict[str, Optional[str]]] = {}
    for endpoint, start, end in monthly_ridership_api_windows(target_months):
        endpoint_key = endpoint["api"]
        if endpoint_key not in fields_by_endpoint:
            fields_by_endpoint[endpoint_key] = fetch_mta_ridership_metadata(warnings, endpoint["metadata"], f"{endpoint['label']} metadata")
        fields = fields_by_endpoint[endpoint_key]
        ts_col = fields.get("timestamp")
        rider_col = fields.get("ridership")
        mode_col = fields.get("mode")
        if not ts_col or not rider_col:
            transit_warn(f"Could not identify timestamp/ridership fields for monthly query from {endpoint['label']}.", warnings)
            continue
        date_expr = f"date_trunc_ym({ts_col})"
        where = f"{ts_col} >= '{start}' AND {ts_col} < '{end}'"
        if mode_col:
            where += f" AND lower({mode_col}) = 'subway'"
        params = {
            "$select": f"{date_expr} as month_start, sum({rider_col}) as monthly_subway_ridership",
            "$where": where,
            "$group": date_expr,
            "$order": "month_start",
            "$limit": str(int(CONFIG["max_monthly_ridership_rows"])),
        }
        rows = fetch_json(endpoint["api"], params, warnings, f"MTA monthly subway ridership aggregate from {endpoint['label']}")
        if isinstance(rows, list):
            all_rows.extend(rows)
        elif rows is None:
            transit_warn(f"Monthly subway ridership query failed for {endpoint['label']}; using available fallback months if possible.", warnings)
        else:
            transit_warn(f"Monthly subway ridership query returned non-list JSON for {endpoint['label']}; using available fallback months if possible.", warnings)

    monthly = normalize_socrata_monthly_ridership(all_rows)
    if monthly.empty:
        monthly = station_day_to_monthly_ridership(ridership_df)
        available = sorted(monthly["month"].astype(str).unique().tolist()) if not monthly.empty else []
        missing = sorted(set(target_months) - set(available))
        status.update({
            "downloaded": False,
            "rows": int(len(monthly)),
            "query_type": "station_day_cache_fallback",
            "available_months": available,
            "missing_months": missing,
            "message": f"Monthly subway API returned no usable rows; using station-day cache fallback with coverage months: {', '.join(available) or 'none'}.",
        })
        return monthly, status

    monthly = monthly[monthly["month"].isin(target_months)].copy()
    ensure_dir(out_path.parent)
    monthly.to_csv(out_path, index=False)
    available = sorted(monthly["month"].astype(str).unique().tolist())
    missing = sorted(set(target_months) - set(available))
    if missing:
        transit_warn(f"Monthly subway ridership panel is missing target months: {missing}.", warnings)
    status.update({
        "downloaded": True,
        "rows": int(len(monthly)),
        "query_type": "socrata_monthly_aggregate",
        "available_months": available,
        "missing_months": missing,
        "message": f"Saved monthly subway ridership panel to {out_path}; coverage months: {', '.join(available) or 'none'}; missing: {', '.join(missing) or 'none'}.",
    })
    return monthly, status


def run_ridership_complementarity_check(transit_df: pd.DataFrame, ridership_df: Optional[pd.DataFrame], warnings: List[str]) -> Dict[str, object]:
    status = {"ran": False, "message": "Ridership data unavailable; skipped."}
    if ridership_df is None or ridership_df.empty:
        return status
    try:
        ridehail_daily = aggregate_proxy_counts(transit_df, ["trip_date"]).rename(columns={"trip_date": "service_date"})
        ridehail_daily["service_date"] = pd.to_datetime(ridehail_daily["service_date"], errors="coerce").dt.floor("D")
        transit_daily = ridership_df.groupby("service_date", as_index=False).agg(subway_ridership=("ridership", "sum"))
        transit_daily["service_date"] = pd.to_datetime(transit_daily["service_date"], errors="coerce").dt.floor("D")
        merged = transit_daily.merge(ridehail_daily, on="service_date", how="inner")
        if merged.empty:
            status["message"] = "Ridership dates did not overlap with HVFHV short-run window; skipped merge."
            transit_warn(str(status["message"]), warnings)
            return status
        merged["subway_ridership_index"] = merged["subway_ridership"] / merged["subway_ridership"].mean()
        merged["near_transit_ridehail_index"] = merged["any_near_transit_count"] / merged["any_near_transit_count"].mean()
        merged.to_csv(transit_table_dir() / "transit_ridership_complementarity_daily.csv", index=False)

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(merged["service_date"], merged["subway_ridership_index"], label="Subway ridership index")
        ax.plot(merged["service_date"], merged["near_transit_ridehail_index"], label="Near-transit ride-hailing index")
        ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
        ax.set_title("Exploratory aggregate complementarity check")
        ax.set_xlabel("Date")
        ax.set_ylabel("Index, mean = 1 over overlap")
        ax.legend()
        save_plot(fig, transit_fig_dir() / "fig_ridership_vs_ridehail_daily.png")
        status.update({"ran": True, "message": "Merged citywide station-day subway ridership with daily near-transit ride-hailing intensity. This is aggregate only, not individual transfer evidence.", "rows": int(len(merged))})
        return status
    except Exception as exc:
        status["message"] = f"Ridership complementarity check failed: {exc}"
        transit_warn(str(status["message"]), warnings)
        return status


def save_placeholder_plot(out_path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, transform=ax.transAxes)
    save_plot(fig, out_path)


def pct_change(pre: float, post: float) -> float:
    if pd.isna(pre) or pd.isna(post) or pre == 0:
        return np.nan
    return post / pre - 1


def index_series_to_base(df: pd.DataFrame, value_col: str, base_month: str) -> pd.Series:
    base_rows = df.loc[df["month"] == base_month, value_col].dropna()
    if base_rows.empty or base_rows.iloc[0] == 0:
        base_rows = df[value_col].dropna()
    if base_rows.empty or base_rows.iloc[0] == 0:
        return pd.Series(np.nan, index=df.index)
    return df[value_col] / float(base_rows.iloc[0]) * 100


def discover_local_hvfhv_month_files() -> List[Tuple[str, str, str, Path]]:
    role_by_month = {month: role for cfg_key, month, role in MONTH_SPECS}
    files: Dict[str, Path] = {}
    pattern = re.compile(r"fhvhv_tripdata_(\d{4}-\d{2})\.parquet$")
    for path in sorted(SCRIPT_DIR.glob("fhvhv_tripdata_*.parquet")):
        match = pattern.search(path.name)
        if match:
            files[match.group(1)] = path
    return [
        ("discovered_local_hvfhv_path", month, role_by_month.get(month, "monthly_panel_discovered"), path)
        for month, path in sorted(files.items())
    ]


def hvfhv_raw_path(month: str) -> Path:
    return SCRIPT_DIR / f"fhvhv_tripdata_{month}.parquet"


def hvfhv_monthly_sample_path(month: str) -> Path:
    return monthly_sample_dir() / f"hvfhv_sample_{month}.parquet"


def hvfhv_download_url(month: str) -> str:
    return str(CONFIG["hvhv_download_url_template"]).format(month=month)


def content_length_for_url(url: str, warnings: List[str]) -> Optional[int]:
    try:
        req = Request(url, method="HEAD", headers={"User-Agent": "nyc-congestion-project/1.0"})
        with urlopen(req, timeout=int(CONFIG["request_timeout"])) as resp:
            size = resp.headers.get("Content-Length")
            return int(size) if size else None
    except Exception as exc:
        transit_warn(f"Could not check HVFHV file size for {url}: {exc}", warnings)
        return None


def download_hvfhv_month_if_needed(month: str, warnings: List[str]) -> Dict[str, object]:
    path = hvfhv_raw_path(month)
    if path.exists():
        return {"month": month, "status": "present", "path": str(path), "reason": "already local"}

    url = hvfhv_download_url(month)
    size_bytes = content_length_for_url(url, warnings)
    max_bytes = int(CONFIG["max_hvhv_download_mb"]) * 1024 * 1024
    if size_bytes is not None and size_bytes > max_bytes:
        return {
            "month": month,
            "status": "skipped",
            "path": str(path),
            "url": url,
            "content_length_bytes": size_bytes,
            "reason": f"file size {size_bytes / 1024 / 1024:.1f} MB exceeds max_hvhv_download_mb={CONFIG['max_hvhv_download_mb']}",
        }

    free_bytes = shutil.disk_usage(SCRIPT_DIR).free
    needed_bytes = (size_bytes or max_bytes) + 500 * 1024 * 1024
    if free_bytes < needed_bytes:
        return {
            "month": month,
            "status": "skipped",
            "path": str(path),
            "url": url,
            "content_length_bytes": size_bytes,
            "reason": "not enough free disk space for guarded download",
        }

    tmp_path = path.with_suffix(path.suffix + ".part")
    bytes_written = 0
    try:
        ensure_dir(path.parent)
        req = Request(url, headers={"User-Agent": "nyc-congestion-project/1.0"})
        with urlopen(req, timeout=int(CONFIG["request_timeout"])) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > max_bytes:
                    fh.close()
                    tmp_path.unlink(missing_ok=True)
                    return {
                        "month": month,
                        "status": "skipped",
                        "path": str(path),
                        "url": url,
                        "content_length_bytes": size_bytes,
                        "reason": f"stream exceeded max_hvhv_download_mb={CONFIG['max_hvhv_download_mb']}",
                    }
                fh.write(chunk)
        tmp_path.replace(path)
        return {
            "month": month,
            "status": "downloaded",
            "path": str(path),
            "url": url,
            "content_length_bytes": size_bytes or bytes_written,
            "reason": "downloaded official TLC parquet",
        }
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        transit_warn(f"Could not download HVFHV {month} from {url}: {exc}", warnings)
        return {"month": month, "status": "skipped", "path": str(path), "url": url, "reason": str(exc)}


def select_expr_for_optional_column(cols: set, col: str, dtype: str = "DOUBLE") -> str:
    return col if col in cols else f"CAST(NULL AS {dtype}) AS {col}"


def create_or_reuse_hvfhv_monthly_sample(month: str, raw_path: Path, warnings: List[str]) -> Dict[str, object]:
    sample_path = hvfhv_monthly_sample_path(month)
    if sample_path.exists():
        cols = set(get_parquet_columns(str(sample_path)))
        return {
            "month": month,
            "status": "reused",
            "sample_path": str(sample_path),
            "raw_path": str(raw_path),
            "cbd_congestion_fee_available": "cbd_congestion_fee" in cols,
            "reason": "sample already exists",
        }

    try:
        cols = set(get_parquet_columns(str(raw_path)))
        required = {"pickup_datetime", "PULocationID", "DOLocationID"}
        missing = sorted(required - cols)
        if missing:
            return {"month": month, "status": "skipped", "sample_path": str(sample_path), "raw_path": str(raw_path), "reason": f"missing required columns: {missing}"}

        select_cols = [
            select_expr_for_optional_column(cols, "pickup_datetime", "TIMESTAMP"),
            select_expr_for_optional_column(cols, "dropoff_datetime", "TIMESTAMP"),
            select_expr_for_optional_column(cols, "PULocationID", "INTEGER"),
            select_expr_for_optional_column(cols, "DOLocationID", "INTEGER"),
            select_expr_for_optional_column(cols, "hvfhs_license_num", "VARCHAR"),
            select_expr_for_optional_column(cols, "trip_miles"),
            select_expr_for_optional_column(cols, "trip_time", "BIGINT"),
            select_expr_for_optional_column(cols, "base_passenger_fare"),
            select_expr_for_optional_column(cols, "tolls"),
            select_expr_for_optional_column(cols, "bcf"),
            select_expr_for_optional_column(cols, "sales_tax"),
            select_expr_for_optional_column(cols, "congestion_surcharge"),
            select_expr_for_optional_column(cols, "airport_fee"),
            select_expr_for_optional_column(cols, "tips"),
            select_expr_for_optional_column(cols, "driver_pay"),
            select_expr_for_optional_column(cols, "cbd_congestion_fee"),
        ]
        sample_percent = float(CONFIG["monthly_hvhv_sample_rate"]) * 100.0
        sample_seed = int(CONFIG["monthly_hvhv_random_seed"])
        sql = f"""
        COPY (
            SELECT {', '.join(select_cols)}
            FROM read_parquet('{raw_path}')
            USING SAMPLE bernoulli({sample_percent} PERCENT) REPEATABLE({sample_seed})
        )
        TO '{sample_path}' (FORMAT PARQUET)
        """
        ensure_dir(sample_path.parent)
        con = duckdb.connect()
        try:
            con.execute(sql)
            sample_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{sample_path}')").fetchone()[0]
        finally:
            con.close()
        return {
            "month": month,
            "status": "sampled",
            "sample_path": str(sample_path),
            "raw_path": str(raw_path),
            "sample_rows": int(sample_rows),
            "sample_rate": float(CONFIG["monthly_hvhv_sample_rate"]),
            "sample_seed": sample_seed,
            "cbd_congestion_fee_available": "cbd_congestion_fee" in cols,
            "reason": "created compact monthly sample",
        }
    except Exception as exc:
        sample_path.unlink(missing_ok=True)
        transit_warn(f"Could not create monthly HVFHV sample for {month}: {exc}", warnings)
        return {"month": month, "status": "skipped", "sample_path": str(sample_path), "raw_path": str(raw_path), "reason": str(exc)}


def prepare_2025_hvfhv_downloads_and_samples(warnings: List[str]) -> Dict[str, object]:
    ensure_dir(monthly_sample_dir())
    target_months = list(CONFIG["hvhv_2025_panel_months"])
    priority_months = list(CONFIG["start_with_months"])
    max_new = int(CONFIG["max_new_hvhv_months_to_download"])
    downloaded: List[str] = []
    skipped: List[Dict[str, object]] = []
    download_rows: List[Dict[str, object]] = []

    for month in target_months:
        raw_path = hvfhv_raw_path(month)
        if raw_path.exists():
            download_rows.append({"month": month, "status": "present", "path": str(raw_path), "reason": "already local"})
            continue
        if month not in priority_months:
            row = {"month": month, "status": "skipped", "path": str(raw_path), "reason": "not in START_WITH_MONTHS for this controlled run"}
            skipped.append(row)
            download_rows.append(row)
            continue
        if len(downloaded) >= max_new:
            row = {"month": month, "status": "skipped", "path": str(raw_path), "reason": f"not attempted because max_new_hvhv_months_to_download={max_new}"}
            skipped.append(row)
            download_rows.append(row)
            continue
        row = download_hvfhv_month_if_needed(month, warnings)
        download_rows.append(row)
        if row["status"] == "downloaded":
            downloaded.append(month)
        elif row["status"] == "skipped":
            skipped.append(row)

    sample_rows: List[Dict[str, object]] = []
    for month in target_months:
        raw_path = hvfhv_raw_path(month)
        if raw_path.exists():
            sample_rows.append(create_or_reuse_hvfhv_monthly_sample(month, raw_path, warnings))
        else:
            sample_rows.append({"month": month, "status": "skipped", "sample_path": str(hvfhv_monthly_sample_path(month)), "raw_path": str(raw_path), "reason": "raw parquet not available"})

    download_df = pd.DataFrame(download_rows)
    sample_df = pd.DataFrame(sample_rows)
    if not download_df.empty:
        download_df.to_csv(transit_table_dir() / "hvhv_2025_download_status.csv", index=False)
    if not sample_df.empty:
        sample_df.to_csv(transit_table_dir() / "hvhv_2025_monthly_sample_status.csv", index=False)

    sampled_months = sample_df.loc[sample_df["status"].isin(["sampled", "reused"]), "month"].astype(str).tolist() if not sample_df.empty else []
    fee_months = sample_df.loc[
        sample_df["status"].isin(["sampled", "reused"]) & (sample_df.get("cbd_congestion_fee_available", False) == True),
        "month",
    ].astype(str).tolist() if not sample_df.empty else []

    return {
        "checked": True,
        "downloaded_months": downloaded,
        "sampled_months": sampled_months,
        "skipped_months": [f"{row.get('month')}: {row.get('reason')}" for row in skipped],
        "cbd_congestion_fee_available_months": fee_months,
        "download_status_path": str(transit_table_dir() / "hvhv_2025_download_status.csv"),
        "sample_status_path": str(transit_table_dir() / "hvhv_2025_monthly_sample_status.csv"),
    }


def discover_sampled_hvfhv_month_files() -> Dict[str, Path]:
    files: Dict[str, Path] = {}
    pattern = re.compile(r"hvfhv_sample_(\d{4}-\d{2})\.parquet$")
    sample_base = monthly_sample_dir()
    for path in sorted(sample_base.glob("hvfhv_sample_*.parquet")):
        match = pattern.search(path.name)
        if match:
            files[match.group(1)] = path
    return files


def aggregate_one_ridehail_sample_month(month: str, path: Path, source: str, warnings: List[str]) -> Tuple[Optional[Dict[str, object]], pd.DataFrame]:
    cbd_ids = ", ".join(str(int(x)) for x in CONFIG["cbd_zone_ids"])
    role_by_month = {m: role for _, m, role in MONTH_SPECS}
    try:
        cols = set(get_parquet_columns(str(path)))
        if not {"PULocationID", "DOLocationID"}.issubset(cols):
            raise ValueError("PULocationID/DOLocationID not found")
        fee_expr = "CAST(cbd_congestion_fee AS DOUBLE)" if "cbd_congestion_fee" in cols else "CAST(NULL AS DOUBLE)"
        sql = f"""
        WITH sample AS (
            SELECT
                CAST(PULocationID AS INTEGER) AS pu,
                CAST(DOLocationID AS INTEGER) AS doloc,
                {fee_expr} AS cbd_congestion_fee
            FROM read_parquet('{path}')
        ),
        labeled AS (
            SELECT
                *,
                CASE
                    WHEN pu IN ({cbd_ids}) AND doloc IN ({cbd_ids}) THEN 'within_cbd'
                    WHEN pu NOT IN ({cbd_ids}) AND doloc IN ({cbd_ids}) THEN 'cbd_inbound'
                    WHEN pu IN ({cbd_ids}) AND doloc NOT IN ({cbd_ids}) THEN 'cbd_outbound'
                    ELSE 'non_cbd'
                END AS cbd_relation
            FROM sample
        )
        SELECT
            COUNT(*) AS monthly_total_ridehail_count_sampled,
            SUM(CASE WHEN cbd_relation != 'non_cbd' THEN 1 ELSE 0 END) AS monthly_cbd_ridehail_count_sampled,
            AVG(cbd_congestion_fee) AS mean_cbd_congestion_fee,
            MEDIAN(cbd_congestion_fee) AS median_cbd_congestion_fee,
            AVG(CASE WHEN cbd_congestion_fee > 0 THEN 1.0 ELSE 0.0 END) AS share_positive_cbd_fee,
            SUM(COALESCE(cbd_congestion_fee, 0)) AS monthly_total_cbd_fee_sampled,
            SUM(CASE WHEN cbd_congestion_fee IS NOT NULL THEN 1 ELSE 0 END) AS cbd_congestion_fee_nonnull_rows
        FROM labeled
        """
        relation_sql = f"""
        WITH sample AS (
            SELECT
                CAST(PULocationID AS INTEGER) AS pu,
                CAST(DOLocationID AS INTEGER) AS doloc,
                {fee_expr} AS cbd_congestion_fee
            FROM read_parquet('{path}')
        ),
        labeled AS (
            SELECT
                *,
                CASE
                    WHEN pu IN ({cbd_ids}) AND doloc IN ({cbd_ids}) THEN 'within_cbd'
                    WHEN pu NOT IN ({cbd_ids}) AND doloc IN ({cbd_ids}) THEN 'cbd_inbound'
                    WHEN pu IN ({cbd_ids}) AND doloc NOT IN ({cbd_ids}) THEN 'cbd_outbound'
                    ELSE 'non_cbd'
                END AS cbd_relation
            FROM sample
        )
        SELECT
            '{month}' AS month,
            cbd_relation,
            COUNT(*) AS sampled_trips,
            AVG(cbd_congestion_fee) AS mean_cbd_congestion_fee,
            MEDIAN(cbd_congestion_fee) AS median_cbd_congestion_fee,
            AVG(CASE WHEN cbd_congestion_fee > 0 THEN 1.0 ELSE 0.0 END) AS share_positive_cbd_fee,
            SUM(COALESCE(cbd_congestion_fee, 0)) AS total_cbd_fee_sampled
        FROM labeled
        GROUP BY cbd_relation
        ORDER BY cbd_relation
        """
        con = duckdb.connect()
        try:
            agg = con.execute(sql).fetch_df()
            relation = con.execute(relation_sql).fetch_df()
        finally:
            con.close()
        total_sampled = int(agg["monthly_total_ridehail_count_sampled"].iloc[0])
        cbd_sampled = int(agg["monthly_cbd_ridehail_count_sampled"].fillna(0).iloc[0])
        fee_nonnull_rows = int(agg["cbd_congestion_fee_nonnull_rows"].iloc[0])
        row = {
            "month": month,
            "source_month_role": role_by_month.get(month, "monthly_panel_discovered"),
            "monthly_total_ridehail_count_sampled": total_sampled,
            "monthly_cbd_ridehail_count_sampled": cbd_sampled,
            "monthly_cbd_ridehail_share_sampled": cbd_sampled / total_sampled if total_sampled else np.nan,
            "ridehail_count_source": source,
            "ridehail_sample_rate": float(CONFIG["monthly_hvhv_sample_rate"]),
            "ridehail_sample_percent": float(CONFIG["monthly_hvhv_sample_rate"]) * 100.0,
            "ridehail_sample_seed": int(CONFIG["monthly_hvhv_random_seed"]),
            "cbd_congestion_fee_available": bool(fee_nonnull_rows > 0),
            "mean_cbd_congestion_fee": float(agg["mean_cbd_congestion_fee"].iloc[0]) if pd.notna(agg["mean_cbd_congestion_fee"].iloc[0]) else np.nan,
            "median_cbd_congestion_fee": float(agg["median_cbd_congestion_fee"].iloc[0]) if pd.notna(agg["median_cbd_congestion_fee"].iloc[0]) else np.nan,
            "share_trips_with_positive_cbd_fee": float(agg["share_positive_cbd_fee"].iloc[0]) if pd.notna(agg["share_positive_cbd_fee"].iloc[0]) else np.nan,
            "share_positive_cbd_fee": float(agg["share_positive_cbd_fee"].iloc[0]) if pd.notna(agg["share_positive_cbd_fee"].iloc[0]) else np.nan,
            "monthly_total_cbd_fee_sampled": float(agg["monthly_total_cbd_fee_sampled"].iloc[0]) if pd.notna(agg["monthly_total_cbd_fee_sampled"].iloc[0]) else np.nan,
            "cbd_congestion_fee_nonnull_rows": fee_nonnull_rows,
        }
        return row, relation
    except Exception as exc:
        transit_warn(f"Could not aggregate monthly HVFHV sample for {month}: {exc}", warnings)
        return None, pd.DataFrame()


def aggregate_ridehail_monthly_from_parquet(warnings: List[str]) -> pd.DataFrame:
    sample_files = discover_sampled_hvfhv_month_files()
    raw_files = {month: path for _, month, _, path in discover_local_hvfhv_month_files()}
    rows = []
    relation_rows = []
    months = sorted(set(sample_files) | set(raw_files))
    for month in months:
        if month in sample_files:
            row, relation = aggregate_one_ridehail_sample_month(month, sample_files[month], "local_hvfhv_monthly_sample_parquet", warnings)
        else:
            raw_path = raw_files[month]
            try:
                sample_status = create_or_reuse_hvfhv_monthly_sample(month, raw_path, warnings)
                if sample_status["status"] in ["sampled", "reused"]:
                    row, relation = aggregate_one_ridehail_sample_month(month, hvfhv_monthly_sample_path(month), "local_hvfhv_monthly_sample_parquet", warnings)
                else:
                    row, relation = None, pd.DataFrame()
            except Exception as exc:
                transit_warn(f"Could not prepare monthly sample for {month}: {exc}", warnings)
                row, relation = None, pd.DataFrame()
        if row is not None:
            rows.append(row)
        if not relation.empty:
            relation_rows.append(relation)
    if relation_rows:
        pd.concat(relation_rows, ignore_index=True).to_csv(transit_table_dir() / "monthly_cbd_fee_by_relation_sampled.csv", index=False)
    return pd.DataFrame(rows)


def aggregate_ridehail_monthly_from_sample(clean_df: pd.DataFrame) -> pd.DataFrame:
    if clean_df.empty or "source_month_tag" not in clean_df.columns:
        return pd.DataFrame(columns=["month", "monthly_total_ridehail_count_sampled", "monthly_cbd_ridehail_count_sampled", "ridehail_count_source"])
    out = (
        clean_df.groupby(["source_month_tag", "source_month_role"], as_index=False)
        .agg(
            monthly_total_ridehail_count_sampled=("source_month_tag", "size"),
            monthly_cbd_ridehail_count_sampled=("cbd_related", "sum"),
        )
        .rename(columns={"source_month_tag": "month"})
    )
    out["monthly_cbd_ridehail_share_sampled"] = (
        out["monthly_cbd_ridehail_count_sampled"] / out["monthly_total_ridehail_count_sampled"].replace(0, np.nan)
    )
    out["ridehail_count_source"] = "cleaned_hvfhv_sample_fallback"
    out["ridehail_sample_percent"] = np.nan
    out["ridehail_sample_seed"] = np.nan
    return out


def safe_log(series: pd.Series) -> pd.Series:
    return np.log(pd.to_numeric(series, errors="coerce").where(lambda s: s > 0))


def build_mode_shift_monthly_index(
    clean_df: pd.DataFrame,
    ridership_df: Optional[pd.DataFrame],
    monthly_ridership_df: Optional[pd.DataFrame],
    warnings: Optional[List[str]] = None,
) -> pd.DataFrame:
    warnings = warnings if warnings is not None else []
    target_months = monthly_panel_target_months(clean_df)
    base = pd.DataFrame({"month": target_months})

    ridehail = aggregate_ridehail_monthly_from_parquet(warnings)
    if ridehail.empty:
        ridehail = aggregate_ridehail_monthly_from_sample(clean_df)
    out = base.merge(ridehail, on="month", how="left")

    if monthly_ridership_df is not None and not monthly_ridership_df.empty:
        subway = monthly_ridership_df.copy()
    else:
        subway = station_day_to_monthly_ridership(ridership_df)
    if not subway.empty:
        subway["month"] = subway["month"].astype(str)
        subway["monthly_subway_ridership"] = pd.to_numeric(subway["monthly_subway_ridership"], errors="coerce")
        subway = subway.groupby("month", as_index=False).agg(monthly_subway_ridership=("monthly_subway_ridership", "sum"))
        out = out.merge(subway, on="month", how="left")
    else:
        out["monthly_subway_ridership"] = np.nan

    numeric_cols = [
        "monthly_total_ridehail_count_sampled",
        "monthly_cbd_ridehail_count_sampled",
        "monthly_cbd_ridehail_share_sampled",
        "monthly_subway_ridership",
        "mean_cbd_congestion_fee",
        "median_cbd_congestion_fee",
        "share_trips_with_positive_cbd_fee",
        "share_positive_cbd_fee",
        "monthly_total_cbd_fee_sampled",
        "cbd_congestion_fee_nonnull_rows",
    ]
    for col in numeric_cols:
        if col not in out.columns:
            out[col] = np.nan
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["monthly_total_ridehail_count"] = out["monthly_total_ridehail_count_sampled"]
    out["monthly_cbd_ridehail_count"] = out["monthly_cbd_ridehail_count_sampled"]
    out["month_start"] = pd.to_datetime(out["month"] + "-01", errors="coerce")
    out["ridehail_data_available"] = out["monthly_total_ridehail_count_sampled"].notna()
    out["subway_data_available"] = out["monthly_subway_ridership"].notna()
    out["all_modes_available"] = out["ridehail_data_available"] & out["subway_data_available"]

    out["total_ridehail_sampled_index_jan2024"] = index_series_to_base(out, "monthly_total_ridehail_count_sampled", "2024-01")
    out["cbd_ridehail_sampled_index_jan2024"] = index_series_to_base(out, "monthly_cbd_ridehail_count_sampled", "2024-01")
    out["monthly_total_ridehail_index_sampled"] = out["total_ridehail_sampled_index_jan2024"]
    out["monthly_cbd_ridehail_index_sampled"] = out["cbd_ridehail_sampled_index_jan2024"]
    out["total_ridehail_index_jan2024"] = out["total_ridehail_sampled_index_jan2024"]
    out["cbd_ridehail_index_jan2024"] = out["cbd_ridehail_sampled_index_jan2024"]
    out["subway_index_jan2024"] = index_series_to_base(out, "monthly_subway_ridership", "2024-01")
    out["subway_index"] = out["subway_index_jan2024"]
    out["total_ridehail_pct_change_from_jan2024"] = out["total_ridehail_index_jan2024"] / 100.0 - 1.0
    out["cbd_ridehail_pct_change_from_jan2024"] = out["cbd_ridehail_index_jan2024"] / 100.0 - 1.0
    out["subway_pct_change_from_jan2024"] = out["subway_index_jan2024"] / 100.0 - 1.0
    out["subway_minus_total_ridehail_index_gap"] = out["subway_index_jan2024"] - out["total_ridehail_index_jan2024"]
    out["subway_minus_cbd_ridehail_index_gap"] = out["subway_index_jan2024"] - out["cbd_ridehail_index_jan2024"]

    base_total_gap = out.loc[out["month"] == "2024-01", "subway_minus_total_ridehail_index_gap"].dropna()
    base_cbd_gap = out.loc[out["month"] == "2024-01", "subway_minus_cbd_ridehail_index_gap"].dropna()
    out["subway_minus_total_gap_change_from_jan2024"] = (
        out["subway_minus_total_ridehail_index_gap"] - float(base_total_gap.iloc[0])
        if not base_total_gap.empty else np.nan
    )
    out["subway_minus_cbd_gap_change_from_jan2024"] = (
        out["subway_minus_cbd_ridehail_index_gap"] - float(base_cbd_gap.iloc[0])
        if not base_cbd_gap.empty else np.nan
    )
    out["log_monthly_total_ridehail_count"] = safe_log(out["monthly_total_ridehail_count"])
    out["log_monthly_cbd_ridehail_count"] = safe_log(out["monthly_cbd_ridehail_count"])
    out["log_monthly_subway_ridership"] = safe_log(out["monthly_subway_ridership"])

    # Backward-compatible aliases for older report text and tables.
    out["ridehail_sample_trips"] = out["monthly_total_ridehail_count"]
    out["cbd_related_ridehail_sample_trips"] = out["monthly_cbd_ridehail_count"]
    out["subway_ridership"] = out["monthly_subway_ridership"]
    out["ridehail_index"] = out["total_ridehail_index_jan2024"]
    out["cbd_related_ridehail_index"] = out["cbd_ridehail_index_jan2024"]
    out["subway_ridership_index"] = out["subway_index_jan2024"]

    out = out.sort_values("month_start").reset_index(drop=True)
    out.to_csv(transit_table_dir() / "monthly_mode_panel.csv", index=False)
    out.to_csv(transit_table_dir() / "mode_shift_monthly_index.csv", index=False)
    return out


def plot_monthly_mode_trends(monthly: pd.DataFrame, out_path: Path, title: str = "Monthly mode trends") -> None:
    plot_df = monthly.sort_values("month_start").copy()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df["month_start"], plot_df["total_ridehail_index_jan2024"], marker="o", label="Total ride-hailing sample")
    ax.plot(plot_df["month_start"], plot_df["cbd_ridehail_index_jan2024"], marker="o", label="CBD-related ride-hailing sample")
    ax.plot(plot_df["month_start"], plot_df["subway_index_jan2024"], marker="o", label="Subway ridership")
    ax.axhline(100, color="gray", linewidth=0.8)
    ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1, label="Policy launch")
    ax.set_title(title)
    ax.set_xlabel("Month")
    ax.set_ylabel("Index, Jan 2024 = 100")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.autofmt_xdate()
    save_plot(fig, out_path)


def plot_cbd_vs_subway_trends(monthly: pd.DataFrame) -> None:
    plot_df = monthly.sort_values("month_start").copy()
    gap_df = plot_df.dropna(subset=["subway_minus_cbd_ridehail_index_gap"]).copy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(plot_df["month_start"], plot_df["cbd_ridehail_index_jan2024"], marker="o", label="CBD-related ride-hailing sample")
    axes[0].plot(plot_df["month_start"], plot_df["subway_index_jan2024"], marker="o", label="Subway ridership")
    axes[0].axhline(100, color="gray", linewidth=0.8)
    axes[0].axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
    axes[0].set_ylabel("Index, Jan 2024 = 100")
    axes[0].set_title("CBD-related ride-hailing vs subway ridership")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].plot(gap_df["month_start"], gap_df["subway_minus_cbd_ridehail_index_gap"], marker="o", color="#4c78a8")
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
    axes[1].set_ylabel("Subway - CBD ride-hail")
    axes[1].set_xlabel("Month")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.autofmt_xdate()
    save_plot(fig, transit_fig_dir() / "fig_cbd_vs_subway_trends.png")


def plot_monthly_cbd_fee_trend(monthly: pd.DataFrame) -> None:
    fee_df = monthly.dropna(subset=["mean_cbd_congestion_fee"]).sort_values("month_start").copy()
    if fee_df.empty:
        save_placeholder_plot(
            transit_fig_dir() / "fig_monthly_cbd_fee_trend.png",
            "Monthly CBD congestion fee trend",
            "No sampled monthly cbd_congestion_fee values were available.",
        )
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(fee_df["month_start"], fee_df["mean_cbd_congestion_fee"], marker="o", label="Mean CBD congestion fee")
    ax.plot(fee_df["month_start"], fee_df["median_cbd_congestion_fee"], marker="o", label="Median CBD congestion fee")
    if "share_positive_cbd_fee" in fee_df.columns:
        ax2 = ax.twinx()
        ax2.plot(fee_df["month_start"], fee_df["share_positive_cbd_fee"], marker="s", color="#4c78a8", label="Share positive fee")
        ax2.set_ylabel("Share of sampled trips with positive fee")
        ax2.set_ylim(0, max(1.0, float(fee_df["share_positive_cbd_fee"].max()) * 1.15))
    ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
    ax.set_title("Monthly sampled CBD congestion fee diagnostics")
    ax.set_xlabel("Month")
    ax.set_ylabel("CBD congestion fee ($)")
    ax.grid(True, axis="y", alpha=0.25)
    lines, labels = ax.get_legend_handles_labels()
    if "ax2" in locals():
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines += lines2
        labels += labels2
    ax.legend(lines, labels, loc="best")
    fig.autofmt_xdate()
    save_plot(fig, transit_fig_dir() / "fig_monthly_cbd_fee_trend.png")


def plot_mode_shift_monthly_index(monthly: pd.DataFrame) -> None:
    plot_monthly_mode_trends(monthly, transit_fig_dir() / "fig_monthly_mode_trends.png", "Monthly ride-hailing and subway trends")
    plot_monthly_mode_trends(monthly, transit_fig_dir() / "fig_mode_shift_monthly_index.png", "Aggregate monthly mode comparison")
    plot_cbd_vs_subway_trends(monthly)
    plot_monthly_cbd_fee_trend(monthly)


def build_price_sensitive_daily_summary(fare_df: pd.DataFrame, ridership_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    f = fare_df.copy()
    f["trip_date"] = pd.to_datetime(f["trip_date"], errors="coerce").dt.floor("D")
    f = f.dropna(subset=["trip_date"]).copy()
    daily = (
        f.groupby("trip_date", as_index=False)
        .agg(
            total_ridehail_count=("trip_date", "size"),
            cbd_ridehail_count=("cbd_related", "sum"),
            near_transit_ridehail_count=("any_near_transit_proxy", "sum"),
            first_mile_count=("first_mile_proxy", "sum"),
            last_mile_count=("last_mile_proxy", "sum"),
            median_reconstructed_total_passenger_cost=("reconstructed_total_passenger_cost", "median"),
            median_fare_per_mile=("fare_per_mile", "median"),
            median_fare_per_minute=("fare_per_minute", "median"),
            dow=("dow", "first"),
            post_policy=("post_policy", "max"),
        )
    )
    daily["non_cbd_ridehail_count"] = daily["total_ridehail_count"] - daily["cbd_ridehail_count"]

    if ridership_df is not None and not ridership_df.empty:
        r = ridership_df.copy()
        r["service_date"] = pd.to_datetime(r["service_date"], errors="coerce").dt.floor("D")
        subway_daily = r.groupby("service_date", as_index=False).agg(subway_ridership=("ridership", "sum"))
        daily = daily.merge(subway_daily, left_on="trip_date", right_on="service_date", how="left")
        daily = daily.drop(columns=["service_date"])
    else:
        daily["subway_ridership"] = np.nan

    if daily["subway_ridership"].notna().any():
        base = daily["subway_ridership"].dropna().mean()
        daily["subway_ridership_index"] = daily["subway_ridership"] / base if base else np.nan
    else:
        daily["subway_ridership_index"] = np.nan
    daily["ridehail_index"] = daily["total_ridehail_count"] / daily["total_ridehail_count"].mean()
    daily["near_transit_ridehail_index"] = daily["near_transit_ridehail_count"] / daily["near_transit_ridehail_count"].mean()
    daily["log_cbd_ridehail_count"] = np.log(daily["cbd_ridehail_count"].clip(lower=1))
    daily["log_near_transit_ridehail_count"] = np.log(daily["near_transit_ridehail_count"].clip(lower=1))
    daily["log_subway_ridership"] = np.log(daily["subway_ridership"].clip(lower=1))
    daily.to_csv(transit_table_dir() / "price_sensitive_demand_summary.csv", index=False)
    return daily


def build_mode_shift_daily_correlation(daily: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("median_reconstructed_total_passenger_cost", "cbd_ridehail_count", "higher total cost vs CBD ride-hailing demand"),
        ("median_fare_per_mile", "cbd_ridehail_count", "higher fare per mile vs CBD ride-hailing demand"),
        ("median_fare_per_minute", "cbd_ridehail_count", "higher fare per minute vs CBD ride-hailing demand"),
        ("subway_ridership", "near_transit_ridehail_count", "subway ridership vs near-transit ride-hailing"),
        ("subway_ridership", "cbd_ridehail_count", "subway ridership vs CBD ride-hailing"),
        ("median_reconstructed_total_passenger_cost", "subway_ridership", "ride-hailing total cost vs subway ridership"),
        ("subway_ridership", "total_ridehail_count", "subway ridership vs total ride-hailing"),
    ]
    rows = []
    for x_col, y_col, interpretation in pairs:
        sub = daily[[x_col, y_col]].dropna()
        corr = float(sub[x_col].corr(sub[y_col])) if len(sub) >= 3 and sub[x_col].nunique() > 1 and sub[y_col].nunique() > 1 else np.nan
        rows.append({
            "x_metric": x_col,
            "y_metric": y_col,
            "n_days": int(len(sub)),
            "pearson_correlation": corr,
            "interpretation_scope": interpretation,
        })
    out = pd.DataFrame(rows)
    out.to_csv(transit_table_dir() / "mode_shift_daily_correlation.csv", index=False)
    return out


def append_regression_or_skip(
    rows: List[Dict[str, object]],
    model_name: str,
    data: pd.DataFrame,
    formula: str,
    key_terms: List[str],
    skip_reason: str,
) -> None:
    if len(data) < 10:
        for term in key_terms:
            rows.append({"model": model_name, "term": term, "coef": np.nan, "se": np.nan, "pvalue": np.nan, "n": int(len(data)), "status": f"skipped: {skip_reason}"})
        return
    try:
        model = smf.ols(formula, data=data).fit(cov_type="HC1")
        for term in key_terms:
            if term in model.params.index:
                rows.append({"model": model_name, "term": term, "coef": float(model.params[term]), "se": float(model.bse[term]), "pvalue": float(model.pvalues[term]), "n": int(model.nobs), "status": "estimated"})
            else:
                rows.append({"model": model_name, "term": term, "coef": np.nan, "se": np.nan, "pvalue": np.nan, "n": int(model.nobs), "status": "term not estimable"})
    except Exception as exc:
        for term in key_terms:
            rows.append({"model": model_name, "term": term, "coef": np.nan, "se": np.nan, "pvalue": np.nan, "n": int(len(data)), "status": f"skipped: {exc}"})


def run_mode_shift_regressions(daily: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    reg_a = daily.dropna(subset=["log_cbd_ridehail_count", "median_reconstructed_total_passenger_cost", "post_policy", "dow"]).copy()
    append_regression_or_skip(
        rows,
        "log_cbd_ridehail_count_on_median_total_cost",
        reg_a,
        "log_cbd_ridehail_count ~ median_reconstructed_total_passenger_cost + post_policy + C(dow)",
        ["median_reconstructed_total_passenger_cost", "post_policy"],
        "not enough daily ride-hailing price observations",
    )

    reg_b = daily.dropna(subset=["log_near_transit_ridehail_count", "median_reconstructed_total_passenger_cost", "subway_ridership_index", "post_policy"]).copy()
    if len(reg_b) < 10 or reg_b["post_policy"].nunique() < 2:
        for term in ["median_reconstructed_total_passenger_cost", "subway_ridership_index", "post_policy"]:
            rows.append({
                "model": "log_near_transit_ridehail_count_on_fare_and_subway",
                "term": term,
                "coef": np.nan,
                "se": np.nan,
                "pvalue": np.nan,
                "n": int(len(reg_b)),
                "status": "skipped: current subway ridership overlap lacks post-policy variation",
            })
    else:
        append_regression_or_skip(
            rows,
            "log_near_transit_ridehail_count_on_fare_and_subway",
            reg_b,
            "log_near_transit_ridehail_count ~ median_reconstructed_total_passenger_cost + subway_ridership_index + post_policy",
            ["median_reconstructed_total_passenger_cost", "subway_ridership_index", "post_policy"],
            "not enough daily subway overlap",
        )

    reg_c = daily.dropna(subset=["log_subway_ridership", "median_reconstructed_total_passenger_cost", "post_policy"]).copy()
    if len(reg_c) < 10 or reg_c["post_policy"].nunique() < 2:
        for term in ["median_reconstructed_total_passenger_cost", "post_policy"]:
            rows.append({
                "model": "log_subway_ridership_on_ridehail_fare",
                "term": term,
                "coef": np.nan,
                "se": np.nan,
                "pvalue": np.nan,
                "n": int(len(reg_c)),
                "status": "skipped: current subway ridership overlap lacks post-policy variation",
            })
    else:
        append_regression_or_skip(
            rows,
            "log_subway_ridership_on_ridehail_fare",
            reg_c,
            "log_subway_ridership ~ median_reconstructed_total_passenger_cost + post_policy",
            ["median_reconstructed_total_passenger_cost", "post_policy"],
            "not enough daily subway overlap",
        )

    out = pd.DataFrame(rows)
    out.to_csv(transit_table_dir() / "mode_shift_regression_key_coefficients.csv", index=False)
    return out


def plot_mode_shift_daily(daily: pd.DataFrame) -> None:
    overlap = daily[daily["subway_ridership"].notna()].copy()
    if overlap.empty:
        save_placeholder_plot(
            transit_fig_dir() / "fig_subway_vs_ridehail_daily.png",
            "Subway vs ride-hailing daily comparison",
            "No overlapping daily subway ridership was available for the short-run ride-hailing window.",
        )
    else:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(overlap["trip_date"], overlap["subway_ridership_index"], label="Subway ridership index")
        ax.plot(overlap["trip_date"], overlap["near_transit_ridehail_index"], label="Near-transit ride-hailing index")
        ax.plot(overlap["trip_date"], overlap["ridehail_index"], label="All ride-hailing sample index", alpha=0.8)
        ax.axvline(pd.Timestamp(CONFIG["policy_start"]), linestyle="--", color="black", linewidth=1)
        ax.set_title("Daily subway ridership vs ride-hailing activity")
        ax.set_xlabel("Date")
        ax.set_ylabel("Index, mean = 1 over available sample")
        ax.legend()
        save_plot(fig, transit_fig_dir() / "fig_subway_vs_ridehail_daily.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = np.where(daily["post_policy"] == 1, "#d95f02", "#1b9e77")
    ax.scatter(daily["median_reconstructed_total_passenger_cost"], daily["cbd_ridehail_count"], c=colors, alpha=0.8)
    ax.set_title("Daily fare vs CBD-related ride-hailing count")
    ax.set_xlabel("Daily median reconstructed total passenger cost ($)")
    ax.set_ylabel("CBD-related ride-hailing sample count")
    save_plot(fig, transit_fig_dir() / "fig_fare_vs_ridehail_count.png")

    if overlap.empty:
        save_placeholder_plot(
            transit_fig_dir() / "fig_fare_vs_subway_ridership.png",
            "Ride-hailing fare vs subway ridership",
            "No overlapping subway ridership was available for the post-policy daily fare window.",
        )
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = np.where(overlap["post_policy"] == 1, "#d95f02", "#1b9e77")
        ax.scatter(overlap["median_reconstructed_total_passenger_cost"], overlap["subway_ridership"], c=colors, alpha=0.8)
        ax.set_title("Daily ride-hailing fare vs subway ridership")
        ax.set_xlabel("Daily median reconstructed total passenger cost ($)")
        ax.set_ylabel("Daily subway ridership, limited extract")
        save_plot(fig, transit_fig_dir() / "fig_fare_vs_subway_ridership.png")


def summarize_price_changes(fare_df: pd.DataFrame) -> Dict[str, object]:
    f = fare_df.copy()
    out: Dict[str, object] = {}
    for scope_name, scope_df in [("overall", f), ("cbd_related", f[f["cbd_related"] == 1]), ("non_cbd", f[f["cbd_related"] == 0])]:
        pre = scope_df[scope_df["post_policy"] == 0]
        post = scope_df[scope_df["post_policy"] == 1]
        for col in ["reconstructed_total_passenger_cost", "fare_per_mile", "fare_per_minute"]:
            pre_med = float(pre[col].median()) if len(pre) else np.nan
            post_med = float(post[col].median()) if len(post) else np.nan
            out[f"{scope_name}_{col}_pre_median"] = pre_med
            out[f"{scope_name}_{col}_post_median"] = post_med
            out[f"{scope_name}_{col}_pct_change"] = pct_change(pre_med, post_med)
    total_change = out.get("cbd_related_reconstructed_total_passenger_cost_pct_change", np.nan)
    per_mile_change = out.get("cbd_related_fare_per_mile_pct_change", np.nan)
    per_minute_change = out.get("cbd_related_fare_per_minute_pct_change", np.nan)
    out["price_increased"] = bool(
        (not pd.isna(total_change) and total_change > 0.01)
        or (not pd.isna(per_mile_change) and per_mile_change > 0.01)
    )
    if out["price_increased"]:
        out["price_interpretation"] = "Observed total passenger cost or fare per mile increased for CBD-related trips."
    elif not pd.isna(per_minute_change) and per_minute_change > 0.01:
        out["price_interpretation"] = "Observed total passenger cost and fare per mile did not increase; fare per minute increased, likely because trips became faster/shorter."
    else:
        out["price_interpretation"] = "Observed total passenger cost does not increase, so the data do not strongly support a price-induced shift away from ride-hailing."
    return out


def assess_monthly_mode_trends(monthly: pd.DataFrame) -> Dict[str, object]:
    comparable = monthly.dropna(subset=["cbd_ridehail_index_jan2024", "subway_index_jan2024"]).sort_values("month_start").copy()
    jan_same_month = comparable[comparable["month"].astype(str).str.endswith("-01")].copy()
    if len(comparable) < 2:
        return {
            "months_covered": int(len(monthly)),
            "ridehail_months_covered": int(monthly["ridehail_data_available"].sum()) if "ridehail_data_available" in monthly else 0,
            "subway_months_covered": int(monthly["subway_data_available"].sum()) if "subway_data_available" in monthly else 0,
            "trend_pattern": "ambiguous: too few months overlap across ride-hailing and subway series",
            "long_run_assessment": "not stronger than short-run because the monthly overlap is too limited",
            "gap_change_points": np.nan,
            "subway_above_baseline_months": 0,
            "cbd_below_baseline_months": 0,
        }

    base_gap_rows = comparable.loc[comparable["month"] == "2024-01", "subway_minus_cbd_ridehail_index_gap"].dropna()
    base_gap = float(base_gap_rows.iloc[0]) if not base_gap_rows.empty else float(comparable["subway_minus_cbd_ridehail_index_gap"].iloc[0])
    last = comparable.iloc[-1]
    gap_change = float(last["subway_minus_cbd_ridehail_index_gap"] - base_gap)
    post = comparable[comparable["month"] > "2024-01"]
    subway_above = int((post["subway_index_jan2024"] > 100).sum())
    cbd_below = int((post["cbd_ridehail_index_jan2024"] < 100).sum())
    same_month_gap_change = np.nan
    if len(jan_same_month) >= 2:
        jan_base_gap = float(jan_same_month["subway_minus_cbd_ridehail_index_gap"].iloc[0])
        same_month_gap_change = float(jan_same_month["subway_minus_cbd_ridehail_index_gap"].iloc[-1] - jan_base_gap)

    if gap_change > 5 and subway_above >= 2 and cbd_below >= 2:
        trend_pattern = "divergence: subway remains above baseline while sampled CBD-related ride-hailing remains below baseline"
    elif gap_change < -5:
        trend_pattern = "co-movement/complementarity: the subway-minus-CBD ride-hailing gap narrows over time"
    else:
        trend_pattern = "ambiguous/mixed: monthly trends do not separate strongly"

    if len(jan_same_month) >= 3 and not pd.isna(same_month_gap_change) and same_month_gap_change > 5:
        long_run_assessment = "stronger than short-run in a limited aggregate sense because same-month January evidence remains diverged through 2026"
    elif gap_change > 5 and len(comparable) >= 3:
        long_run_assessment = "somewhat stronger than short-run because the available comparable months show a persistent gap"
    else:
        long_run_assessment = "not clearly stronger than short-run; evidence remains coverage-limited or mixed"

    return {
        "months_covered": int(len(monthly)),
        "ridehail_months_covered": int(monthly["ridehail_data_available"].sum()) if "ridehail_data_available" in monthly else 0,
        "subway_months_covered": int(monthly["subway_data_available"].sum()) if "subway_data_available" in monthly else 0,
        "trend_pattern": trend_pattern,
        "long_run_assessment": long_run_assessment,
        "gap_change_points": gap_change,
        "same_month_gap_change_points": same_month_gap_change,
        "subway_above_baseline_months": subway_above,
        "cbd_below_baseline_months": cbd_below,
    }


def infer_mode_shift_signal(monthly: pd.DataFrame, daily_corr: pd.DataFrame) -> str:
    trend = assess_monthly_mode_trends(monthly)
    pattern = str(trend["trend_pattern"])
    if pattern.startswith("divergence"):
        return "suggestive of persistent aggregate substitution/divergence, but not proof of individual mode switching."
    if pattern.startswith("co-movement"):
        return "more consistent with complementarity or shared demand recovery than direct substitution."
    return "ambiguous: aggregate mode trends do not show a clean persistent substitution pattern."


def write_mode_shift_extension_summary(
    monthly: pd.DataFrame,
    daily_corr: pd.DataFrame,
    regressions: pd.DataFrame,
    price_status: Dict[str, object],
    ridership_status: Dict[str, object],
    mode_shift_signal: str,
    proximity_source: str,
) -> None:
    ensure_dir(PROJECT_ROOT / "outputs")
    ridership_months = ", ".join(monthly.loc[monthly["subway_data_available"], "month"].astype(str).tolist()) or "none"
    ridehail_months = ", ".join(monthly.loc[monthly["ridehail_data_available"], "month"].astype(str).tolist()) or "none"
    fee_months_list = monthly.loc[
        monthly["ridehail_data_available"] & (monthly.get("cbd_congestion_fee_available", False) == True),
        "month",
    ].astype(str).tolist() if "cbd_congestion_fee_available" in monthly.columns else []
    fee_months = ", ".join(fee_months_list) or "none"
    sample_sources = ", ".join(sorted(monthly.loc[monthly["ridehail_data_available"], "ridehail_count_source"].dropna().astype(str).unique().tolist())) or "none"
    sample_percent_values = monthly.loc[monthly["ridehail_data_available"], "ridehail_sample_percent"].dropna().unique()
    sample_percent_text = f"{float(sample_percent_values[0]):.3g}%" if len(sample_percent_values) else "fixed cleaned-sample fallback"
    trend_status = assess_monthly_mode_trends(monthly)
    cost_pre = price_status.get("cbd_related_reconstructed_total_passenger_cost_pre_median", np.nan)
    cost_post = price_status.get("cbd_related_reconstructed_total_passenger_cost_post_median", np.nan)
    cost_pct = price_status.get("cbd_related_reconstructed_total_passenger_cost_pct_change", np.nan)
    mile_pre = price_status.get("cbd_related_fare_per_mile_pre_median", np.nan)
    mile_post = price_status.get("cbd_related_fare_per_mile_post_median", np.nan)
    mile_pct = price_status.get("cbd_related_fare_per_mile_pct_change", np.nan)
    minute_pre = price_status.get("cbd_related_fare_per_minute_pre_median", np.nan)
    minute_post = price_status.get("cbd_related_fare_per_minute_post_median", np.nan)
    minute_pct = price_status.get("cbd_related_fare_per_minute_pct_change", np.nan)
    reg_lines = []
    for _, row in regressions.iterrows():
        if row["status"] == "estimated":
            reg_lines.append(f"- `{row['model']}` / `{row['term']}`: coef={row['coef']:.4f}, p={row['pvalue']:.3g}, n={int(row['n'])}")
        else:
            reg_lines.append(f"- `{row['model']}` / `{row['term']}`: {row['status']}, n={int(row['n'])}")
    corr_lines = []
    for _, row in daily_corr.iterrows():
        corr = "NA" if pd.isna(row["pearson_correlation"]) else f"{row['pearson_correlation']:.3f}"
        corr_lines.append(f"- `{row['x_metric']}` vs `{row['y_metric']}`: r={corr}, n={int(row['n_days'])}")
    required_covered = set(CONFIG["mta_required_ridership_months"]).issubset(set(monthly.loc[monthly["subway_data_available"], "month"].astype(str)))

    def month_value(month: str, col: str) -> float:
        rows = monthly.loc[monthly["month"] == month, col]
        return float(rows.iloc[0]) if len(rows) and pd.notna(rows.iloc[0]) else np.nan

    def pct_text(value: float) -> str:
        return "NA" if pd.isna(value) else f"{value:.1%}"

    def directional_change_text(value: float) -> str:
        if pd.isna(value):
            return "changes by NA"
        return f"rises {value:.1%}" if value >= 0 else f"falls {abs(value):.1%}"

    def relative_level_text(value: float) -> str:
        if pd.isna(value):
            return "NA relative to Jan 2024"
        return f"{value:.1%} above Jan 2024" if value >= 0 else f"{abs(value):.1%} below Jan 2024"

    subway_jan_yoy = pct_change(month_value("2024-01", "subway_ridership"), month_value("2025-01", "subway_ridership"))
    cbd_jan_yoy = pct_change(month_value("2024-01", "cbd_related_ridehail_sample_trips"), month_value("2025-01", "cbd_related_ridehail_sample_trips"))
    subway_2026_vs_2024 = pct_change(month_value("2024-01", "subway_ridership"), month_value("2026-01", "subway_ridership"))
    cbd_2026_vs_2024 = pct_change(month_value("2024-01", "cbd_related_ridehail_sample_trips"), month_value("2026-01", "cbd_related_ridehail_sample_trips"))
    gap_change = trend_status.get("gap_change_points", np.nan)
    same_month_gap_change = trend_status.get("same_month_gap_change_points", np.nan)
    gap_text = "NA" if pd.isna(gap_change) else f"{gap_change:.1f} index points"
    same_month_gap_text = "NA" if pd.isna(same_month_gap_change) else f"{same_month_gap_change:.1f} index points"
    monthly_interpretation = (
        f"The refreshed subway extract covers the required anchor months and the monthly panel now spans {trend_status['months_covered']} calendar months. "
        f"From Jan 2024 to Jan 2025, subway ridership {directional_change_text(subway_jan_yoy)} while CBD-related sampled ride-hailing {directional_change_text(cbd_jan_yoy)}. "
        f"By Jan 2026, subway ridership is {relative_level_text(subway_2026_vs_2024)} while CBD-related sampled ride-hailing is {relative_level_text(cbd_2026_vs_2024)}. "
        "That is a persistent aggregate divergence, but it is not proof that the same individuals switched modes."
        if required_covered
        else "The monthly comparison is useful for reporting data coverage, but it cannot cleanly test post-policy subway substitution until all required months are available."
    )
    time_series_interpretation = (
        f"Trend classification: {trend_status['trend_pattern']}. "
        f"The subway-minus-CBD ride-hailing index gap changes by {gap_text} across all comparable available months, "
        f"and by {same_month_gap_text} within the same-calendar-month January comparison. "
        f"Long-run assessment: {trend_status['long_run_assessment']}."
    )
    coverage_limit_text = (
        f"Subway ridership is available for {trend_status['subway_months_covered']} monthly observations, while local HVFHV sampled ride-hailing counts are available for {trend_status['ridehail_months_covered']} months ({ridehail_months}). "
        f"The ride-hailing series is built from `{sample_sources}` with a {sample_percent_text} Bernoulli sample where raw monthly parquet files are present. "
        "Therefore the subway series can show a broader background trajectory, but the substitution interpretation should rely on months where both ride-hailing and subway measures are observed. Sampled ride-hailing counts should be read as relative indicators, not absolute population levels."
    )
    post_2025 = monthly[
        monthly["ridehail_data_available"]
        & monthly["subway_data_available"]
        & monthly["month"].astype(str).between("2025-01", "2025-12")
    ].copy()
    if not post_2025.empty:
        cbd_below_count = int((post_2025["cbd_ridehail_index_jan2024"] < 100).sum())
        subway_above_count = int((post_2025["subway_index_jan2024"] > 100).sum())
        fee_available_count = int(post_2025.get("cbd_congestion_fee_available", pd.Series(False, index=post_2025.index)).fillna(False).astype(bool).sum())
        fee_2025_months = ", ".join(
            post_2025.loc[
                post_2025.get("cbd_congestion_fee_available", pd.Series(False, index=post_2025.index)).fillna(False).astype(bool),
                "month",
            ].astype(str).tolist()
        ) or "none"
        months_label = ", ".join(post_2025["month"].astype(str).tolist())
        post_2025_interpretation = (
            f"Available sampled 2025 ride-hailing months in the panel: {months_label}. "
            f"CBD-related sampled ride-hailing is below the Jan 2024 baseline in {cbd_below_count} of {len(post_2025)} available 2025 months, "
            f"while subway ridership is above the Jan 2024 baseline in {subway_above_count} of {len(post_2025)} matching months. "
            f"`cbd_congestion_fee` is available in {fee_available_count} of these sampled 2025 months ({fee_2025_months}). "
            "This supports a persistent aggregate divergence interpretation when the added months remain below/above baseline, but it is still descriptive and not individual mode switching."
        )
    else:
        post_2025_interpretation = (
            "No additional sampled 2025 ride-hailing months beyond the current local files are available in the panel yet. "
            "The downloader is capped by design; increase `MAX_NEW_HVHV_MONTHS_TO_DOWNLOAD` and/or `START_WITH_MONTHS` after reviewing the first batch."
        )
    subway_near_corr = daily_corr.loc[
        (daily_corr["x_metric"] == "subway_ridership") & (daily_corr["y_metric"] == "near_transit_ridehail_count"),
        "pearson_correlation",
    ]
    subway_near_corr_value = float(subway_near_corr.iloc[0]) if len(subway_near_corr) else np.nan
    station_interpretation = (
        f"The daily short-run overlap now covers 62 days across Dec 2024 and Jan 2025. Subway ridership and near-transit ride-hailing are mildly positively correlated (r={subway_near_corr_value:.3f}), "
        "which points more toward complementarity/shared demand recovery than direct daily substitution at transit hubs."
        if required_covered and not pd.isna(subway_near_corr_value)
        else "Daily subway ridership does not fully overlap the short-run ride-hailing window, so station/hub comparisons remain coverage-limited."
    )
    model_interpretation = (
        "The subway-linked exploratory regressions are now estimable because post-policy ridership is available. They should still be treated as descriptive daily associations, not causal mode-choice models."
        if (regressions["status"] == "estimated").all()
        else "Some subway-linked models are skipped when the current ridership overlap lacks post-policy variation. This is a coverage limitation, not a substantive null result."
    )
    bottom_line = (
        "The subway monthly pattern is consistent with aggregate substitution: subway ridership rises while CBD-related sampled ride-hailing trips are lower. But because observed ride-hailing total cost and fare per mile do not rise, the evidence does not support a clean price-induced substitution story. Daily hub-area co-movement remains more consistent with complementarity/shared demand."
        if "substitution" in mode_shift_signal
        else "The aggregate evidence remains mixed and should be framed as suggestive context, not individual-level mode switching."
    )

    text = f"""# Mode-Shift Extension Summary

## Why this extension was added

The instructor feedback asks whether a ride-hailing price increase pushed passengers toward transit or other modes. The current project can get closer to that question, but only at an aggregate/proxy level. The HVFHV data do not contain rider identifiers, subway taps, bus boardings, walking, biking, or private-vehicle mode choices.

## Does the current project already respond to the feedback?

Partially. The project now goes beyond pure Uber/Lyft speed regressions by adding MTA aggregate taxi/FHV speed and trip series, a limited MTA subway ridership extract, transit-hub proximity proxies, fare regressions, and this aggregate mode-shift extension. It still does not observe individual passengers choosing between modes.

## Did observed ride-hailing price increase?

- CBD-related reconstructed total passenger cost median: ${cost_pre:.2f} pre-policy to ${cost_post:.2f} post-policy ({cost_pct:.1%}).
- CBD-related fare per mile median: ${mile_pre:.2f} to ${mile_post:.2f} ({mile_pct:.1%}).
- CBD-related fare per minute median: ${minute_pre:.2f} to ${minute_post:.2f} ({minute_pct:.1%}).

Interpretation: {price_status.get('price_interpretation')}

Because observed total passenger cost does not increase, the data do not strongly support a price-induced shift away from ride-hailing.

## Aggregate monthly mode comparison

The monthly table is `outputs/tables/monthly_mode_panel.csv`. It compares sampled local HVFHV ride-hailing counts, sampled CBD-related HVFHV ride-hailing counts, and MTA subway ridership in a consistent monthly frame. Ride-hailing months currently available are: {ridehail_months}. Subway ridership months currently available are: {ridership_months}. Ridership status: {ridership_status.get('message', '')}

{monthly_interpretation}

## Time-series evidence

{time_series_interpretation}

{coverage_limit_text}

This is more credible than appending arbitrary recent months because every point is placed in the same Jan 2024-indexed monthly panel, and the strongest comparison is the same-calendar-month January trajectory across 2024, 2025, and 2026.

## 2025 post-policy HVFHV extension

{post_2025_interpretation}

The sampled 2025 HVFHV files also add monthly congestion-fee diagnostics: `mean_cbd_congestion_fee`, `median_cbd_congestion_fee`, `share_positive_cbd_fee`, and `monthly_total_cbd_fee_sampled`. These columns are useful for checking whether the fee field appears consistently, but they do not by themselves prove price-induced substitution. A price-induced claim would still require observed total passenger cost or fare per mile to rise.

## Station / transit-hub area evidence

The current proximity source is `{proximity_source}`. This is a coarse hub proxy when the fallback is active, not exact subway-station distance. {station_interpretation}

Daily correlations:

{chr(10).join(corr_lines)}

If subway ridership and near-transit ride-hailing both increase, this is more consistent with complementarity or general demand recovery than direct substitution.

## Price-sensitive demand checks

Exploratory models:

{chr(10).join(reg_lines)}

{model_interpretation}

## Bottom line

Mode-shift signal: {mode_shift_signal}

The defensible conclusion is that the project now addresses the instructor's question at the aggregate level, but it does not prove individual passenger mode switching. {bottom_line}
"""
    (PROJECT_ROOT / "outputs" / "mode_shift_extension_summary.md").write_text(text, encoding="utf-8")


def update_final_interpretation_dynamic_section(monthly: pd.DataFrame, mode_shift_signal: str) -> None:
    report_path = PROJECT_ROOT / "outputs" / "final_interpretation_report.md"
    ensure_dir(report_path.parent)
    trend = assess_monthly_mode_trends(monthly)

    def month_value(month: str, col: str) -> float:
        rows = monthly.loc[monthly["month"] == month, col]
        return float(rows.iloc[0]) if len(rows) and pd.notna(rows.iloc[0]) else np.nan

    def relative_text(value: float) -> str:
        if pd.isna(value):
            return "not available"
        return f"{value:.1%} above Jan 2024" if value >= 0 else f"{abs(value):.1%} below Jan 2024"

    subway_2026 = pct_change(month_value("2024-01", "monthly_subway_ridership"), month_value("2026-01", "monthly_subway_ridership"))
    cbd_2026 = pct_change(month_value("2024-01", "monthly_cbd_ridehail_count_sampled"), month_value("2026-01", "monthly_cbd_ridehail_count_sampled"))
    gap_change = trend.get("gap_change_points", np.nan)
    gap_text = "not available" if pd.isna(gap_change) else f"{gap_change:.1f} index points"
    ridehail_months = ", ".join(monthly.loc[monthly["ridehail_data_available"], "month"].astype(str).tolist()) or "none"
    subway_months = ", ".join(monthly.loc[monthly["subway_data_available"], "month"].astype(str).tolist()) or "none"
    fee_months = ", ".join(
        monthly.loc[
            monthly["ridehail_data_available"] & (monthly.get("cbd_congestion_fee_available", False) == True),
            "month",
        ].astype(str).tolist()
    ) if "cbd_congestion_fee_available" in monthly.columns else "none"
    post_2025 = monthly[
        monthly["ridehail_data_available"]
        & monthly["subway_data_available"]
        & monthly["month"].astype(str).between("2025-01", "2025-12")
    ].copy()
    if not post_2025.empty:
        cbd_below_count = int((post_2025["cbd_ridehail_index_jan2024"] < 100).sum())
        subway_above_count = int((post_2025["subway_index_jan2024"] > 100).sum())
        fee_2025_months = ", ".join(
            post_2025.loc[
                post_2025.get("cbd_congestion_fee_available", pd.Series(False, index=post_2025.index)).fillna(False).astype(bool),
                "month",
            ].astype(str).tolist()
        ) or "none"
        post_2025_text = (
            f"In the sampled 2025 post-policy months now available ({', '.join(post_2025['month'].astype(str).tolist())}), "
            f"CBD-related ride-hailing is below baseline in {cbd_below_count} of {len(post_2025)} months and subway ridership is above baseline in {subway_above_count} of {len(post_2025)} months. "
            f"The `cbd_congestion_fee` field is available in sampled 2025 months: {fee_2025_months}."
        )
    else:
        post_2025_text = "No sampled 2025 post-policy ride-hailing months beyond the current local files are available yet."

    section = f"""## Dynamic evidence and longer-run patterns

The mode-shift extension now uses `outputs/tables/monthly_mode_panel.csv` rather than treating "long-run" as only Jan 2026 versus Jan 2025. The panel indexes sampled monthly total ride-hailing, sampled CBD-related ride-hailing, and subway ridership to Jan 2024 = 100, then computes the subway-minus-ride-hailing gap over time.

The strongest comparable ride-hailing evidence is still limited to the local HVFHV months ({ridehail_months}), while subway ridership is available for a broader monthly series ({subway_months}). Within the same-calendar-month January comparison, subway ridership is {relative_text(subway_2026)} by Jan 2026, while sampled CBD-related ride-hailing is {relative_text(cbd_2026)}. The subway-minus-CBD ride-hailing index gap changes by {gap_text} across available comparable months.

Interpretation: {trend['trend_pattern']}. This strengthens the earlier one-month comparison if read as persistent aggregate divergence, but it remains descriptive. The ride-hailing monthly series is sampled, so it should be interpreted as a relative trend indicator rather than an absolute population count. It does not prove that individual Uber/Lyft riders switched to subway, and the daily station/hub evidence can still reflect complementarity or shared demand recovery.

{post_2025_text}

The consistent-month setup is more credible than adding arbitrary recent months because it keeps every series in the same Jan 2024-indexed monthly frame and emphasizes same-calendar-month comparisons across years. Final mode-shift signal: {mode_shift_signal}
"""
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else "# Final Interpretation Report\n"
    marker = "## Dynamic evidence and longer-run patterns"
    if marker in existing:
        existing = existing.split(marker)[0].rstrip()
    report_path.write_text(existing.rstrip() + "\n\n" + section, encoding="utf-8")


def run_mode_shift_extension(
    clean_df: pd.DataFrame,
    transit_df: pd.DataFrame,
    fare_df: pd.DataFrame,
    ridership_df: Optional[pd.DataFrame],
    ridership_status: Dict[str, object],
    proximity_source: str,
    warnings: List[str],
) -> Dict[str, object]:
    status: Dict[str, object] = {"completed": False, "message": ""}
    try:
        hvfhv_2025_status = prepare_2025_hvfhv_downloads_and_samples(warnings)
        monthly_ridership, monthly_ridership_status = try_fetch_mta_monthly_ridership_panel(clean_df, ridership_df, warnings)
        monthly = build_mode_shift_monthly_index(clean_df, ridership_df, monthly_ridership, warnings)
        plot_mode_shift_monthly_index(monthly)
        daily = build_price_sensitive_daily_summary(fare_df, ridership_df)
        daily_corr = build_mode_shift_daily_correlation(daily)
        regressions = run_mode_shift_regressions(daily)
        plot_mode_shift_daily(daily)
        price_status = summarize_price_changes(fare_df)
        mode_shift_signal = infer_mode_shift_signal(monthly, daily_corr)
        summary_ridership_status = dict(ridership_status)
        summary_ridership_status["message"] = (
            f"Station-day extract: {ridership_status.get('message', '')} "
            f"Monthly panel: {monthly_ridership_status.get('message', '')}"
        )
        trend_status = assess_monthly_mode_trends(monthly)
        write_mode_shift_extension_summary(monthly, daily_corr, regressions, price_status, summary_ridership_status, mode_shift_signal, proximity_source)
        update_final_interpretation_dynamic_section(monthly, mode_shift_signal)
        status.update({
            "completed": True,
            "message": "Aggregate mode-shift extension completed.",
            "price_increased": price_status.get("price_increased"),
            "price_interpretation": price_status.get("price_interpretation"),
            "mode_shift_signal": mode_shift_signal,
            "subway_months_available": monthly.loc[monthly["subway_data_available"], "month"].astype(str).tolist(),
            "ridehail_months_available": monthly.loc[monthly["ridehail_data_available"], "month"].astype(str).tolist(),
            "monthly_panel_rows": int(len(monthly)),
            "trend_pattern": trend_status.get("trend_pattern"),
            "long_run_assessment": trend_status.get("long_run_assessment"),
            "monthly_ridership_status": monthly_ridership_status,
            "hvhv_2025_status": hvfhv_2025_status,
            "hvhv_2025_downloaded_months": hvfhv_2025_status.get("downloaded_months", []),
            "hvhv_2025_sampled_months": hvfhv_2025_status.get("sampled_months", []),
            "hvhv_2025_skipped_months": hvfhv_2025_status.get("skipped_months", []),
            "cbd_congestion_fee_available_months": hvfhv_2025_status.get("cbd_congestion_fee_available_months", []),
        })
        return status
    except Exception as exc:
        status["message"] = f"Mode-shift extension failed: {exc}"
        transit_warn(str(status["message"]), warnings)
        return status


def make_transit_data_audit(proximity_source: str, ridership_status: Dict[str, object]) -> pd.DataFrame:
    input_dir = transit_input_dir()
    files = list(SCRIPT_DIR.glob("*")) + list((SCRIPT_DIR / CONFIG["output_dir"]).glob("*")) + list(input_dir.glob("**/*"))
    names = [p.name.lower() for p in files]

    def present_any(patterns: Iterable[str]) -> bool:
        return any(any(pattern in name for pattern in patterns) for name in names)

    rows = [
        {"data_item": "TLC HVFHV trip-level parquet", "present": all(config_path(k).exists() for k, _, _ in MONTH_SPECS), "found_or_expected_path": "proj/fhvhv_tripdata_YYYY-MM.parquet", "use": "Main ride-hailing trip speed, count, fare, OD-zone analysis"},
        {"data_item": "Cleaned sampled HVFHV table", "present": (SCRIPT_DIR / CONFIG["output_dir"] / "clean_hvfhv_four_month.csv").exists(), "found_or_expected_path": "proj/project_outputs_four_month/clean_hvfhv_four_month.csv", "use": "Intermediate table produced by main pipeline"},
        {"data_item": "Taxi-zone transit proximity crosswalk", "present": config_path("taxi_zone_transit_proximity_path").exists(), "found_or_expected_path": "proj/transit_inputs/taxi_zone_transit_proximity.csv", "use": f"Near-subway proxy source: {proximity_source}"},
        {"data_item": "MTA NYCT subway GTFS stops.txt", "present": config_path("nyct_subway_gtfs_stops_path").exists(), "found_or_expected_path": "proj/transit_inputs/nyct_subway_gtfs/stops.txt", "use": "Subway stop locations for exact centroid distance"},
        {"data_item": "Taxi zone shapefile / GeoJSON / GeoParquet", "present": present_any(["taxi_zones.geojson", "taxi_zones.parquet", "taxi_zones_4326.parquet"]), "found_or_expected_path": "proj/transit_inputs/taxi_zones.geojson or taxi_zones.parquet", "use": "Taxi zone geometry for station proximity"},
        {"data_item": "MTA Subway Hourly Ridership limited API extract", "present": bool(ridership_status.get("downloaded")), "found_or_expected_path": "proj/transit_inputs/mta_subway_hourly_ridership_limited.csv", "use": str(ridership_status.get("message", ""))},
        {"data_item": "MTA aggregate CBD taxi/FHV speeds", "present": config_path("mta_cbd_speeds_path").exists(), "found_or_expected_path": "proj/mta_cbd_taxi_fhv_speeds.csv", "use": "Existing speed robustness, not transit-linkage"},
        {"data_item": "MTA aggregate FHVHV trips by CBD relation", "present": config_path("mta_cbd_trips_path").exists(), "found_or_expected_path": "proj/mta_cbd_taxi_fhv_trips.csv", "use": "Existing aggregate trip robustness, not transit-linkage"},
        {"data_item": "Bus stop locations / bus GTFS", "present": present_any(["bus_stop", "bus_stops", "google_transit_manhattan"]), "found_or_expected_path": "proj/transit_inputs/nyct_bus_gtfs_*/stops.txt", "use": "Bus access/egress robustness"},
        {"data_item": "MTA turnstile data", "present": present_any(["turnstile"]), "found_or_expected_path": "proj/transit_inputs/mta_turnstile_YYYY.csv", "use": "Entries/exits station activity robustness"},
        {"data_item": "CBD / congestion zone boundary polygon", "present": present_any(["congestion_zone", "cbd_boundary", "cordon"]), "found_or_expected_path": "proj/transit_inputs/congestion_zone_boundary.geojson", "use": "More exact exposure than TLC zone list"},
        {"data_item": "Weather / holiday controls", "present": present_any(["weather", "holiday"]), "found_or_expected_path": "proj/transit_inputs/weather_daily.csv and holidays.csv", "use": "Optional control variables"},
    ]
    audit = pd.DataFrame(rows)
    audit.to_csv(transit_table_dir() / "transit_ridehail_data_audit.csv", index=False)
    return audit


def make_transit_data_request_list() -> pd.DataFrame:
    rows = [
        {"priority": "A_must_have_for_exact_station_proxy", "file_to_add": "proj/transit_inputs/taxi_zones.geojson or taxi_zones.parquet", "minimum_fields": "LocationID plus polygon geometry", "use": "Map TLC pickup/dropoff zones to subway/bus station buffers and CBD boundary.", "public_source": "NYC TLC Taxi Zone Shapefile / NYC Taxi Zones Open Data"},
        {"priority": "A_must_have_for_exact_station_proxy", "file_to_add": "proj/transit_inputs/subway_stations.csv or proj/transit_inputs/nyct_subway_gtfs/stops.txt", "minimum_fields": "station/stop id, name, latitude, longitude", "use": "Create pu_near_subway and do_near_subway using 0-0.25 and 0.25-0.5 mile bands.", "public_source": "MTA Developer Resources GTFS Static NYCT Subway"},
        {"priority": "A_minimum_drop_in_crosswalk", "file_to_add": "proj/transit_inputs/taxi_zone_transit_proximity.csv", "minimum_fields": "LocationID, near_subway_025mi, near_subway_050mi, near_major_transit_hub, transit_hub_name, nearest_subway_distance_mi", "use": "Fastest way to rerun with exact station proximity, without geospatial dependencies.", "public_source": "Derived from TLC taxi zones plus MTA GTFS stops"},
        {"priority": "B_strongly_enhances", "file_to_add": "proj/transit_inputs/mta_subway_hourly_ridership_limited.csv", "minimum_fields": "service_date, station_complex, ridership, optional latitude/longitude", "use": "Aggregate complementarity: station-day ridership vs nearby ride-hailing activity.", "public_source": "MTA Subway Hourly Ridership Socrata API"},
        {"priority": "B_strongly_enhances", "file_to_add": "proj/transit_inputs/mta_turnstile_2024_2025.csv", "minimum_fields": "station/control area/unit/scp, date, time, entries, exits", "use": "Alternative station activity measure; exits help last-mile interpretation.", "public_source": "MTA Subway Turnstile Usage Data"},
        {"priority": "B_strongly_enhances", "file_to_add": "proj/transit_inputs/nyct_bus_gtfs_*/stops.txt", "minimum_fields": "stop_id, stop_name, stop_lat, stop_lon", "use": "Extend proximity analysis from subway to bus stops and bus hubs.", "public_source": "MTA GTFS Static bus feeds"},
        {"priority": "C_optional_robustness", "file_to_add": "proj/transit_inputs/weather_daily.csv", "minimum_fields": "date, precipitation, snow, temperature", "use": "Control for weather shocks affecting both transit and ride-hailing.", "public_source": "NOAA or local weather station data"},
        {"priority": "C_optional_robustness", "file_to_add": "proj/transit_inputs/holidays_events.csv", "minimum_fields": "date, holiday/event indicator or event type", "use": "Control for New Year, school holidays, major events, and demand shocks.", "public_source": "NYC calendars or curated event/holiday data"},
    ]
    req = pd.DataFrame(rows)
    req.to_csv(transit_table_dir() / "transit_ridehail_data_request_list.csv", index=False)
    return req


def coefficient_lookup(coefs: pd.DataFrame, model: str, term: str) -> Tuple[float, float]:
    row = coefs[(coefs["model"] == model) & (coefs["term"] == term)]
    if row.empty:
        return np.nan, np.nan
    return float(row["coef"].iloc[0]), float(row["pvalue"].iloc[0])


def classify_evidence(coef: float, pvalue: float) -> str:
    if pd.isna(coef) or pd.isna(pvalue):
        return "not estimable with current proxy table"
    if pvalue >= 0.1:
        return "ambiguous / not statistically clear"
    if coef > 0:
        return "increased relative to non-CBD trips"
    return "decreased relative to non-CBD trips"


def build_transit_interpretation_summary(daily: pd.DataFrame, proxy_key_coefs: pd.DataFrame, fare_key_coefs: pd.DataFrame, proximity_source: str) -> pd.DataFrame:
    pre = daily[daily["post_policy"] == 0]
    post = daily[daily["post_policy"] == 1]

    def mean_or_nan(df: pd.DataFrame, col: str) -> float:
        return float(df[col].mean()) if len(df) else np.nan

    first_coef, first_p = coefficient_lookup(proxy_key_coefs, "reg_first_mile_share", "post_policy:cbd_related")
    last_coef, last_p = coefficient_lookup(proxy_key_coefs, "reg_last_mile_share", "post_policy:cbd_related")
    fare_coef, fare_p = coefficient_lookup(fare_key_coefs, "fare_log_total_cbd", "post_policy:cbd_related")
    rows = [
        {"question": "Did transit -> ride-hailing increase?", "proxy": "last_mile_proxy = ride-hailing pickup near transit station/hub", "pre_mean_share": mean_or_nan(pre, "last_mile_share"), "post_mean_share": mean_or_nan(post, "last_mile_share"), "post_minus_pre_share": mean_or_nan(post, "last_mile_share") - mean_or_nan(pre, "last_mile_share"), "key_regression_term": "post_policy:cbd_related in last_mile_share model", "key_coef": last_coef, "pvalue": last_p, "interpretation": classify_evidence(last_coef, last_p)},
        {"question": "Did ride-hailing -> transit increase?", "proxy": "first_mile_proxy = ride-hailing dropoff near transit station/hub", "pre_mean_share": mean_or_nan(pre, "first_mile_share"), "post_mean_share": mean_or_nan(post, "first_mile_share"), "post_minus_pre_share": mean_or_nan(post, "first_mile_share") - mean_or_nan(pre, "first_mile_share"), "key_regression_term": "post_policy:cbd_related in first_mile_share model", "key_coef": first_coef, "pvalue": first_p, "interpretation": classify_evidence(first_coef, first_p)},
        {"question": "Did ride-hailing substitute for transit into the CBD?", "proxy": "No individual transit linkage; use CBD relation, near-transit shares, and fare/count patterns only", "pre_mean_share": np.nan, "post_mean_share": np.nan, "post_minus_pre_share": np.nan, "key_regression_term": "Not directly identified without transit ridership or linked rider data", "key_coef": np.nan, "pvalue": np.nan, "interpretation": "ambiguous with current HVFHV-only proxy"},
        {"question": "Did CBD-related ride-hailing prices rise?", "proxy": "reconstructed total passenger cost from HVFHV fare components", "pre_mean_share": np.nan, "post_mean_share": np.nan, "post_minus_pre_share": np.nan, "key_regression_term": "post_policy:cbd_related in log reconstructed total passenger cost model", "key_coef": fare_coef, "pvalue": fare_p, "interpretation": classify_evidence(fare_coef, fare_p)},
        {"question": "Current proximity source", "proxy": proximity_source, "pre_mean_share": np.nan, "post_mean_share": np.nan, "post_minus_pre_share": np.nan, "key_regression_term": "Data-quality note", "key_coef": np.nan, "pvalue": np.nan, "interpretation": "Using fallback coarse hub proxy, not exact subway proximity." if proximity_source == "fallback_coarse_hub_proxy" else "Using exact/user-supplied subway proximity crosswalk."},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(transit_table_dir() / "transit_ridehail_interpretation_summary.csv", index=False)
    return out


def write_transit_markdown_summary(
    audit: pd.DataFrame,
    request_list: pd.DataFrame,
    interpretation: pd.DataFrame,
    proximity_source: str,
    ridership_status: Dict[str, object],
    complementarity_status: Dict[str, object],
    warnings: List[str],
    n_rows: int,
    fare_rows: int,
) -> None:
    present = audit[audit["present"] == True]["data_item"].tolist()
    missing = audit[audit["present"] == False]["data_item"].tolist()
    exact_or_fallback = "fallback coarse hub proxy" if proximity_source == "fallback_coarse_hub_proxy" else "exact/user-supplied subway proximity"
    interp_lines = []
    for _, row in interpretation.iterrows():
        coef = "" if pd.isna(row["key_coef"]) else f"; coef={row['key_coef']:.4f}, p={row['pvalue']:.3g}"
        interp_lines.append(f"- {row['question']}: {row['interpretation']}{coef}")
    req_lines = []
    for priority in ["A_must_have_for_exact_station_proxy", "A_minimum_drop_in_crosswalk", "B_strongly_enhances", "C_optional_robustness"]:
        sub = request_list[request_list["priority"] == priority]
        if sub.empty:
            continue
        req_lines.append(f"### {priority}")
        for _, row in sub.iterrows():
            req_lines.append(f"- `{row['file_to_add']}`: {row['use']} Minimum fields: {row['minimum_fields']}.")
    warning_text = "\n".join(f"- {w}" for w in warnings) if warnings else "- No warnings."

    text = f"""# Transit and Ride-Hailing Proxy Extension

## Integration Status

- Integrated into `proj/nyc_congestion_four_month_pipeline.py`: yes.
- Single command: `python3 proj/nyc_congestion_four_month_pipeline.py`.
- Transit figures: `outputs/transit_ridehail/`.
- Transit tables: `outputs/tables/`.

## Input Loader Status

- Proximity source used: `{proximity_source}` ({exact_or_fallback}).
- Auto-generated `taxi_zone_transit_proximity.csv`: {str(config_path('taxi_zone_transit_proximity_path').exists()).lower()}.
- MTA ridership download enabled: {CONFIG['enable_transit_ridership_download']}.
- MTA ridership status: {ridership_status.get('message', '')}
- Ridership query type: {ridership_status.get('query_type', 'none')}; rows: {ridership_status.get('rows', 0)}.
- Complementarity check: {complementarity_status.get('message', '')}

## Proxy Definitions

- `first_mile_proxy`: ride-hailing dropoff near subway/transit hub, interpreted as ride-hailing -> transit.
- `last_mile_proxy`: ride-hailing pickup near subway/transit hub, interpreted as transit -> ride-hailing.
- `cbd_inbound`: pickup outside CBD and dropoff inside CBD.
- `cbd_outbound`: pickup inside CBD and dropoff outside CBD.
- `within_cbd`: both endpoints inside CBD.
- `non_cbd`: neither endpoint inside CBD.
- `near_transit`: pickup or dropoff is near subway/transit hub under the active proximity source.

## Identification Boundary

This analysis cannot prove that the same person transferred between subway/bus and Uber/Lyft. The HVFHV records have pickup/dropoff taxi zones, times, provider, distance, duration, and fare components, but no rider identifier and no linked transit tap. This is a spatial/time proximity proxy analysis. Station-hour or station-day ridership can support only aggregate complementarity checks, not individual-level transfer evidence. All findings are suggestive, not fully causal.

## Current Run

- Short-run HVFHV rows used: {n_rows:,}
- Fare-analysis rows used: {fare_rows:,}
- Present local data: {', '.join(present) if present else 'none detected'}
- Missing or optional data: {', '.join(missing) if missing else 'none detected'}

## Main Interpretation

{chr(10).join(interp_lines)}

## Mode-Shift Monthly Panel Note

`outputs/tables/monthly_mode_panel.csv` uses sampled local HVFHV ride-hailing counts for monthly ride-hailing trends (`monthly_total_ridehail_count_sampled` and `monthly_cbd_ridehail_count_sampled`). The pipeline samples raw monthly parquets with DuckDB when files are present, without downloading full TLC datasets or loading full monthly files into memory. These ride-hailing monthly values should be interpreted as relative trend indicators, not absolute population levels.

## Generated Outputs

- `outputs/tables/transit_ridehail_daily_proxy_counts.csv`
- `outputs/tables/transit_ridehail_by_provider.csv`
- `outputs/tables/transit_ridehail_by_peak_offpeak.csv`
- `outputs/tables/transit_ridehail_by_cbd_relation.csv`
- `outputs/tables/transit_ridehail_regression_key_coefficients.csv`
- `outputs/tables/fare_regression_key_coefficients.csv`
- `outputs/tables/fare_summary_by_provider_cbd_near_transit.csv`
- `outputs/tables/monthly_mode_panel.csv`
- `outputs/tables/hvhv_2025_download_status.csv`
- `outputs/tables/hvhv_2025_monthly_sample_status.csv`
- `outputs/tables/monthly_cbd_fee_by_relation_sampled.csv`
- `outputs/tables/transit_ridehail_data_audit.csv`
- `outputs/tables/transit_ridehail_data_request_list.csv`
- `outputs/transit_ridehail/fig_daily_first_last_proxy_counts.png`
- `outputs/transit_ridehail/fig_first_last_proxy_share_over_time.png`
- `outputs/transit_ridehail/fig_event_study_first_last_proxy_counts.png`
- `outputs/transit_ridehail/fig_event_study_first_last_proxy_shares.png`
- `outputs/transit_ridehail/fig_fare_total_cost_by_cbd_relation.png`
- `outputs/transit_ridehail/fig_monthly_mode_trends.png`
- `outputs/transit_ridehail/fig_cbd_vs_subway_trends.png`
- `outputs/transit_ridehail/fig_monthly_cbd_fee_trend.png`

## Data Request List

{chr(10).join(req_lines)}

## Warnings

{warning_text}
"""
    transit_summary_path().write_text(text, encoding="utf-8")


def run_transit_ridehail_extension(clean_df: pd.DataFrame) -> Dict[str, object]:
    print_banner("Running transit / ride-hailing extension")
    warnings: List[str] = []
    ensure_dir(transit_input_dir())
    ensure_dir(transit_fig_dir())
    ensure_dir(transit_table_dir())

    short = clean_df[clean_df["source_month_tag"].isin(["2024-12", "2025-01"])].copy()
    short["pickup_datetime"] = pd.to_datetime(short["pickup_datetime"], errors="coerce")
    short["trip_date"] = pd.to_datetime(short["trip_date"], errors="coerce").dt.floor("D")
    short = short.dropna(subset=["pickup_datetime", "trip_date", "PULocationID", "DOLocationID", "hour", "dow"]).copy()
    for col in ["PULocationID", "DOLocationID", "hour", "dow", "is_weekend", "peak_flag", "post_policy", "event_day", "pu_in_cbd", "do_in_cbd", "cbd_related"]:
        short[col] = pd.to_numeric(short[col], errors="coerce").fillna(0).astype(int)
    short["post_policy"] = (short["pickup_datetime"] >= pd.Timestamp(CONFIG["policy_start"])).astype(int)
    short["event_day"] = (short["trip_date"] - pd.Timestamp(CONFIG["policy_start"]).normalize()).dt.days.astype(int)

    crosswalk, proximity_source = build_or_load_proximity_crosswalk(short, warnings)
    transit_df = add_transit_proxy_variables(short, crosswalk)
    transit_df.to_csv(transit_table_dir() / "clean_hvfhv_transit_proxy_short_run.csv", index=False)

    daily = build_transit_daily_outputs(transit_df)
    build_transit_segment_outputs(transit_df)
    panel = build_transit_hourly_proxy_panel(transit_df)
    proxy_key_coefs = run_transit_proxy_regressions(panel)
    build_transit_event_study_outputs(transit_df)

    fare_df = construct_transit_fare_variables(transit_df)
    fare_df.to_csv(transit_table_dir() / "clean_hvfhv_fare_transit_proxy_short_run.csv", index=False)
    build_transit_fare_outputs(fare_df)
    fare_key_coefs = run_transit_fare_regressions(fare_df)

    ridership_df, ridership_status = try_fetch_mta_ridership_limited(warnings)
    complementarity_status = run_ridership_complementarity_check(transit_df, ridership_df, warnings)
    mode_shift_status = run_mode_shift_extension(clean_df, transit_df, fare_df, ridership_df, ridership_status, proximity_source, warnings)
    audit = make_transit_data_audit(proximity_source, ridership_status)
    request_list = make_transit_data_request_list()
    interpretation = build_transit_interpretation_summary(daily, proxy_key_coefs, fare_key_coefs, proximity_source)
    write_transit_markdown_summary(
        audit,
        request_list,
        interpretation,
        proximity_source,
        ridership_status,
        complementarity_status,
        warnings,
        len(transit_df),
        len(fare_df),
    )
    return {
        "proximity_source": proximity_source,
        "ridership_status": ridership_status,
        "complementarity_status": complementarity_status,
        "mode_shift_status": mode_shift_status,
        "warnings": warnings,
    }



def main() -> None:
    out_dir = config_path("output_dir")
    ensure_dir(out_dir)

    sampled = []
    for cfg_key, month_tag, month_role in MONTH_SPECS:
        hv_path = config_path(cfg_key)
        if not hv_path.exists():
            raise FileNotFoundError(
                f"Missing local HVFHV parquet file: {hv_path}. "
                "This pipeline does not auto-download full TLC trip records; add the file locally and rerun."
            )
        sampled.append(
            sample_hvfhv_parquet(
                str(hv_path),
                out_dir / f"sample_{month_tag.replace('-', '_')}.parquet",
                CONFIG["sample_rows_per_file"],
                month_tag,
                month_role,
            )
        )

    raw = pd.concat(sampled, ignore_index=True)
    raw.to_csv(out_dir / "raw_sample_preview.csv", index=False)

    clean_df = clean_hvfhv(raw, CONFIG["cbd_zone_ids"], CONFIG["policy_start"], CONFIG["placebo_policy_start"])
    panel = build_daily_hour_panel(clean_df)

    weather_df = None
    if CONFIG["weather_daily_path"] and Path(CONFIG["weather_daily_path"]).exists():
        weather_df = process_weather_data(CONFIG["weather_daily_path"], out_dir)
    clean_df, panel = merge_weather(clean_df, panel, weather_df)

    if CONFIG["save_intermediate_files"]:
        clean_df.to_csv(out_dir / "clean_hvfhv_four_month.csv", index=False)
    panel.to_csv(out_dir / "daily_hour_panel_four_month.csv", index=False)

    for window_key in WINDOWS:
        print_banner(f"Running full analysis window: {window_key}")
        clean_sub, panel_sub, _ = subset_for_window(clean_df, panel, window_key)
        window_dir = out_dir
        run_window_analyses(clean_sub, panel_sub, window_dir, window_key)

    if CONFIG["dot_speed_path"] and config_path("dot_speed_path").exists():
        process_dot_data(str(config_path("dot_speed_path")), out_dir)

    if CONFIG["mta_cbd_speeds_path"] and config_path("mta_cbd_speeds_path").exists():
        process_mta_aggregate_dataset(str(config_path("mta_cbd_speeds_path")), out_dir, "speeds")

    if CONFIG["mta_cbd_trips_path"] and config_path("mta_cbd_trips_path").exists():
        process_mta_aggregate_dataset(str(config_path("mta_cbd_trips_path")), out_dir, "trips")

    export_summary_tables(clean_df, panel, out_dir)

    deep_dive_status = run_composition_reliability_deep_dive(clean_df)

    transit_status = None
    if CONFIG["enable_transit_ridehail_analysis"]:
        transit_status = run_transit_ridehail_extension(clean_df)

    metadata = {
        "config": CONFIG,
        "clean_rows": int(len(clean_df)),
        "panel_rows": int(len(panel)),
        "policy_start": CONFIG["policy_start"],
        "placebo_policy_start": CONFIG["placebo_policy_start"],
        "event_window_days": CONFIG["event_window_days"],
        "windows": WINDOWS,
        "composition_reliability_deep_dive_status": deep_dive_status,
        "transit_ridehail_status": transit_status,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_project_readme(out_dir)

    print_banner("Done")
    print(f"Outputs written to: {out_dir.resolve()}")
    print("[OK] main pipeline compiled")
    print("[OK] main pipeline ran")
    print(f"[OK] composition/reliability deep dive outputs generated ({deep_dive_status.get('rows', 0):,} short-run rows)")
    if transit_status:
        ridership_status = transit_status.get("ridership_status", {})
        print("[OK] transit outputs generated")
        print(f"[INFO] exact proximity or fallback proxy used: {transit_status.get('proximity_source')}")
        print(f"[INFO] ridership downloaded or skipped: {ridership_status.get('message', 'not attempted')}")
        mode_shift_status = transit_status.get("mode_shift_status", {})
        if mode_shift_status.get("completed"):
            print("[OK] mode-shift extension completed")
            print("[OK] monthly panel constructed")
            print("[OK] 2025 HVFHV downloader checked")
            print(f"[INFO] 2025 months downloaded/sampled: downloaded={mode_shift_status.get('hvhv_2025_downloaded_months', [])}; sampled={mode_shift_status.get('hvhv_2025_sampled_months', [])}")
            print(f"[INFO] 2025 months skipped: {mode_shift_status.get('hvhv_2025_skipped_months', [])}")
            print(f"[INFO] cbd_congestion_fee available months: {mode_shift_status.get('cbd_congestion_fee_available_months', [])}")
            print(f"[INFO] ride-hailing months in panel: {mode_shift_status.get('ridehail_months_available', [])}")
            print(f"[INFO] number of months covered: {mode_shift_status.get('monthly_panel_rows', 'not evaluated')}")
            print(f"[INFO] whether trends show divergence (substitution) or co-movement (complementarity): {mode_shift_status.get('trend_pattern', 'not evaluated')}")
            print(f"[INFO] trend interpretation: {mode_shift_status.get('mode_shift_signal', 'not evaluated')}")
            print(f"[INFO] whether long-run evidence is stronger than short-run: {mode_shift_status.get('long_run_assessment', 'not evaluated')}")
        else:
            print(f"[OK] mode-shift extension skipped with reason: {mode_shift_status.get('message', 'not attempted')}")
        print(f"[INFO] price increased: {mode_shift_status.get('price_interpretation', 'not evaluated')}")
        print(f"[INFO] mode-shift evidence: {mode_shift_status.get('mode_shift_signal', 'not evaluated')}")
        print("[INFO] key limitation: no individual-level linked data")


if __name__ == "__main__":
    main()
