#!/usr/bin/env python3
"""
Transit and ride-hailing proxy analysis for the NYC congestion-pricing project.

This is an additive script: it reads the existing cleaned HVFHV sample produced by
nyc_congestion_four_month_pipeline.py and writes new outputs under outputs/.

Important identification boundary:
The HVFHV records do not contain rider IDs, transit taps, or linked itineraries.
This script therefore cannot prove that the same person transferred between
transit and Uber/Lyft. It measures spatial/time proxy patterns:

- first_mile_proxy: ride-hailing dropoff near a transit station/hub, consistent
  with ride-hailing -> transit access.
- last_mile_proxy: ride-hailing pickup near a transit station/hub, consistent
  with transit -> ride-hailing egress.

If a station-to-taxi-zone proximity file is supplied, the script uses it. Without
that file, it falls back to a deliberately coarse major-transit-hub TLC-zone
proxy so the extension can run on the current project data.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


PROJ_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROJ_DIR
BASE_OUTPUT_DIR = PROJ_DIR / "project_outputs_four_month"
CLEAN_HVFHV_PATH = BASE_OUTPUT_DIR / "clean_hvfhv_four_month.csv"
METADATA_PATH = BASE_OUTPUT_DIR / "run_metadata.json"
TRANSIT_INPUT_DIR = PROJ_DIR / "transit_inputs"
PROXIMITY_CROSSWALK_PATH = TRANSIT_INPUT_DIR / "taxi_zone_transit_proximity.csv"

FIG_DIR = PROJECT_ROOT / "outputs" / "transit_ridehail"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARY_MD_PATH = FIG_DIR / "transit_ridehail_summary.md"

MPLCONFIG_DIR = PROJECT_ROOT / ".matplotlib-cache"
MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICY_START = pd.Timestamp("2025-01-05")
SHORT_RUN_MONTHS = {"2024-12", "2025-01"}
DEFAULT_EVENT_WINDOW_DAYS = 21
DEFAULT_PEAK_HOURS = [7, 8, 9, 16, 17, 18, 19]

# Current fallback: a narrow, hub-focused proxy based only on TLC LocationID.
# It is not a complete subway-station proximity map.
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


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def print_banner(msg: str) -> None:
    print("\n" + "=" * 80)
    print(msg)
    print("=" * 80)


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def winsorize_series(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    clean = pd.to_numeric(s, errors="coerce")
    lo = clean.quantile(lower_q)
    hi = clean.quantile(upper_q)
    return clean.clip(lower=lo, upper=hi)


def load_config() -> Dict[str, object]:
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        cfg = metadata.get("config", {})
        return {
            "policy_start": cfg.get("policy_start", "2025-01-05"),
            "event_window_days": int(cfg.get("event_window_days", DEFAULT_EVENT_WINDOW_DAYS)),
            "peak_hours": list(cfg.get("peak_hours", DEFAULT_PEAK_HOURS)),
            "cbd_zone_ids": list(cfg.get("cbd_zone_ids", [])),
        }
    return {
        "policy_start": "2025-01-05",
        "event_window_days": DEFAULT_EVENT_WINDOW_DAYS,
        "peak_hours": DEFAULT_PEAK_HOURS,
        "cbd_zone_ids": [],
    }


def require_columns(df: pd.DataFrame, cols: Iterable[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def load_clean_hvfhv() -> pd.DataFrame:
    if not CLEAN_HVFHV_PATH.exists():
        raise FileNotFoundError(
            f"Missing cleaned HVFHV file: {CLEAN_HVFHV_PATH}. "
            "Run proj/nyc_congestion_four_month_pipeline.py first."
        )

    print_banner(f"Loading cleaned HVFHV sample: {CLEAN_HVFHV_PATH}")
    df = pd.read_csv(CLEAN_HVFHV_PATH)
    require_columns(
        df,
        [
            "pickup_datetime",
            "PULocationID",
            "DOLocationID",
            "provider",
            "trip_miles",
            "trip_time_min",
            "source_month_tag",
            "post_policy",
            "event_day",
            "hour",
            "dow",
            "peak_flag",
            "pu_in_cbd",
            "do_in_cbd",
            "cbd_related",
        ],
        "clean_hvfhv_four_month.csv",
    )

    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    df["trip_date"] = pd.to_datetime(df.get("trip_date", df["pickup_datetime"].dt.date), errors="coerce").dt.floor("D")
    df["PULocationID"] = pd.to_numeric(df["PULocationID"], errors="coerce").astype("Int64")
    df["DOLocationID"] = pd.to_numeric(df["DOLocationID"], errors="coerce").astype("Int64")
    df["post_policy"] = (df["pickup_datetime"] >= POLICY_START).astype(int)
    df["event_day"] = (df["trip_date"] - POLICY_START.normalize()).dt.days
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").astype("Int64")
    df["dow"] = pd.to_numeric(df["dow"], errors="coerce").astype("Int64")
    df["peak_flag"] = pd.to_numeric(df["peak_flag"], errors="coerce").fillna(0).astype(int)
    df["is_weekend"] = pd.to_numeric(df.get("is_weekend", df["dow"].isin([5, 6]).astype(int)), errors="coerce").fillna(0).astype(int)

    short = df[df["source_month_tag"].isin(SHORT_RUN_MONTHS)].copy()
    short = short.dropna(subset=["pickup_datetime", "trip_date", "PULocationID", "DOLocationID", "hour", "dow"])
    for col in ["PULocationID", "DOLocationID", "hour", "dow"]:
        short[col] = pd.to_numeric(short[col], errors="coerce").astype(int)
    print(f"Rows in Dec 2024 / Jan 2025 short-run window: {len(short):,}")
    return short.reset_index(drop=True)


def normalize_binary_col(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(int)
    out = s.copy()
    if out.dtype == object:
        out = out.astype(str).str.strip().str.lower().map(
            {
                "1": 1,
                "true": 1,
                "yes": 1,
                "y": 1,
                "near": 1,
                "0": 0,
                "false": 0,
                "no": 0,
                "n": 0,
                "far": 0,
            }
        )
    return pd.to_numeric(out, errors="coerce").fillna(0).astype(int)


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


def load_user_proximity_crosswalk(location_ids: List[int]) -> Optional[pd.DataFrame]:
    if not PROXIMITY_CROSSWALK_PATH.exists():
        return None

    print_banner(f"Loading supplied transit proximity crosswalk: {PROXIMITY_CROSSWALK_PATH}")
    raw = pd.read_csv(PROXIMITY_CROSSWALK_PATH)
    loc_col = pick_column(raw.columns, ["LocationID", "location_id", "locationid", "zone_id", "taxi_zone_id"])
    if loc_col is None:
        raise ValueError(
            "taxi_zone_transit_proximity.csv must include a LocationID column "
            "or equivalent taxi-zone identifier."
        )

    near_subway_col = pick_column(
        raw.columns,
        ["near_subway_025mi", "near_subway", "near_subway_0_25mi", "subway_025mi", "near_transit_025mi"],
    )
    near_subway_050_col = pick_column(
        raw.columns,
        ["near_subway_050mi", "near_subway_0_50mi", "subway_050mi", "near_transit_050mi"],
    )
    hub_col = pick_column(raw.columns, ["near_major_transit_hub", "major_transit_hub", "near_hub"])
    hub_name_col = pick_column(raw.columns, ["transit_hub_name", "hub_name", "nearest_station", "station_name"])
    distance_col = pick_column(raw.columns, ["nearest_subway_distance_mi", "distance_mi", "nearest_station_distance_mi"])

    out = pd.DataFrame({"LocationID": pd.to_numeric(raw[loc_col], errors="coerce").astype("Int64")})
    out = out.dropna(subset=["LocationID"]).copy()
    out["LocationID"] = out["LocationID"].astype(int)

    if near_subway_col:
        out["near_subway_025mi"] = normalize_binary_col(raw.loc[out.index, near_subway_col])
    else:
        out["near_subway_025mi"] = 0
    if near_subway_050_col:
        out["near_subway_050mi"] = normalize_binary_col(raw.loc[out.index, near_subway_050_col])
    else:
        out["near_subway_050mi"] = out["near_subway_025mi"]
    if hub_col:
        out["near_major_transit_hub"] = normalize_binary_col(raw.loc[out.index, hub_col])
    else:
        out["near_major_transit_hub"] = out["near_subway_025mi"]
    if hub_name_col:
        out["transit_hub_name"] = raw.loc[out.index, hub_name_col].fillna("").astype(str)
    else:
        out["transit_hub_name"] = ""
    if distance_col:
        out["nearest_subway_distance_mi"] = pd.to_numeric(raw.loc[out.index, distance_col], errors="coerce")
    else:
        out["nearest_subway_distance_mi"] = np.nan

    full = pd.DataFrame({"LocationID": sorted(set(location_ids))})
    out = full.merge(out.drop_duplicates("LocationID"), on="LocationID", how="left")
    for col in ["near_subway_025mi", "near_subway_050mi", "near_major_transit_hub"]:
        out[col] = out[col].fillna(0).astype(int)
    out["transit_hub_name"] = out["transit_hub_name"].fillna("")
    out["proximity_source"] = "user_supplied_taxi_zone_transit_proximity"
    return out


def build_fallback_hub_crosswalk(location_ids: List[int]) -> pd.DataFrame:
    print_banner("No station crosswalk found; using coarse major-hub taxi-zone proxy")
    out = pd.DataFrame({"LocationID": sorted(set(int(x) for x in location_ids if pd.notna(x)))})
    out["near_major_transit_hub"] = out["LocationID"].isin(DEFAULT_MAJOR_HUB_ZONE_NAMES).astype(int)
    # With no station locations, near_subway is intentionally treated as the
    # same narrow major-hub flag. This is not a full subway proximity measure.
    out["near_subway_025mi"] = out["near_major_transit_hub"]
    out["near_subway_050mi"] = out["near_major_transit_hub"]
    out["transit_hub_name"] = out["LocationID"].map(DEFAULT_MAJOR_HUB_ZONE_NAMES).fillna("")
    out["nearest_subway_distance_mi"] = np.nan
    out["proximity_source"] = "manual_major_hub_zone_proxy"
    return out


def build_proximity_crosswalk(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    location_ids = (
        pd.concat([df["PULocationID"], df["DOLocationID"]], ignore_index=True)
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    crosswalk = load_user_proximity_crosswalk(location_ids)
    if crosswalk is None:
        crosswalk = build_fallback_hub_crosswalk(location_ids)
    source = crosswalk["proximity_source"].dropna().iloc[0]
    crosswalk.to_csv(TABLE_DIR / "transit_zone_proximity_crosswalk_used.csv", index=False)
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
    out["pu_near_major_transit_hub"] = out["pu_near_major_transit_hub"]
    out["do_near_major_transit_hub"] = out["do_near_major_transit_hub"]

    # Requested first/last-mile proxy definitions.
    out["first_mile_proxy"] = out["do_near_subway"].astype(int)
    out["last_mile_proxy"] = out["pu_near_subway"].astype(int)
    out["any_near_transit_proxy"] = (
        (out["pu_near_subway"] == 1)
        | (out["do_near_subway"] == 1)
        | (out["pu_near_major_transit_hub"] == 1)
        | (out["do_near_major_transit_hub"] == 1)
    ).astype(int)

    out["cbd_inbound"] = ((out["pu_in_cbd"] == 0) & (out["do_in_cbd"] == 1)).astype(int)
    out["cbd_outbound"] = ((out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 0)).astype(int)
    out["within_cbd"] = ((out["pu_in_cbd"] == 1) & (out["do_in_cbd"] == 1)).astype(int)
    out["outside_cbd"] = ((out["pu_in_cbd"] == 0) & (out["do_in_cbd"] == 0)).astype(int)
    out["cbd_relation"] = np.select(
        [
            out["within_cbd"] == 1,
            out["cbd_outbound"] == 1,
            out["cbd_inbound"] == 1,
        ],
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


def build_daily_outputs(df: pd.DataFrame) -> pd.DataFrame:
    daily = aggregate_proxy_counts(df, ["trip_date", "post_policy", "event_day"])
    daily = daily.sort_values("trip_date")
    daily.to_csv(TABLE_DIR / "transit_ridehail_daily_proxy_counts.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily["trip_date"], daily["first_mile_count"], label="First-mile proxy: dropoff near transit")
    ax.plot(daily["trip_date"], daily["last_mile_count"], label="Last-mile proxy: pickup near transit")
    ax.axvline(POLICY_START, linestyle="--", color="black", linewidth=1)
    ax.set_title("Daily first-mile and last-mile proxy counts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sample trip count")
    ax.legend()
    save_plot(fig, FIG_DIR / "fig_daily_first_last_proxy_counts.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily["trip_date"], daily["first_mile_share"], label="First-mile share")
    ax.plot(daily["trip_date"], daily["last_mile_share"], label="Last-mile share")
    ax.axvline(POLICY_START, linestyle="--", color="black", linewidth=1)
    ax.set_title("First-mile vs last-mile proxy share over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Share of sampled trips")
    ax.legend()
    save_plot(fig, FIG_DIR / "fig_first_last_proxy_share_over_time.png")

    return daily


def prepost_summary(df: pd.DataFrame, group_cols: List[str], table_name: str) -> pd.DataFrame:
    out = aggregate_proxy_counts(df, group_cols + ["post_policy"])
    out["period"] = np.where(out["post_policy"] == 1, "post_policy", "pre_policy")
    out.to_csv(TABLE_DIR / table_name, index=False)
    return out


def plot_prepost_bars(summary: pd.DataFrame, group_col: str, title: str, path: Path) -> None:
    if summary.empty:
        return
    plot_df = summary.copy()
    plot_df[group_col] = plot_df[group_col].astype(str)
    metrics = [
        ("first_mile_share", "First-mile share"),
        ("last_mile_share", "Last-mile share"),
    ]
    groups = sorted(plot_df[group_col].unique())
    x = np.arange(len(groups))
    width = 0.18

    fig, ax = plt.subplots(figsize=(max(9, len(groups) * 1.3), 5))
    offsets = [-1.5, -0.5, 0.5, 1.5]
    labels = []
    values = []
    for metric, metric_label in metrics:
        for period in ["pre_policy", "post_policy"]:
            labels.append(f"{metric_label} | {period.replace('_', ' ')}")
            vals = []
            for g in groups:
                row = plot_df[(plot_df[group_col] == g) & (plot_df["period"] == period)]
                vals.append(float(row[metric].iloc[0]) if len(row) else 0.0)
            values.append(vals)

    for vals, offset, label in zip(values, offsets, labels):
        ax.bar(x + offset * width, vals, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Share of sampled trips")
    ax.legend(fontsize=8, ncol=2)
    save_plot(fig, path)


def build_segment_outputs(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    provider = prepost_summary(df, ["provider"], "transit_ridehail_by_provider.csv")
    peak = prepost_summary(df, ["time_period"], "transit_ridehail_by_peak_offpeak.csv")
    cbd = prepost_summary(df, ["cbd_relation"], "transit_ridehail_by_cbd_relation.csv")
    day_type = prepost_summary(df, ["day_type"], "transit_ridehail_by_weekday_weekend.csv")

    plot_prepost_bars(
        provider,
        "provider",
        "First/last-mile proxy shares by provider",
        FIG_DIR / "fig_proxy_shares_by_provider.png",
    )
    plot_prepost_bars(
        peak,
        "time_period",
        "First/last-mile proxy shares by peak/off-peak",
        FIG_DIR / "fig_proxy_shares_by_peak_offpeak.png",
    )
    plot_prepost_bars(
        cbd,
        "cbd_relation",
        "First/last-mile proxy shares by CBD relation",
        FIG_DIR / "fig_proxy_shares_by_cbd_relation.png",
    )
    return {"provider": provider, "peak": peak, "cbd_relation": cbd, "day_type": day_type}


def export_model(model, txt_path: Path, csv_path: Path, model_name: str) -> pd.DataFrame:
    txt_path.write_text(model.summary().as_text(), encoding="utf-8")
    out = pd.DataFrame(
        {
            "model": model_name,
            "term": model.params.index,
            "coef": model.params.values,
            "se": model.bse.values,
            "pvalue": model.pvalues.values,
        }
    )
    out.to_csv(csv_path, index=False)
    return out


def build_hourly_proxy_panel(df: pd.DataFrame) -> pd.DataFrame:
    panel = aggregate_proxy_counts(
        df,
        [
            "trip_date",
            "hour",
            "dow",
            "is_weekend",
            "peak_flag",
            "provider",
            "post_policy",
            "event_day",
            "cbd_related",
            "cbd_relation",
        ],
    )
    panel["log_total_trips"] = np.log1p(panel["total_trips"])
    panel["log_first_mile_count"] = np.log1p(panel["first_mile_count"])
    panel["log_last_mile_count"] = np.log1p(panel["last_mile_count"])
    for col in ["hour", "dow", "is_weekend", "peak_flag", "post_policy", "event_day", "cbd_related"]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce").astype(int)
    panel.to_csv(TABLE_DIR / "transit_ridehail_hourly_proxy_panel.csv", index=False)
    return panel


def run_proxy_regressions(panel: pd.DataFrame) -> pd.DataFrame:
    print_banner("Running first/last-mile proxy regressions")
    outputs = []

    specs = [
        (
            "first_mile_share",
            "first_mile_share ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
            "reg_first_mile_share",
        ),
        (
            "last_mile_share",
            "last_mile_share ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
            "reg_last_mile_share",
        ),
        (
            "first_mile_count",
            "log_first_mile_count ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
            "reg_first_mile_log_count",
        ),
        (
            "last_mile_count",
            "log_last_mile_count ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
            "reg_last_mile_log_count",
        ),
    ]

    for _, formula, name in specs:
        model = smf.ols(formula, data=panel).fit(cov_type="HC1")
        outputs.append(
            export_model(
                model,
                TABLE_DIR / f"{name}.txt",
                TABLE_DIR / f"{name}_coefficients.csv",
                name,
            )
        )

    long = panel[
        [
            "trip_date",
            "hour",
            "dow",
            "provider",
            "post_policy",
            "cbd_related",
            "first_mile_count",
            "last_mile_count",
        ]
    ].melt(
        id_vars=["trip_date", "hour", "dow", "provider", "post_policy", "cbd_related"],
        value_vars=["first_mile_count", "last_mile_count"],
        var_name="proxy_type",
        value_name="proxy_count",
    )
    long["proxy_type"] = long["proxy_type"].map(
        {"first_mile_count": "first_mile", "last_mile_count": "last_mile"}
    )
    long["log_proxy_count"] = np.log1p(long["proxy_count"])
    model = smf.ols(
        "log_proxy_count ~ post_policy * C(proxy_type) * cbd_related + C(hour) + C(dow) + C(provider)",
        data=long,
    ).fit(cov_type="HC1")
    outputs.append(
        export_model(
            model,
            TABLE_DIR / "reg_first_vs_last_log_count.txt",
            TABLE_DIR / "reg_first_vs_last_log_count_coefficients.csv",
            "reg_first_vs_last_log_count",
        )
    )

    all_coefs = pd.concat(outputs, ignore_index=True)
    key = all_coefs[
        all_coefs["term"].str.contains("post_policy", regex=False)
        | all_coefs["term"].str.contains("proxy_type", regex=False)
    ].copy()
    key.to_csv(TABLE_DIR / "transit_ridehail_regression_key_coefficients.csv", index=False)
    return key


def build_event_study_outputs(df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    event = df[(df["event_day"] >= -window_days) & (df["event_day"] <= window_days)].copy()
    daily = aggregate_proxy_counts(event, ["event_day", "trip_date"])
    daily = daily.sort_values("event_day")
    daily.to_csv(TABLE_DIR / "transit_ridehail_event_study_daily.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["event_day"], daily["first_mile_count"], marker="o", label="First-mile proxy")
    ax.plot(daily["event_day"], daily["last_mile_count"], marker="o", label="Last-mile proxy")
    ax.axvline(0, linestyle="--", color="black", linewidth=1)
    ax.set_title("Event-study proxy counts around congestion pricing launch")
    ax.set_xlabel("Days relative to Jan 5, 2025")
    ax.set_ylabel("Sample trip count")
    ax.legend()
    save_plot(fig, FIG_DIR / "fig_event_study_first_last_proxy_counts.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["event_day"], daily["first_mile_share"], marker="o", label="First-mile share")
    ax.plot(daily["event_day"], daily["last_mile_share"], marker="o", label="Last-mile share")
    ax.axvline(0, linestyle="--", color="black", linewidth=1)
    ax.set_title("Event-study proxy shares around congestion pricing launch")
    ax.set_xlabel("Days relative to Jan 5, 2025")
    ax.set_ylabel("Share of sampled trips")
    ax.legend()
    save_plot(fig, FIG_DIR / "fig_event_study_first_last_proxy_shares.png")
    return daily


def construct_fare_variables(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    fare_cols = [
        "base_passenger_fare",
        "tolls",
        "bcf",
        "sales_tax",
        "congestion_surcharge",
        "airport_fee",
        "tips",
        "driver_pay",
        "cbd_congestion_fee",
    ]
    for col in fare_cols:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # The original pipeline aliases congestion_surcharge into cbd_congestion_fee
    # for months before the new field exists. Avoid double-counting that alias.
    out["cbd_congestion_fee_incremental"] = np.where(
        out["source_month_tag"].isin(["2025-01", "2026-01"]),
        out["cbd_congestion_fee"].fillna(0),
        0.0,
    )
    components = [
        "base_passenger_fare",
        "tolls",
        "bcf",
        "sales_tax",
        "congestion_surcharge",
        "airport_fee",
        "tips",
        "cbd_congestion_fee_incremental",
    ]
    out["total_passenger_cost"] = out[components].fillna(0).sum(axis=1)
    out.loc[out["base_passenger_fare"].isna(), "total_passenger_cost"] = np.nan
    out["fare_per_mile"] = out["total_passenger_cost"] / pd.to_numeric(out["trip_miles"], errors="coerce")
    out["fare_per_minute"] = out["total_passenger_cost"] / pd.to_numeric(out["trip_time_min"], errors="coerce")

    keep = (
        out["total_passenger_cost"].notna()
        & (out["total_passenger_cost"] > 0)
        & np.isfinite(out["fare_per_mile"])
        & np.isfinite(out["fare_per_minute"])
        & (out["fare_per_mile"] > 0)
        & (out["fare_per_minute"] > 0)
    )
    out = out[keep].copy()
    for col in ["total_passenger_cost", "fare_per_mile", "fare_per_minute", "driver_pay"]:
        out[f"{col}_w"] = winsorize_series(out[col])
    out["log_total_passenger_cost"] = np.log(out["total_passenger_cost_w"])
    out["log_fare_per_mile"] = np.log(out["fare_per_mile_w"])
    out["log_fare_per_minute"] = np.log(out["fare_per_minute_w"])
    return out


def run_fare_regressions(fare_df: pd.DataFrame) -> pd.DataFrame:
    print_banner("Running fare / price regressions")
    outputs = []
    specs = [
        (
            "fare_log_total_cbd",
            "log_total_passenger_cost ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
        ),
        (
            "fare_log_per_mile_cbd",
            "log_fare_per_mile ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
        ),
        (
            "fare_log_per_minute_cbd",
            "log_fare_per_minute ~ post_policy * cbd_related + C(hour) + C(dow) + C(provider)",
        ),
        (
            "fare_log_total_provider",
            "log_total_passenger_cost ~ post_policy * cbd_related * C(provider) + C(hour) + C(dow)",
        ),
        (
            "fare_log_total_cbd_relation",
            "log_total_passenger_cost ~ post_policy * C(cbd_relation, Treatment(reference='non_cbd')) + C(hour) + C(dow) + C(provider)",
        ),
        (
            "fare_log_total_near_transit",
            "log_total_passenger_cost ~ post_policy * cbd_related * any_near_transit_proxy + C(hour) + C(dow) + C(provider)",
        ),
    ]

    for name, formula in specs:
        model = smf.ols(formula, data=fare_df).fit(cov_type="HC1")
        outputs.append(
            export_model(
                model,
                TABLE_DIR / f"{name}.txt",
                TABLE_DIR / f"{name}_coefficients.csv",
                name,
            )
        )

    coefs = pd.concat(outputs, ignore_index=True)
    key = coefs[coefs["term"].str.contains("post_policy", regex=False)].copy()
    key.to_csv(TABLE_DIR / "fare_regression_key_coefficients.csv", index=False)
    return key


def build_fare_outputs(fare_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["post_policy", "provider", "cbd_relation", "any_near_transit_proxy"]
    fare_summary = (
        fare_df.groupby(group_cols, as_index=False)
        .agg(
            trips=("pickup_datetime", "size"),
            mean_total_passenger_cost=("total_passenger_cost", "mean"),
            median_total_passenger_cost=("total_passenger_cost", "median"),
            mean_fare_per_mile=("fare_per_mile", "mean"),
            median_fare_per_mile=("fare_per_mile", "median"),
            mean_fare_per_minute=("fare_per_minute", "mean"),
            median_fare_per_minute=("fare_per_minute", "median"),
            mean_cbd_congestion_fee=("cbd_congestion_fee_incremental", "mean"),
            mean_driver_pay=("driver_pay", "mean"),
        )
    )
    fare_summary["period"] = np.where(fare_summary["post_policy"] == 1, "post_policy", "pre_policy")
    fare_summary.to_csv(TABLE_DIR / "fare_summary_by_provider_cbd_near_transit.csv", index=False)

    cbd = (
        fare_df.groupby(["post_policy", "cbd_relation"], as_index=False)
        .agg(median_total_passenger_cost=("total_passenger_cost", "median"))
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
            vals.append(float(row["median_total_passenger_cost"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + (idx - 0.5) * width, vals, width=width, label=period.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(relations, rotation=25, ha="right")
    ax.set_title("Median reconstructed passenger cost by CBD relation")
    ax.set_ylabel("Dollars")
    ax.legend()
    save_plot(fig, FIG_DIR / "fig_fare_total_cost_by_cbd_relation.png")
    return fare_summary


def make_data_audit() -> pd.DataFrame:
    files = list(PROJ_DIR.glob("*")) + list(BASE_OUTPUT_DIR.glob("*")) + list(TRANSIT_INPUT_DIR.glob("*"))
    names = [p.name.lower() for p in files]

    def present_any(patterns: Iterable[str]) -> bool:
        return any(any(pattern in name for pattern in patterns) for name in names)

    rows = [
        {
            "data_item": "TLC HVFHV trip-level parquet",
            "present": all((PROJ_DIR / f"fhvhv_tripdata_{m}.parquet").exists() for m in ["2024-01", "2024-12", "2025-01", "2026-01"]),
            "found_or_expected_path": "proj/fhvhv_tripdata_YYYY-MM.parquet",
            "use": "Main ride-hailing trip speed, count, fare, OD-zone analysis",
        },
        {
            "data_item": "Cleaned sampled HVFHV table",
            "present": CLEAN_HVFHV_PATH.exists(),
            "found_or_expected_path": str(CLEAN_HVFHV_PATH.relative_to(PROJECT_ROOT)),
            "use": "Input to this extension",
        },
        {
            "data_item": "MTA aggregate CBD taxi/FHV speeds",
            "present": (PROJ_DIR / "mta_cbd_taxi_fhv_speeds.csv").exists(),
            "found_or_expected_path": "proj/mta_cbd_taxi_fhv_speeds.csv",
            "use": "Existing speed robustness, not transit-linkage",
        },
        {
            "data_item": "MTA aggregate FHVHV trips by CBD relation",
            "present": (PROJ_DIR / "mta_cbd_taxi_fhv_trips.csv").exists(),
            "found_or_expected_path": "proj/mta_cbd_taxi_fhv_trips.csv",
            "use": "Existing aggregate trip robustness, not transit-linkage",
        },
        {
            "data_item": "Taxi zone shapefile / GeoJSON / GeoParquet",
            "present": present_any(["taxi_zone", "taxi-zones", "taxi zones", ".shp", ".geojson", "taxi_zones.parquet"]),
            "found_or_expected_path": "proj/transit_inputs/taxi_zones.geojson or taxi_zones.parquet",
            "use": "Needed to compute station-to-zone proximity exactly",
        },
        {
            "data_item": "Taxi zone lookup CSV",
            "present": present_any(["taxi_zone_lookup", "taxi+_zone_lookup"]),
            "found_or_expected_path": "proj/transit_inputs/taxi_zone_lookup.csv",
            "use": "Zone names and sanity checks",
        },
        {
            "data_item": "Subway station locations / GTFS stops",
            "present": present_any(["subway_station", "subway_stations", "stops.txt", "google_transit"]),
            "found_or_expected_path": "proj/transit_inputs/subway_stations.csv or nyct_subway_gtfs/stops.txt",
            "use": "Needed for true near-subway pickup/dropoff variables",
        },
        {
            "data_item": "Bus stop locations / bus GTFS",
            "present": present_any(["bus_stop", "bus_stops", "google_transit_manhattan", "google_transit_brooklyn"]),
            "found_or_expected_path": "proj/transit_inputs/nyct_bus_gtfs_*/stops.txt",
            "use": "Bus access/egress robustness",
        },
        {
            "data_item": "MTA subway hourly station ridership / OMNY",
            "present": present_any(["hourly_ridership", "omny", "station_ridership"]),
            "found_or_expected_path": "proj/transit_inputs/mta_subway_hourly_ridership.csv",
            "use": "Aggregate complementarity with actual station entries",
        },
        {
            "data_item": "MTA turnstile data",
            "present": present_any(["turnstile"]),
            "found_or_expected_path": "proj/transit_inputs/mta_turnstile_YYYY.csv",
            "use": "Entries/exits station activity robustness",
        },
        {
            "data_item": "CBD / congestion zone boundary polygon",
            "present": present_any(["congestion_zone", "cbd_boundary", "cordon"]),
            "found_or_expected_path": "proj/transit_inputs/congestion_zone_boundary.geojson",
            "use": "More exact exposure than TLC zone list",
        },
        {
            "data_item": "Weather / holiday controls",
            "present": present_any(["weather", "holiday"]),
            "found_or_expected_path": "proj/transit_inputs/weather_daily.csv and holidays.csv",
            "use": "Optional control variables",
        },
    ]
    audit = pd.DataFrame(rows)
    audit.to_csv(TABLE_DIR / "transit_ridehail_data_audit.csv", index=False)
    return audit


def make_data_request_list() -> pd.DataFrame:
    rows = [
        {
            "priority": "A_must_have_for_exact_station_proxy",
            "file_to_add": "proj/transit_inputs/taxi_zones.geojson or taxi_zones.parquet",
            "minimum_fields": "LocationID plus polygon geometry",
            "use": "Map TLC pickup/dropoff zones to subway/bus station buffers and CBD boundary.",
            "public_source": "NYC TLC Taxi Zone Shapefile / Taxi Zone Lookup",
        },
        {
            "priority": "A_must_have_for_exact_station_proxy",
            "file_to_add": "proj/transit_inputs/subway_stations.csv or proj/transit_inputs/nyct_subway_gtfs/stops.txt",
            "minimum_fields": "station/stop id, name, latitude, longitude",
            "use": "Create pu_near_subway and do_near_subway using 0-0.25 and 0.25-0.5 mile bands.",
            "public_source": "MTA GTFS Static NYCT Subway or MTA station data",
        },
        {
            "priority": "A_minimum_drop_in_crosswalk",
            "file_to_add": "proj/transit_inputs/taxi_zone_transit_proximity.csv",
            "minimum_fields": "LocationID, near_subway_025mi, near_subway_050mi, near_major_transit_hub, optional nearest_subway_distance_mi",
            "use": "Fastest way to rerun this script with exact station proximity, without geospatial dependencies.",
            "public_source": "Derived from TLC taxi zones plus MTA station/GTFS stops",
        },
        {
            "priority": "B_strongly_enhances",
            "file_to_add": "proj/transit_inputs/mta_subway_hourly_ridership.csv",
            "minimum_fields": "transit_timestamp/date/hour, station_complex_id/name, latitude, longitude, ridership",
            "use": "Test aggregate complementarity: station entries vs nearby ride-hailing pickups/dropoffs.",
            "public_source": "MTA Subway Hourly Ridership",
        },
        {
            "priority": "B_strongly_enhances",
            "file_to_add": "proj/transit_inputs/mta_turnstile_2024_2025.csv",
            "minimum_fields": "station/control area/unit/scp, date, time, entries, exits",
            "use": "Alternative station activity measure; exits help last-mile interpretation when usable.",
            "public_source": "MTA Subway Turnstile Usage Data",
        },
        {
            "priority": "B_strongly_enhances",
            "file_to_add": "proj/transit_inputs/nyct_bus_gtfs_*/stops.txt",
            "minimum_fields": "stop_id, stop_name, stop_lat, stop_lon",
            "use": "Extend proximity analysis from subway to bus stops and bus hubs.",
            "public_source": "MTA GTFS Static bus feeds",
        },
        {
            "priority": "B_strongly_enhances",
            "file_to_add": "proj/transit_inputs/congestion_zone_boundary.geojson",
            "minimum_fields": "polygon geometry",
            "use": "Replace approximate CBD zone list with exact congestion-pricing boundary checks.",
            "public_source": "NYC/MTA congestion relief zone boundary if available",
        },
        {
            "priority": "C_optional_robustness",
            "file_to_add": "proj/transit_inputs/weather_daily.csv",
            "minimum_fields": "date, precipitation, snow, temperature",
            "use": "Control for weather shocks affecting both transit and ride-hailing.",
            "public_source": "NOAA or local weather station data",
        },
        {
            "priority": "C_optional_robustness",
            "file_to_add": "proj/transit_inputs/holidays_events.csv",
            "minimum_fields": "date, holiday/event indicator or event type",
            "use": "Control for New Year, school holidays, major events, and demand shocks.",
            "public_source": "NYC calendars or curated event/holiday data",
        },
    ]
    req = pd.DataFrame(rows)
    req.to_csv(TABLE_DIR / "transit_ridehail_data_request_list.csv", index=False)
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


def build_interpretation_summary(
    daily: pd.DataFrame,
    proxy_key_coefs: pd.DataFrame,
    fare_key_coefs: pd.DataFrame,
    proximity_source: str,
) -> pd.DataFrame:
    pre = daily[daily["post_policy"] == 0]
    post = daily[daily["post_policy"] == 1]

    def mean_or_nan(df: pd.DataFrame, col: str) -> float:
        return float(df[col].mean()) if len(df) else np.nan

    first_coef, first_p = coefficient_lookup(proxy_key_coefs, "reg_first_mile_share", "post_policy:cbd_related")
    last_coef, last_p = coefficient_lookup(proxy_key_coefs, "reg_last_mile_share", "post_policy:cbd_related")
    fare_coef, fare_p = coefficient_lookup(fare_key_coefs, "fare_log_total_cbd", "post_policy:cbd_related")

    rows = [
        {
            "question": "Did transit -> ride-hailing increase?",
            "proxy": "last_mile_proxy = ride-hailing pickup near transit hub/station",
            "pre_mean_share": mean_or_nan(pre, "last_mile_share"),
            "post_mean_share": mean_or_nan(post, "last_mile_share"),
            "post_minus_pre_share": mean_or_nan(post, "last_mile_share") - mean_or_nan(pre, "last_mile_share"),
            "key_regression_term": "post_policy:cbd_related in last_mile_share model",
            "key_coef": last_coef,
            "pvalue": last_p,
            "interpretation": classify_evidence(last_coef, last_p),
        },
        {
            "question": "Did ride-hailing -> transit increase?",
            "proxy": "first_mile_proxy = ride-hailing dropoff near transit hub/station",
            "pre_mean_share": mean_or_nan(pre, "first_mile_share"),
            "post_mean_share": mean_or_nan(post, "first_mile_share"),
            "post_minus_pre_share": mean_or_nan(post, "first_mile_share") - mean_or_nan(pre, "first_mile_share"),
            "key_regression_term": "post_policy:cbd_related in first_mile_share model",
            "key_coef": first_coef,
            "pvalue": first_p,
            "interpretation": classify_evidence(first_coef, first_p),
        },
        {
            "question": "Did ride-hailing substitute for transit into the CBD?",
            "proxy": "No individual transit linkage; use CBD relation, near-transit shares, and fare/count patterns only",
            "pre_mean_share": np.nan,
            "post_mean_share": np.nan,
            "post_minus_pre_share": np.nan,
            "key_regression_term": "Not directly identified without transit ridership or linked rider data",
            "key_coef": np.nan,
            "pvalue": np.nan,
            "interpretation": "ambiguous with current HVFHV-only proxy",
        },
        {
            "question": "Did CBD-related ride-hailing prices rise?",
            "proxy": "reconstructed total passenger cost from HVFHV fare components",
            "pre_mean_share": np.nan,
            "post_mean_share": np.nan,
            "post_minus_pre_share": np.nan,
            "key_regression_term": "post_policy:cbd_related in log total passenger cost model",
            "key_coef": fare_coef,
            "pvalue": fare_p,
            "interpretation": classify_evidence(fare_coef, fare_p),
        },
        {
            "question": "Current proximity source",
            "proxy": proximity_source,
            "pre_mean_share": np.nan,
            "post_mean_share": np.nan,
            "post_minus_pre_share": np.nan,
            "key_regression_term": "Data-quality note",
            "key_coef": np.nan,
            "pvalue": np.nan,
            "interpretation": (
                "coarse hub-zone proxy; add taxi_zone_transit_proximity.csv for exact subway-distance bands"
                if proximity_source == "manual_major_hub_zone_proxy"
                else "user-supplied station proximity crosswalk"
            ),
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "transit_ridehail_interpretation_summary.csv", index=False)
    return out


def write_markdown_summary(
    audit: pd.DataFrame,
    request_list: pd.DataFrame,
    interpretation: pd.DataFrame,
    proximity_source: str,
    n_rows: int,
    fare_rows: int,
) -> None:
    present = audit[audit["present"] == True]["data_item"].tolist()
    missing = audit[audit["present"] == False]["data_item"].tolist()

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

    text = f"""# Transit and Ride-Hailing Proxy Extension

## What was added

- New independent script: `proj/transit_ridehail_analysis.py`
- Figures: `outputs/transit_ridehail/`
- Tables: `outputs/tables/`
- Input guide for future transit files: `proj/transit_inputs/README_transit_inputs.md`

The script reads the existing cleaned HVFHV sample from `proj/project_outputs_four_month/clean_hvfhv_four_month.csv` and focuses on the short-run launch window, December 2024 plus January 2025.

## Proxy definitions

- `first_mile_proxy`: ride-hailing dropoff near a transit station or hub, consistent with ride-hailing -> transit.
- `last_mile_proxy`: ride-hailing pickup near a transit station or hub, consistent with transit -> ride-hailing.
- `cbd_inbound`: pickup outside CBD and dropoff inside CBD.
- `cbd_outbound`: pickup inside CBD and dropoff outside CBD.
- `within_cbd`: both endpoints inside CBD.
- `outside_cbd` / `non_cbd`: neither endpoint inside CBD.

Current proximity source: `{proximity_source}`.

If this says `manual_major_hub_zone_proxy`, the current run is a coarse TLC-zone hub proxy, not a complete station-distance analysis. It is useful for a first pass, but it should be replaced with `proj/transit_inputs/taxi_zone_transit_proximity.csv` when station locations and taxi-zone geometry are available.

## Identification boundary

This analysis cannot prove that the same person transferred between subway/bus and Uber/Lyft. The HVFHV trip records contain trip time, pickup/dropoff taxi zones, provider, distance, and fare components, but no rider identifier and no linked transit tap. The results are spatial and temporal proximity proxies.

If station ridership is added, the next step is aggregate complementarity: compare subway station entries/exits with nearby ride-hailing pickups/dropoffs by date-hour and station area. If only station locations are added, the proxy analysis can still become much stronger through exact distance bands.

## Current run

- Short-run HVFHV rows used: {n_rows:,}
- Fare-analysis rows used: {fare_rows:,}
- Present local data: {', '.join(present) if present else 'none detected'}
- Missing transit-linkage data: {', '.join(missing) if missing else 'none detected'}

## Main interpretation

{chr(10).join(interp_lines)}

## Key outputs

- `outputs/tables/transit_ridehail_daily_proxy_counts.csv`
- `outputs/tables/transit_ridehail_by_provider.csv`
- `outputs/tables/transit_ridehail_by_peak_offpeak.csv`
- `outputs/tables/transit_ridehail_by_cbd_relation.csv`
- `outputs/tables/transit_ridehail_regression_key_coefficients.csv`
- `outputs/tables/fare_regression_key_coefficients.csv`
- `outputs/tables/transit_ridehail_interpretation_summary.csv`
- `outputs/transit_ridehail/fig_daily_first_last_proxy_counts.png`
- `outputs/transit_ridehail/fig_first_last_proxy_share_over_time.png`
- `outputs/transit_ridehail/fig_event_study_first_last_proxy_counts.png`
- `outputs/transit_ridehail/fig_event_study_first_last_proxy_shares.png`
- `outputs/transit_ridehail/fig_fare_total_cost_by_cbd_relation.png`

## Data request list

{chr(10).join(req_lines)}

## Next step

Create `proj/transit_inputs/taxi_zone_transit_proximity.csv` with at least:

```csv
LocationID,near_subway_025mi,near_subway_050mi,near_major_transit_hub,transit_hub_name,nearest_subway_distance_mi
```

Then rerun:

```bash
python3 proj/transit_ridehail_analysis.py
```
"""
    SUMMARY_MD_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    config = load_config()
    df = load_clean_hvfhv()
    crosswalk, proximity_source = build_proximity_crosswalk(df)
    df = add_transit_proxy_variables(df, crosswalk)
    df.to_csv(TABLE_DIR / "clean_hvfhv_transit_proxy_short_run.csv", index=False)

    daily = build_daily_outputs(df)
    build_segment_outputs(df)
    panel = build_hourly_proxy_panel(df)
    proxy_key_coefs = run_proxy_regressions(panel)
    build_event_study_outputs(df, int(config.get("event_window_days", DEFAULT_EVENT_WINDOW_DAYS)))

    fare_df = construct_fare_variables(df)
    fare_df.to_csv(TABLE_DIR / "clean_hvfhv_fare_transit_proxy_short_run.csv", index=False)
    build_fare_outputs(fare_df)
    fare_key_coefs = run_fare_regressions(fare_df)

    audit = make_data_audit()
    request_list = make_data_request_list()
    interpretation = build_interpretation_summary(daily, proxy_key_coefs, fare_key_coefs, proximity_source)
    write_markdown_summary(audit, request_list, interpretation, proximity_source, len(df), len(fare_df))

    print_banner("Transit ride-hailing extension complete")
    print(f"Figures written to: {FIG_DIR}")
    print(f"Tables written to : {TABLE_DIR}")
    print(f"Summary written to: {SUMMARY_MD_PATH}")


if __name__ == "__main__":
    main()
