#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parent
EXTERNAL_DIR = ROOT / "external_controls"
OUTPUT_DIR = ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIG_DIR = OUTPUT_DIR / "transit_ridehail"
PROJECT_OUT = ROOT / "project_outputs_four_month"

AIR_JSON = EXTERNAL_DIR / "nyc_air_quality_open_meteo_2024_2026.json"
GAS_CSV = EXTERNAL_DIR / "fred_gasoline_ny_regular_APUS12A74714.csv"

AIR_SOURCE = "Open-Meteo Air Quality API, NYC coordinates, hourly us_aqi and pm2_5"
AIR_SOURCE_URL = "https://open-meteo.com/en/docs/air-quality-api"
GAS_SOURCE = "FRED/BLS APUS12A74714, New York-Newark-Jersey City regular gasoline price"
GAS_SOURCE_URL = "https://fred.stlouisfed.org/series/APUS12A74714"


def ensure_dirs() -> None:
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_air_quality() -> tuple[pd.DataFrame, pd.DataFrame]:
    with AIR_JSON.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    hourly = pd.DataFrame(data["hourly"])
    hourly["datetime"] = pd.to_datetime(hourly["time"], errors="coerce")
    hourly["date"] = hourly["datetime"].dt.floor("D")
    hourly["us_aqi"] = pd.to_numeric(hourly["us_aqi"], errors="coerce")
    hourly["pm2_5"] = pd.to_numeric(hourly["pm2_5"], errors="coerce")
    daily = (
        hourly.dropna(subset=["date"])
        .groupby("date", as_index=False)
        .agg(air_quality_index=("us_aqi", "mean"), pm25=("pm2_5", "mean"))
    )
    daily["pollution_high_indicator"] = (
        daily["air_quality_index"] >= daily["air_quality_index"].quantile(0.75)
    ).astype(int)
    daily["month"] = daily["date"].dt.strftime("%Y-%m")

    monthly = (
        daily.groupby("month", as_index=False)
        .agg(
            air_quality_index=("air_quality_index", "mean"),
            pm25=("pm25", "mean"),
            pollution_high_days=("pollution_high_indicator", "sum"),
            air_quality_days=("date", "size"),
        )
    )
    monthly["pollution_high_indicator"] = (
        monthly["air_quality_index"] >= monthly["air_quality_index"].quantile(0.75)
    ).astype(int)
    return daily, monthly


def load_gasoline_prices() -> pd.DataFrame:
    gas = pd.read_csv(GAS_CSV)
    value_col = [c for c in gas.columns if c != "observation_date"][0]
    gas["date"] = pd.to_datetime(gas["observation_date"], errors="coerce")
    gas["month"] = gas["date"].dt.strftime("%Y-%m")
    gas["gasoline_price"] = pd.to_numeric(gas[value_col], errors="coerce")
    gas = gas.dropna(subset=["month", "gasoline_price"]).sort_values("date")
    gas["gasoline_price_change"] = gas["gasoline_price"].diff()
    return gas[["month", "gasoline_price", "gasoline_price_change"]]


def build_external_controls() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    air_daily, air_monthly = load_air_quality()
    gas_monthly = load_gasoline_prices()
    monthly = air_monthly.merge(gas_monthly, on="month", how="left")
    daily = air_daily.merge(gas_monthly, on="month", how="left")

    daily.to_csv(TABLE_DIR / "external_controls_daily.csv", index=False)
    monthly.to_csv(TABLE_DIR / "external_controls_monthly.csv", index=False)
    pd.DataFrame(
        [
            {
                "dataset": "air_quality",
                "source": AIR_SOURCE,
                "source_url": AIR_SOURCE_URL,
                "raw_path": str(AIR_JSON),
                "frequency_raw": "hourly",
                "frequency_used": "daily and monthly",
            },
            {
                "dataset": "gasoline_price",
                "source": GAS_SOURCE,
                "source_url": GAS_SOURCE_URL,
                "raw_path": str(GAS_CSV),
                "frequency_raw": "monthly",
                "frequency_used": "monthly, merged to daily by month",
            },
        ]
    ).to_csv(TABLE_DIR / "external_controls_sources.csv", index=False)
    return daily, monthly, gas_monthly


def merge_monthly_panel(external_monthly: pd.DataFrame) -> pd.DataFrame:
    panel_path = TABLE_DIR / "monthly_mode_panel.csv"
    panel = pd.read_csv(panel_path)
    drop_cols = [
        "air_quality_index",
        "pm25",
        "pollution_high_days",
        "air_quality_days",
        "pollution_high_indicator",
        "gasoline_price",
        "gasoline_price_change",
    ]
    panel = panel.drop(columns=[c for c in drop_cols if c in panel.columns])
    out = panel.merge(external_monthly, on="month", how="left")
    out.to_csv(panel_path, index=False)
    out.to_csv(TABLE_DIR / "monthly_mode_panel_with_external_controls.csv", index=False)
    return out


def add_daily_controls(df: pd.DataFrame, daily_controls: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["trip_date"] = pd.to_datetime(out["trip_date"], errors="coerce").dt.floor("D")
    daily = daily_controls.rename(columns={"date": "trip_date"})
    return out.merge(
        daily[
            [
                "trip_date",
                "air_quality_index",
                "pm25",
                "pollution_high_indicator",
                "gasoline_price",
                "gasoline_price_change",
            ]
        ],
        on="trip_date",
        how="left",
    )


def pct_from_logpoint(coef: float) -> float:
    return 100.0 * (math.exp(float(coef)) - 1.0)


def regression_row(model_name: str, result, term: str, n: int, note: str) -> dict[str, object]:
    return {
        "model": model_name,
        "term": term,
        "coef": float(result.params.get(term, float("nan"))),
        "se": float(result.bse.get(term, float("nan"))),
        "pvalue": float(result.pvalues.get(term, float("nan"))),
        "nobs": int(n),
        "percent_effect": pct_from_logpoint(result.params.get(term, float("nan"))) if "log" in model_name and "cbd_related" in term else float("nan"),
        "note": note,
    }


def run_external_control_regressions(daily_controls: pd.DataFrame, monthly_panel: pd.DataFrame) -> pd.DataFrame:
    clean = pd.read_csv(PROJECT_OUT / "clean_hvfhv_four_month.csv")
    speed = add_daily_controls(clean, daily_controls)
    speed["post_policy"] = pd.to_numeric(speed["post_policy"], errors="coerce").fillna(0).astype(int)
    speed["cbd_related"] = pd.to_numeric(speed["cbd_related"], errors="coerce").fillna(0).astype(int)
    speed["log_speed"] = speed["speed_mph_w"].where(speed["speed_mph_w"] > 0).map(math.log)
    speed = speed.dropna(subset=["log_speed", "air_quality_index", "gasoline_price", "hour", "dow", "provider"])
    speed_model = smf.ols(
        "log_speed ~ post_policy * cbd_related + air_quality_index + gasoline_price + C(hour) + C(dow) + C(provider)",
        data=speed,
    ).fit(cov_type="HC1")
    speed_short = speed[pd.to_numeric(speed["window_short_run_launch"], errors="coerce") == 1].copy()
    speed_short["short_run_post"] = pd.to_numeric(speed_short["short_run_post"], errors="coerce").fillna(0).astype(int)
    speed_short_model = smf.ols(
        "log_speed ~ short_run_post * cbd_related + air_quality_index + gasoline_price + C(hour) + C(dow) + C(provider)",
        data=speed_short,
    ).fit(cov_type="HC1")

    panel = pd.read_csv(PROJECT_OUT / "daily_hour_panel_four_month.csv")
    demand = add_daily_controls(panel, daily_controls)
    demand["post_policy"] = pd.to_numeric(demand["post_policy"], errors="coerce").fillna(0).astype(int)
    demand["cbd_related"] = pd.to_numeric(demand["cbd_related"], errors="coerce").fillna(0).astype(int)
    demand = demand.dropna(subset=["log_trip_count", "air_quality_index", "gasoline_price", "hour", "dow", "provider"])
    demand_model = smf.ols(
        "log_trip_count ~ post_policy * cbd_related + air_quality_index + gasoline_price + C(hour) + C(dow) + C(provider)",
        data=demand,
    ).fit(cov_type="HC1")
    demand_short = demand[pd.to_numeric(demand["window_short_run_launch"], errors="coerce") == 1].copy()
    demand_short["short_run_post"] = pd.to_numeric(demand_short["short_run_post"], errors="coerce").fillna(0).astype(int)
    demand_short_model = smf.ols(
        "log_trip_count ~ short_run_post * cbd_related + air_quality_index + gasoline_price + C(hour) + C(dow) + C(provider)",
        data=demand_short,
    ).fit(cov_type="HC1")

    comparable = monthly_panel[monthly_panel.get("all_modes_available", False) == True].copy()
    post_2025 = monthly_panel[monthly_panel["month"].isin(["2025-01", "2025-02", "2025-03", "2025-04"])].copy()
    rows: list[dict[str, object]] = [
        regression_row(
            "short_run_log_speed_with_external_controls",
            speed_short_model,
            "short_run_post:cbd_related",
            len(speed_short),
            "Short-run Dec 2024 vs Jan 2025 robustness model; gasoline price is monthly and therefore low-frequency in this two-month window.",
        ),
        regression_row(
            "short_run_log_count_with_external_controls",
            demand_short_model,
            "short_run_post:cbd_related",
            len(demand_short),
            "Short-run daily-hour count robustness model with air quality and monthly gasoline price controls.",
        ),
        regression_row(
            "log_speed_with_external_controls",
            speed_model,
            "post_policy:cbd_related",
            len(speed),
            "All four core HVFHV months; controls include NYC air quality and NY metro gasoline price.",
        ),
        regression_row(
            "log_speed_with_external_controls",
            speed_model,
            "air_quality_index",
            len(speed),
            "Daily Open-Meteo U.S. AQI, averaged from hourly NYC-coordinate data.",
        ),
        regression_row(
            "log_speed_with_external_controls",
            speed_model,
            "gasoline_price",
            len(speed),
            "Monthly FRED/BLS NY metro regular gasoline price merged to trips by month.",
        ),
        regression_row(
            "log_count_with_external_controls",
            demand_model,
            "post_policy:cbd_related",
            len(demand),
            "Daily-hour panel count model with the same external controls.",
        ),
        regression_row(
            "log_count_with_external_controls",
            demand_model,
            "air_quality_index",
            len(demand),
            "Daily Open-Meteo U.S. AQI, averaged from hourly NYC-coordinate data.",
        ),
        regression_row(
            "log_count_with_external_controls",
            demand_model,
            "gasoline_price",
            len(demand),
            "Monthly FRED/BLS NY metro regular gasoline price merged to daily-hour panel by month.",
        ),
        {
            "model": "monthly_mode_panel_external_controls",
            "term": "post_2025_cbd_ridehail_below_baseline_months",
            "coef": float((post_2025["monthly_cbd_ridehail_index_sampled"] < 100).sum()),
            "se": float("nan"),
            "pvalue": float("nan"),
            "nobs": int(len(post_2025)),
            "percent_effect": float("nan"),
            "note": "Count of available 2025 post-policy months where sampled CBD ride-hailing is below Jan 2024 baseline.",
        },
        {
            "model": "monthly_mode_panel_external_controls",
            "term": "post_2025_subway_above_baseline_months",
            "coef": float((post_2025["subway_index"] > 100).sum()),
            "se": float("nan"),
            "pvalue": float("nan"),
            "nobs": int(len(post_2025)),
            "percent_effect": float("nan"),
            "note": "Count of available 2025 post-policy months where subway ridership is above Jan 2024 baseline.",
        },
        {
            "model": "monthly_mode_panel_external_controls",
            "term": "comparable_months_with_external_controls",
            "coef": float(len(comparable)),
            "se": float("nan"),
            "pvalue": float("nan"),
            "nobs": int(len(monthly_panel)),
            "percent_effect": float("nan"),
            "note": "Monthly observations with ride-hailing, subway, air-quality, and gasoline-price controls available.",
        },
    ]
    results = pd.DataFrame(rows)
    results.to_csv(TABLE_DIR / "external_controls_results.csv", index=False)

    demand.to_csv(TABLE_DIR / "external_controls_daily_hour_panel.csv", index=False)
    return results


def plot_external_controls(monthly: pd.DataFrame, results: pd.DataFrame) -> None:
    plot_df = monthly.copy()
    plot_df["month_start"] = pd.to_datetime(plot_df["month"] + "-01", errors="coerce")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df["month_start"], plot_df["air_quality_index"], marker="o", label="Monthly AQI")
    ax.plot(plot_df["month_start"], plot_df["pm25"], marker="s", label="Monthly PM2.5")
    ax.axvline(pd.Timestamp("2025-01-05"), color="black", linestyle="--", linewidth=1)
    ax.set_title("NYC air-quality controls")
    ax.set_ylabel("Index / concentration")
    ax.set_xlabel("Month")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(FIG_DIR / "fig_air_quality_trend.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df["month_start"], plot_df["gasoline_price"], marker="o", color="#d27b31", label="Gasoline price")
    ax.axvline(pd.Timestamp("2025-01-05"), color="black", linestyle="--", linewidth=1)
    ax.set_title("NY metro gasoline price")
    ax.set_ylabel("Dollars per gallon")
    ax.set_xlabel("Month")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(FIG_DIR / "fig_gasoline_price_trend.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    key = results[results["term"] == "post_policy:cbd_related"].copy()
    key["label"] = key["model"].map(
        {
            "log_speed_with_external_controls": "Speed",
            "log_count_with_external_controls": "Demand",
        }
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#2d60a1", "#d27b31"]
    ax.bar(key["label"], key["percent_effect"], color=colors[: len(key)])
    ax.axhline(0, color="gray", linewidth=1)
    for idx, value in enumerate(key["percent_effect"]):
        ax.text(idx, value + (0.5 if value >= 0 else -0.5), f"{value:+.1f}%", ha="center", va="bottom" if value >= 0 else "top")
    ax.set_ylabel("Percent effect")
    ax.set_title("Post x CBD estimates with external controls")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(FIG_DIR / "fig_external_controls_coefficients.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    daily, monthly_controls, _gas = build_external_controls()
    monthly_panel = merge_monthly_panel(monthly_controls)
    results = run_external_control_regressions(daily, monthly_panel)
    plot_external_controls(monthly_panel, results)

    speed = results[(results["model"] == "log_speed_with_external_controls") & (results["term"] == "post_policy:cbd_related")].iloc[0]
    demand = results[(results["model"] == "log_count_with_external_controls") & (results["term"] == "post_policy:cbd_related")].iloc[0]
    speed_short = results[(results["model"] == "short_run_log_speed_with_external_controls") & (results["term"] == "short_run_post:cbd_related")].iloc[0]
    demand_short = results[(results["model"] == "short_run_log_count_with_external_controls") & (results["term"] == "short_run_post:cbd_related")].iloc[0]
    print("[OK] external data loaded")
    print("[OK] regressions updated")
    print(f"[INFO] short-run controlled speed post x CBD effect: {speed_short['percent_effect']:+.1f}% (p={speed_short['pvalue']:.3g})")
    print(f"[INFO] short-run controlled demand post x CBD effect: {demand_short['percent_effect']:+.1f}% (p={demand_short['pvalue']:.3g})")
    print(f"[INFO] controlled speed post x CBD effect: {speed['percent_effect']:+.1f}% (p={speed['pvalue']:.3g})")
    print(f"[INFO] controlled demand post x CBD effect: {demand['percent_effect']:+.1f}% (p={demand['pvalue']:.3g})")
    print(f"[INFO] monthly panel rows with external controls: {monthly_panel['air_quality_index'].notna().sum()}")


if __name__ == "__main__":
    main()
