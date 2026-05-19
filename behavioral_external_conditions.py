#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parent
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "transit_ridehail"


def pct_from_logpoint(coef: float) -> float:
    return 100.0 * (math.exp(float(coef)) - 1.0)


def add_environment_buckets(df: pd.DataFrame, col: str = "air_quality_index") -> pd.DataFrame:
    out = df.copy()
    labels = ["low_aqi", "medium_aqi", "high_aqi"]
    out["environment_bucket"] = pd.qcut(out[col], q=3, labels=labels, duplicates="drop")
    out["bad_environment_indicator"] = (out["environment_bucket"].astype(str) == "high_aqi").astype(int)
    return out


def run_models() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_panel = pd.read_csv(TABLE_DIR / "external_controls_daily_hour_panel.csv")
    monthly = pd.read_csv(TABLE_DIR / "monthly_mode_panel.csv")
    daily_controls = pd.read_csv(TABLE_DIR / "external_controls_daily.csv")

    daily_panel["trip_date"] = pd.to_datetime(daily_panel["trip_date"], errors="coerce")
    daily_controls["date"] = pd.to_datetime(daily_controls["date"], errors="coerce")
    daily_panel = add_environment_buckets(daily_panel)
    daily_controls = add_environment_buckets(daily_controls)
    daily_panel["short_run_post"] = pd.to_numeric(daily_panel["short_run_post"], errors="coerce").fillna(0).astype(int)
    daily_panel["cbd_related"] = pd.to_numeric(daily_panel["cbd_related"], errors="coerce").fillna(0).astype(int)
    daily_panel["trip_count"] = pd.to_numeric(daily_panel["trip_count"], errors="coerce")
    daily_panel["log_trip_count"] = pd.to_numeric(daily_panel["log_trip_count"], errors="coerce")

    short = daily_panel[pd.to_numeric(daily_panel["window_short_run_launch"], errors="coerce") == 1].dropna(
        subset=["log_trip_count", "bad_environment_indicator", "gasoline_price", "hour", "dow", "provider"]
    )
    triple = smf.ols(
        "log_trip_count ~ short_run_post * cbd_related * bad_environment_indicator + gasoline_price + C(hour) + C(dow) + C(provider)",
        data=short,
    ).fit(cov_type="HC1")

    daily_totals = (
        daily_panel.groupby("trip_date", as_index=False)
        .agg(
            total_ridehail_count=("trip_count", "sum"),
            cbd_ridehail_count=("trip_count", lambda s: s[daily_panel.loc[s.index, "cbd_related"] == 1].sum()),
            mean_speed_mph=("median_speed_mph", "mean"),
            air_quality_index=("air_quality_index", "mean"),
            pm25=("pm25", "mean"),
            pollution_high_indicator=("pollution_high_indicator", "max"),
            gasoline_price=("gasoline_price", "mean"),
            dow=("dow", "first"),
        )
    )
    daily_totals = add_environment_buckets(daily_totals)
    daily_totals["log_total_ridehail_count"] = daily_totals["total_ridehail_count"].where(
        daily_totals["total_ridehail_count"] > 0
    ).map(math.log)
    behavior = smf.ols(
        "log_total_ridehail_count ~ C(environment_bucket) + gasoline_price + C(dow)",
        data=daily_totals.dropna(subset=["log_total_ridehail_count", "environment_bucket", "gasoline_price", "dow"]),
    ).fit(cov_type="HC1")

    monthly = monthly.copy()
    monthly["month_start"] = pd.to_datetime(monthly["month"] + "-01", errors="coerce")
    monthly["year"] = monthly["month_start"].dt.year
    monthly["month_num"] = monthly["month_start"].dt.month
    monthly["mode_gap"] = pd.to_numeric(monthly["subway_minus_cbd_ridehail_index_gap"], errors="coerce")
    monthly_model_df = monthly.dropna(subset=["mode_gap", "air_quality_index", "gasoline_price", "year"]).copy()
    mode_model = smf.ols(
        "mode_gap ~ air_quality_index + gasoline_price + C(year)",
        data=monthly_model_df,
    ).fit(cov_type="HC1")

    monthly["gas_price_quartile"] = pd.qcut(
        monthly["gasoline_price"],
        q=4,
        labels=["Q1_low_gas", "Q2", "Q3", "Q4_high_gas"],
        duplicates="drop",
    )
    monthly["environment_bucket"] = pd.qcut(
        monthly["air_quality_index"],
        q=3,
        labels=["low_aqi", "medium_aqi", "high_aqi"],
        duplicates="drop",
    )

    rows: list[dict[str, object]] = []

    def add_result(model: str, term: str, result, note: str, percent: bool = False) -> None:
        coef = float(result.params.get(term, float("nan")))
        rows.append(
            {
                "model": model,
                "term": term,
                "coef": coef,
                "se": float(result.bse.get(term, float("nan"))),
                "pvalue": float(result.pvalues.get(term, float("nan"))),
                "nobs": int(result.nobs),
                "percent_effect": pct_from_logpoint(coef) if percent else float("nan"),
                "note": note,
            }
        )

    add_result(
        "triple_difference_count_bad_environment",
        "short_run_post:cbd_related:bad_environment_indicator",
        triple,
        "Rain/precipitation is not available in existing local controls; high-AQI days are used as the bad-environment proxy.",
        percent=True,
    )
    add_result(
        "triple_difference_count_bad_environment",
        "short_run_post:cbd_related",
        triple,
        "Baseline short-run post x CBD count effect when bad-environment indicator is zero.",
        percent=True,
    )
    for term in [
        "C(environment_bucket)[T.medium_aqi]",
        "C(environment_bucket)[T.high_aqi]",
        "gasoline_price",
    ]:
        add_result(
            "daily_total_ridehail_behavior",
            term,
            behavior,
            "Daily total sampled ride-hailing count model with AQI buckets and gasoline price.",
            percent=term.startswith("C(environment_bucket)"),
        )
    for term in ["air_quality_index", "gasoline_price"]:
        add_result(
            "monthly_mode_substitution_gap",
            term,
            mode_model,
            "Outcome is subway_index - CBD_ridehail_index; model includes year fixed effects and only comparable months.",
            percent=False,
        )
    rows.append(
        {
            "model": "data_availability",
            "term": "rain_variable_available",
            "coef": 0.0,
            "se": float("nan"),
            "pvalue": float("nan"),
            "nobs": 0,
            "percent_effect": float("nan"),
            "note": "No rain or precipitation variable exists in the current local data; no new data were downloaded.",
        }
    )

    results = pd.DataFrame(rows)
    results.to_csv(TABLE_DIR / "behavioral_external_conditions_results.csv", index=False)

    bucket_summary = (
        daily_totals.groupby("environment_bucket", observed=True, as_index=False)
        .agg(
            days=("trip_date", "nunique"),
            avg_total_ridehail_count=("total_ridehail_count", "mean"),
            avg_cbd_ridehail_count=("cbd_ridehail_count", "mean"),
            avg_speed_mph=("mean_speed_mph", "mean"),
            avg_air_quality_index=("air_quality_index", "mean"),
        )
    )
    bucket_summary.to_csv(TABLE_DIR / "behavioral_environment_bucket_summary.csv", index=False)

    gas_summary = (
        monthly.dropna(subset=["gas_price_quartile"])
        .groupby("gas_price_quartile", observed=True, as_index=False)
        .agg(
            months=("month", "nunique"),
            avg_gasoline_price=("gasoline_price", "mean"),
            avg_mode_gap=("mode_gap", "mean"),
            avg_subway_index=("subway_index", "mean"),
            avg_cbd_ridehail_index=("monthly_cbd_ridehail_index_sampled", "mean"),
        )
    )
    gas_summary.to_csv(TABLE_DIR / "behavioral_gas_quartile_summary.csv", index=False)
    monthly_model_df.to_csv(TABLE_DIR / "behavioral_mode_gap_model_data.csv", index=False)
    return results, bucket_summary, gas_summary


def make_figures(results: pd.DataFrame, bucket_summary: pd.DataFrame, gas_summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(bucket_summary["environment_bucket"].astype(str), bucket_summary["avg_total_ridehail_count"], color="#2d60a1")
    ax.set_title("Ride-hailing usage by environmental condition")
    ax.set_ylabel("Average sampled daily trips")
    ax.set_xlabel("AQI bucket")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(FIG_DIR / "fig_behavior_weather_counts.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    plot_df = gas_summary.dropna(subset=["avg_mode_gap"]).copy()
    ax.bar(plot_df["gas_price_quartile"].astype(str), plot_df["avg_mode_gap"], color="#d27b31")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_title("Mode gap by gasoline-price quartile")
    ax.set_ylabel("Subway index - CBD ride-hailing index")
    ax.set_xlabel("Gas price quartile")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(FIG_DIR / "fig_behavior_gas_mode_gap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    triple = results[
        (results["model"] == "triple_difference_count_bad_environment")
        & (results["term"] == "short_run_post:cbd_related:bad_environment_indicator")
    ].iloc[0]
    mode_terms = results[results["model"] == "monthly_mode_substitution_gap"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(["Post x CBD x high AQI"], [triple["percent_effect"]], color="#4c78a8")
    axes[0].axhline(0, color="gray", linewidth=1)
    axes[0].set_title("Policy x environment interaction")
    axes[0].set_ylabel("Percent count effect")
    axes[0].grid(True, axis="y", alpha=0.25)
    labels = ["AQI", "Gas price"]
    axes[1].bar(labels, mode_terms["coef"], color=["#2d60a1", "#d27b31"])
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set_title("Mode-gap model coefficients")
    axes[1].set_ylabel("Index points")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.savefig(FIG_DIR / "fig_behavior_policy_environment.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results, bucket_summary, gas_summary = run_models()
    make_figures(results, bucket_summary, gas_summary)
    triple = results[
        (results["model"] == "triple_difference_count_bad_environment")
        & (results["term"] == "short_run_post:cbd_related:bad_environment_indicator")
    ].iloc[0]
    mode_gas = results[
        (results["model"] == "monthly_mode_substitution_gap")
        & (results["term"] == "gasoline_price")
    ].iloc[0]
    print("[OK] behavioral external-condition models updated")
    print(f"[INFO] rain variable available: no; high-AQI proxy used")
    print(f"[INFO] triple-difference high-AQI effect: {triple['percent_effect']:+.1f}% (p={triple['pvalue']:.3g})")
    print(f"[INFO] mode-gap gasoline coefficient: {mode_gas['coef']:+.2f} index points (p={mode_gas['pvalue']:.3g})")


if __name__ == "__main__":
    main()
