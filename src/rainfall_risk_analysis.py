
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

RAINFALL_FILE = PROCESSED_DIR / "climate_pr_monthly.csv"
CDD_FILE = PROCESSED_DIR / "climate_cdd_monthly.csv"
CWD_FILE = PROCESSED_DIR / "climate_cwd_monthly.csv"

OUTPUT_FILE = PROCESSED_DIR / "rainfall_risk_analysis.csv"

BASELINE_START = 1991
BASELINE_END = 2020

SEASONS = {
    "long_rains": [3, 4, 5],
    "short_rains": [10, 11, 12],
}


def load_monthly_data(path, value_column):
    """Load and validate one county-level monthly climate indicator."""
    df = pd.read_csv(path)

    required = {"county", "year", "month", value_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    df = df[["county", "year", "month", value_column]].copy()

    df["county"] = df["county"].astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="raise").astype(int)
    df[value_column] = pd.to_numeric(
        df[value_column], errors="raise"
    )

    df = df[df["county"].isin(["Machakos", "Murang'a"])]

    if df.duplicated(["county", "year", "month"]).any():
        raise ValueError(
            f"Duplicate county-year-month rows in {path.name}"
        )

    if value_column == "pr" and df[value_column].isna().any():
     raise ValueError(
        f"Missing rainfall values in {path.name}; "
        "seasonal rainfall totals cannot be trusted."
    )

    return df


def build_seasonal_records():
    """Build seasonal rainfall totals and reported monthly spell indicators."""
    rainfall = load_monthly_data(RAINFALL_FILE, "pr")
    cdd = load_monthly_data(CDD_FILE, "cdd")
    cwd = load_monthly_data(CWD_FILE, "cwd")

    monthly = rainfall.merge(
        cdd,
        on=["county", "year", "month"],
        how="outer",
        validate="one_to_one",
        indicator="_cdd_merge",
    )

    if not (monthly["_cdd_merge"] == "both").all():
        raise ValueError("Rainfall and CDD records do not match.")

    monthly = monthly.drop(columns="_cdd_merge")

    monthly = monthly.merge(
        cwd,
        on=["county", "year", "month"],
        how="outer",
        validate="one_to_one",
        indicator="_cwd_merge",
    )

    if not (monthly["_cwd_merge"] == "both").all():
        raise ValueError("Rainfall and CWD records do not match.")

    monthly = monthly.drop(columns="_cwd_merge")

    records = []

    for (county, year), group in monthly.groupby(["county", "year"]):
        for season, months in SEASONS.items():
            selected = group[group["month"].isin(months)].copy()

            if len(selected) != len(months):
                continue

            if set(selected["month"]) != set(months):
                continue

            records.append({
                "county": county,
                "year": int(year),
                "season": season,
                "rainfall_total_mm": selected["pr"].sum(),
                "months_recorded": int(selected["month"].nunique()),

                # These are monthly indicators, not a verified
                # longest spell calculated across the whole season.
                "max_monthly_cdd_indicator_days": (
    selected["cdd"].max()
    if selected["cdd"].notna().any()
    else float("nan")
),
"max_monthly_cwd_indicator_days": (
    selected["cwd"].max()
    if selected["cwd"].notna().any()
    else float("nan")
),
            })

    result = pd.DataFrame(records)

    if result.empty:
        raise ValueError("No complete county-season records were produced.")

    if result.duplicated(["county", "year", "season"]).any():
        raise ValueError("Duplicate county-year-season records were produced.")

    return result


def add_rainfall_reference_flags(df):
    """Compare seasonal rainfall with the 1991–2020 county-season baseline."""
    baseline = df[
        df["year"].between(BASELINE_START, BASELINE_END)
    ].copy()

    if baseline.empty:
        raise ValueError("No rainfall data available for the baseline period.")

    climatology = (
        baseline.groupby(["county", "season"])["rainfall_total_mm"]
        .agg(
            baseline_years="count",
            baseline_mean_mm="mean",
            baseline_median_mm="median",
            baseline_std_mm="std",
            baseline_p20_mm=lambda values: values.quantile(0.20),
            baseline_p80_mm=lambda values: values.quantile(0.80),
        )
        .reset_index()
    )

    expected_groups = df[["county", "season"]].drop_duplicates()
    climatology_groups = climatology[["county", "season"]].drop_duplicates()

    if len(expected_groups.merge(
        climatology_groups,
        on=["county", "season"],
        how="left",
        indicator=True,
    ).query("_merge != 'both'")):
        raise ValueError("A county-season group has no baseline.")

    df = df.merge(
        climatology,
        on=["county", "season"],
        how="left",
        validate="many_to_one",
    )

    df["rainfall_anomaly_mm"] = (
        df["rainfall_total_mm"] - df["baseline_mean_mm"]
    )

    df["rainfall_anomaly_pct"] = (
        df["rainfall_anomaly_mm"] / df["baseline_mean_mm"] * 100
    )

    # These are percentile-based screening flags, not crop-failure
    # predictions or official drought classifications.
    df["below_baseline_p20"] = (
        df["rainfall_total_mm"] < df["baseline_p20_mm"]
    )

    df["above_baseline_p80"] = (
        df["rainfall_total_mm"] > df["baseline_p80_mm"]
    )

    return df


def main():
    print("RAINFALL RISK ANALYSIS")
    print("======================")

    result = build_seasonal_records()
    result = add_rainfall_reference_flags(result)

    result = result.sort_values(
        ["county", "year", "season"]
    ).reset_index(drop=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print(f"Records produced: {len(result)}")
    print(f"Years covered: {result['year'].min()}–{result['year'].max()}")
    print(
        f"Rainfall reference period: "
        f"{BASELINE_START}–{BASELINE_END}"
    )

    print("\nSeasonal rainfall and reported monthly indicators:")
    summary = (
        result.groupby(["county", "season"])
        .agg(
            mean_rainfall_mm=("rainfall_total_mm", "mean"),
            mean_max_monthly_cdd=(
                "max_monthly_cdd_indicator_days", "mean"
            ),
            mean_max_monthly_cwd=(
                "max_monthly_cwd_indicator_days", "mean"
            ),
            years_available=("year", "nunique"),
            below_p20_count=("below_baseline_p20", "sum"),
            above_p80_count=("above_baseline_p80", "sum"),
        )
        .round(2)
    )
    print(summary.to_string())

    print("\nReference-period rainfall:")
    baseline_summary = (
        result[result["year"].between(BASELINE_START, BASELINE_END)]
        .groupby(["county", "season"])
        .agg(
            baseline_mean_mm=("baseline_mean_mm", "first"),
            baseline_p20_mm=("baseline_p20_mm", "first"),
            baseline_p80_mm=("baseline_p80_mm", "first"),
        )
        .round(2)
    )
    print(baseline_summary.to_string())

    print(f"\nSaved to: {OUTPUT_FILE}")
    print(
        "\nInterpretation: rainfall flags identify unusually low or high "
        "seasonal totals relative to 1991–2020. They do not directly "
        "predict crop failure. CDD/CWD columns retain monthly-indicator "
        "meaning and are not verified whole-season spell lengths."
    )


if __name__ == "__main__":
    main()
