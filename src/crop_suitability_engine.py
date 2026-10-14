
from pathlib import Path

import pandas as pd


# Project root: c-acais-ai/
ROOT = Path(__file__).resolve().parents[1]

CLIMATE_FILE = ROOT / "data" / "processed" / "climate_features_2012_2020.csv"
SOIL_FILE = ROOT / "data" / "raw" / "soil_muranga_machakos.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
RAINFALL_RISK_FILE = ROOT / "data" / "processed" / "rainfall_risk_analysis.csv"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "integrated_crop_suitability.csv"

# Preliminary weights: these are transparent heuristics, not trained parameters.
WEIGHTS = {
    "temperature": 0.40,
    "annual_rainfall": 0.30,
    "soil_ph": 0.30,
}

SEASONS = {
    "long_rains": "tas_long_rains",
    "short_rains": "tas_short_rains",
}


def load_inputs():
    """Load and validate the files required by the suitability engine."""
    climate = pd.read_csv(CLIMATE_FILE)
    soil = pd.read_csv(SOIL_FILE)
    crops = pd.read_csv(CROP_FILE)
    rainfall_risk = pd.read_csv(RAINFALL_RISK_FILE)

    required_climate = {
        "county", "year", "pr_annual",
        "tas_long_rains", "tas_short_rains",
    }
    required_soil = {"county", "ph"}
    required_crops = {
        "crop",
        "temp_opt_min", "temp_opt_max",
        "temp_abs_min", "temp_abs_max",
        "rainfall_opt_min", "rainfall_opt_max",
        "rainfall_abs_min", "rainfall_abs_max",
        "ph_opt_min", "ph_opt_max",
        "ph_abs_min", "ph_abs_max",
    }
    required_risk = {
        "county", "year", "season", "rainfall_total_mm",
        "rainfall_anomaly_pct",
        "below_baseline_p20", "above_baseline_p80",
    }

    checks = [
        ("climate", climate, required_climate),
        ("soil", soil, required_soil),
        ("crops", crops, required_crops),
        ("rainfall risk", rainfall_risk, required_risk),
    ]

    for name, frame, required in checks:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} file is missing required columns: {sorted(missing)}"
            )

    for column in [
        "year", "pr_annual",
        "tas_long_rains", "tas_short_rains",
    ]:
        climate[column] = pd.to_numeric(climate[column], errors="coerce")

    for column in ["year", "rainfall_total_mm", "rainfall_anomaly_pct"]:
        rainfall_risk[column] = pd.to_numeric(
            rainfall_risk[column], errors="coerce"
        )

    crop_numeric_columns = required_crops - {"crop"}
    for column in crop_numeric_columns:
        crops[column] = pd.to_numeric(crops[column], errors="coerce")

    soil["ph"] = pd.to_numeric(soil["ph"], errors="coerce")

    if crops["crop"].duplicated().any():
        duplicates = crops.loc[crops["crop"].duplicated(), "crop"].tolist()
        raise ValueError(f"Duplicate crop requirements found: {duplicates}")

    return climate, soil, crops, rainfall_risk


def score_range(value, optimal_min, optimal_max, absolute_min, absolute_max):
    """
    Score a measurement against an optimal and absolute range.

    100: inside optimal range
    50–99: between absolute and optimal ranges
    0: outside absolute range
    None: required data or valid ranges are missing
    """
    values = [value, optimal_min, optimal_max, absolute_min, absolute_max]

    if any(pd.isna(item) for item in values):
        return None

    if absolute_min > optimal_min or optimal_min > optimal_max:
        return None

    if optimal_max > absolute_max:
        return None

    if value < absolute_min or value > absolute_max:
        return 0.0

    if optimal_min <= value <= optimal_max:
        return 100.0

    if value < optimal_min:
        width = optimal_min - absolute_min
        if width <= 0:
            return 100.0
        return 50.0 + 49.0 * (value - absolute_min) / width

    width = absolute_max - optimal_max
    if width <= 0:
        return 100.0

    return 99.0 - 49.0 * (value - optimal_max) / width


def to_bool(value):
    """Safely interpret common boolean values read from CSV files."""
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {"true", "1", "yes"}


def get_rainfall_risk(row):
    """Describe the seasonal historical rainfall signal without scoring crops."""
    below = to_bool(row["below_baseline_p20"])
    above = to_bool(row["above_baseline_p80"])

    if below and above:
        return "CHECK_DATA", (
            "Both low and high rainfall flags are set; inspect the source data."
        )

    if below:
        return "LOW_RAINFALL_SIGNAL", (
            "Seasonal rainfall is below the historical 20th-percentile threshold."
        )

    if above:
        return "HIGH_RAINFALL_SIGNAL", (
            "Seasonal rainfall is above the historical 80th-percentile threshold."
        )

    return "WITHIN_REFERENCE_BAND", (
        "Seasonal rainfall is not flagged by the historical percentile thresholds."
    )


def main():
    climate, soil, crops, rainfall_risk = load_inputs()

    # Use the latest year available in both climate and rainfall-risk data.
    shared_years = (
        set(climate["year"].dropna().astype(int))
        & set(rainfall_risk["year"].dropna().astype(int))
    )

    if not shared_years:
        raise ValueError("No shared years exist between climate and rainfall-risk data.")

    latest_year = max(shared_years)

    climate_year = climate.loc[
        climate["year"] == latest_year
    ].copy()

    if climate_year.empty:
        raise ValueError(f"No climate records found for {latest_year}.")

    records = []

    for _, climate_row in climate_year.iterrows():
        county = climate_row["county"]

        county_soil = soil.loc[
            (soil["county"] == county) & soil["ph"].notna()
        ]

        if county_soil.empty:
            county_mean_ph = None
        else:
            county_mean_ph = county_soil["ph"].mean()

        for season, temperature_column in SEASONS.items():
            risk_rows = rainfall_risk.loc[
                (rainfall_risk["county"] == county)
                & (rainfall_risk["year"] == latest_year)
                & (rainfall_risk["season"] == season)
            ]

            if len(risk_rows) > 1:
                raise ValueError(
                    f"Duplicate rainfall-risk rows for {county}, "
                    f"{latest_year}, {season}."
                )

            if risk_rows.empty:
                risk_row = None
                seasonal_rainfall_total = None
                rainfall_anomaly_pct = None
                risk_flag = "NO_RISK_DATA"
                risk_note = "No matching seasonal rainfall-risk record was found."
            else:
                risk_row = risk_rows.iloc[0]
                seasonal_rainfall_total = risk_row["rainfall_total_mm"]
                rainfall_anomaly_pct = risk_row["rainfall_anomaly_pct"]
                risk_flag, risk_note = get_rainfall_risk(risk_row)

            for _, crop in crops.iterrows():
                temperature_score = score_range(
                    climate_row[temperature_column],
                    crop["temp_opt_min"],
                    crop["temp_opt_max"],
                    crop["temp_abs_min"],
                    crop["temp_abs_max"],
                )

                annual_rainfall_score = score_range(
                    climate_row["pr_annual"],
                    crop["rainfall_opt_min"],
                    crop["rainfall_opt_max"],
                    crop["rainfall_abs_min"],
                    crop["rainfall_abs_max"],
                )

                soil_ph_score = score_range(
                    county_mean_ph,
                    crop["ph_opt_min"],
                    crop["ph_opt_max"],
                    crop["ph_abs_min"],
                    crop["ph_abs_max"],
                )

                components = {
                    "temperature": temperature_score,
                    "annual_rainfall": annual_rainfall_score,
                    "soil_ph": soil_ph_score,
                }

                # Do not silently treat missing components as zero.
                if any(value is None for value in components.values()):
                    preliminary_score = None
                    score_status = "INCOMPLETE_INPUT"
                else:
                    preliminary_score = sum(
                        components[name] * WEIGHTS[name]
                        for name in WEIGHTS
                    )
                    score_status = "PRELIMINARY_SCREENING_ONLY"

                records.append({
                    "county": county,
                    "year": latest_year,
                    "season": season,
                    "crop": crop["crop"],
                    "temperature_c": climate_row[temperature_column],
                    "temperature_score": temperature_score,
                    "annual_rainfall_mm": climate_row["pr_annual"],
                    "annual_rainfall_score": annual_rainfall_score,
                    "county_mean_soil_ph": county_mean_ph,
                    "soil_ph_sample_count": len(county_soil),
                    "soil_ph_score": soil_ph_score,
                    "preliminary_score": preliminary_score,
                    "score_status": score_status,
                    "seasonal_rainfall_total_mm": seasonal_rainfall_total,
                    "seasonal_rainfall_anomaly_pct": rainfall_anomaly_pct,
                    "seasonal_rainfall_risk_flag": risk_flag,
                    "seasonal_rainfall_risk_note": risk_note,
                })

    output = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print(f"Latest shared year: {latest_year}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Output shape: {output.shape}")
    print("\nAssessments per county and season:")
    print(output.groupby(["county", "season"]).size())

    score_columns = [
        "temperature_score",
        "annual_rainfall_score",
        "soil_ph_score",
        "preliminary_score",
    ]

    print("\nMissing scores:")
    print(output[score_columns].isna().sum())

    print("\nPreliminary screening results:")
    print(
        output.sort_values(
            ["county", "season", "preliminary_score"],
            ascending=[True, True, False],
            na_position="last",
        )[
            [
                "county", "season", "crop",
                "temperature_score", "annual_rainfall_score",
                "soil_ph_score", "preliminary_score",
                "seasonal_rainfall_risk_flag",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
