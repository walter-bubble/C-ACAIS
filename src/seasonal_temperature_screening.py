from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent

CLIMATE_FILE = (
    ROOT / "data" / "processed"
    / "climate_features_2012_2020.csv"
)

CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"

OUTPUT_DIR = ROOT / "data" / "processed"


def score_temperature(
    temperature,
    opt_min,
    opt_max,
    abs_min,
    abs_max,
):
    """
    Score a seasonal temperature against crop requirements.

    100: within optimal temperature range
    50-99: within absolute range but outside optimal range
    0: outside absolute temperature range
    """

    if pd.isna(temperature):
        return None, "Unavailable"

    if opt_min <= temperature <= opt_max:
        return 100.0, "Optimal"

    if abs_min <= temperature < opt_min:
        score = 50 + 50 * (
            (temperature - abs_min) / (opt_min - abs_min)
        )
        return round(score, 2), "Tolerated but suboptimal"

    if opt_max < temperature <= abs_max:
        score = 50 + 50 * (
            (abs_max - temperature) / (abs_max - opt_max)
        )
        return round(score, 2), "Tolerated but suboptimal"

    return 0.0, "Outside absolute range"


def main():
    # Load climate and crop data
    climate = pd.read_csv(CLIMATE_FILE)
    crops = pd.read_csv(CROP_FILE)

    # Map each season to its temperature column
    seasons = {
        "long_rains": "tas_long_rains",
        "short_rains": "tas_short_rains",
    }

    # Validate required columns
    required_climate = {
        "county",
        "year",
        "tas_long_rains",
        "tas_short_rains",
    }

    required_crop = {
        "crop",
        "temp_opt_min",
        "temp_opt_max",
        "temp_abs_min",
        "temp_abs_max",
    }

    if not required_climate.issubset(climate.columns):
        raise ValueError(
            "Climate dataset is missing required columns."
        )

    if not required_crop.issubset(crops.columns):
        raise ValueError(
            "Crop dataset is missing required columns."
        )

    results = []

    # Assess every county, year, season, and crop
    for _, climate_row in climate.iterrows():

        for season, temperature_column in seasons.items():

            temperature = climate_row[temperature_column]

            for _, crop in crops.iterrows():

                score, status = score_temperature(
                    temperature,
                    crop["temp_opt_min"],
                    crop["temp_opt_max"],
                    crop["temp_abs_min"],
                    crop["temp_abs_max"],
                )

                results.append({
                    "county": climate_row["county"],
                    "year": int(climate_row["year"]),
                    "season": season,
                    "crop": crop["crop"],
                    "seasonal_temperature_c": temperature,
                    "temperature_score": score,
                    "temperature_status": status,
                    "assessment_scope": (
                        "Temperature-only screening; "
                        "not a validated planting recommendation"
                    ),
                })

    # Convert results to a DataFrame
    results_df = pd.DataFrame(results)

    # Validate assessment count and uniqueness
    expected_count = (
        len(climate) * len(seasons) * len(crops)
    )

    if len(results_df) != expected_count:
        raise ValueError("Unexpected number of assessments.")

    keys = ["county", "year", "season", "crop"]

    if results_df.duplicated(subset=keys).any():
        raise ValueError("Duplicate assessments were found.")

    if results_df["temperature_score"].isna().any():
        raise ValueError(
            "Some temperature scores are missing. "
            "Inspect the source climate data."
        )

    # Save output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR / "seasonal_temperature_screening.csv"
    )

    results_df.to_csv(output_file, index=False)

    # Display summary
    print("SEASONAL TEMPERATURE SCREENING")
    print("==============================")
    print(f"Climate records: {len(climate)}")
    print(f"Crop profiles: {len(crops)}")
    print(f"Assessments: {len(results_df)}")

    print("\nMean temperature score by county, season and crop:")

    summary = results_df.pivot_table(
        index="crop",
        columns=["county", "season"],
        values="temperature_score",
        aggfunc="mean",
    )

    print(summary.round(2).to_string())

    print("\nTemperature status counts:")

    print(
        results_df["temperature_status"]
        .value_counts()
        .to_string()
    )

    print(f"\nSaved to: {output_file}")

    print(
        "\nReminder: these scores assess temperature only. "
        "They do not establish overall crop suitability."
    )


if __name__ == "__main__":
    main()