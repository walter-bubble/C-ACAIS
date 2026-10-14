
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CLIMATE_FILE = ROOT / "data" / "processed" / "climate_features_2012_2020.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
OUTPUT_DIR = ROOT / "data" / "processed"


def score_range(value, opt_min, opt_max, abs_min, abs_max):
    if pd.isna(value):
        return None, "Unavailable"

    if opt_min <= value <= opt_max:
        return 100.0, "Optimal"

    if abs_min <= value < opt_min:
        score = 50 + 50 * (value - abs_min) / (opt_min - abs_min)
        return round(score, 2), "Tolerated but suboptimal"

    if opt_max < value <= abs_max:
        score = 50 + 50 * (abs_max - value) / (abs_max - opt_max)
        return round(score, 2), "Tolerated but suboptimal"

    return 0.0, "Outside absolute range"


def main():
    climate = pd.read_csv(CLIMATE_FILE)
    crops = pd.read_csv(CROP_FILE)

    seasons = {
        "long_rains": {
            "rainfall": "long_rains",
            "temperature": "tas_long_rains",
        },
        "short_rains": {
            "rainfall": "short_rains",
            "temperature": "tas_short_rains",
        },
    }

    required_climate = {
        "county", "year", "long_rains", "short_rains",
        "tas_long_rains", "tas_short_rains",
    }

    if not required_climate.issubset(climate.columns):
        raise ValueError("Required seasonal climate columns are missing.")

    results = []

    for _, record in climate.iterrows():
        for season_name, fields in seasons.items():
            rainfall = record[fields["rainfall"]]
            temperature = record[fields["temperature"]]

            for _, crop in crops.iterrows():
                temp_score, temp_status = score_range(
                    temperature,
                    crop["temp_opt_min"],
                    crop["temp_opt_max"],
                    crop["temp_abs_min"],
                    crop["temp_abs_max"],
                )

                rain_score, rain_status = score_range(
                    rainfall,
                    crop["rainfall_opt_min"],
                    crop["rainfall_opt_max"],
                    crop["rainfall_abs_min"],
                    crop["rainfall_abs_max"],
                )

                results.append({
                    "county": record["county"],
                    "year": int(record["year"]),
                    "season": season_name,
                    "crop": crop["crop"],
                    "seasonal_temperature_c": temperature,
                    "seasonal_rainfall_mm": rainfall,
                    "temperature_score": temp_score,
                    "temperature_status": temp_status,
                    "rainfall_score": rain_score,
                    "rainfall_status": rain_status,
                    "screening_score": round(
                        (temp_score + rain_score) / 2, 2
                    ),
                    "assessment_scope": (
                        "Seasonal screening proxy; not a validated "
                        "planting recommendation"
                    ),
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "climate_season_crop_suitability.csv"

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)

    print("SEASONAL CLIMATE CROP SCREENING")
    print("===============================")
    print(f"Assessments: {len(results_df)}")

    print("\nMean screening score by county, season and crop:")
    summary = results_df.pivot_table(
        index="crop",
        columns=["county", "season"],
        values="screening_score",
        aggfunc="mean",
    )
    print(summary.round(2).to_string())

    print(f"\nSaved to: {output_file}")
    print(
        "Note: seasonal rainfall is only a proxy for crop-cycle rainfall. "
        "Verify the source's rainfall definitions before using these "
        "scores for actual planting advice."
    )


if __name__ == "__main__":
    main()
