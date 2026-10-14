
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CLIMATE_FILE = ROOT / "data" / "processed" / "climate_features_2012_2020.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def score_range(value, opt_min, opt_max, abs_min, abs_max):
    """Heuristic score: optimal=100, tolerated=50-99, outside=0."""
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

    required_climate = {
        "county", "year", "pr_annual", "tas_annual"
    }
    required_crops = {
        "crop",
        "temp_opt_min", "temp_opt_max",
        "temp_abs_min", "temp_abs_max",
        "rainfall_opt_min", "rainfall_opt_max",
        "rainfall_abs_min", "rainfall_abs_max",
    }

    if not required_climate.issubset(climate.columns):
        raise ValueError("Climate dataset is missing required columns.")

    if not required_crops.issubset(crops.columns):
        raise ValueError("Crop requirements are missing required columns.")

    climate_fields = ["pr_annual", "tas_annual"]
    crop_fields = sorted(required_crops - {"crop"})

    for column in climate_fields:
        climate[column] = pd.to_numeric(
            climate[column], errors="coerce"
        )

    for column in crop_fields:
        crops[column] = pd.to_numeric(
            crops[column], errors="coerce"
        )

    if climate[climate_fields].isna().any().any():
        raise ValueError("Climate data has missing or invalid values.")

    if crops[crop_fields].isna().any().any():
        raise ValueError("Crop climate requirements have missing values.")

    results = []

    for _, record in climate.iterrows():
        for _, crop in crops.iterrows():
            temp_score, temp_status = score_range(
                record["tas_annual"],
                crop["temp_opt_min"],
                crop["temp_opt_max"],
                crop["temp_abs_min"],
                crop["temp_abs_max"],
            )

            rain_score, rain_status = score_range(
                record["pr_annual"],
                crop["rainfall_opt_min"],
                crop["rainfall_opt_max"],
                crop["rainfall_abs_min"],
                crop["rainfall_abs_max"],
            )

            results.append({
                "county": record["county"],
                "year": int(record["year"]),
                "crop": crop["crop"],
                "annual_mean_temp_c": record["tas_annual"],
                "annual_rainfall_mm": record["pr_annual"],
                "temperature_score": temp_score,
                "temperature_status": temp_status,
                "rainfall_score": rain_score,
                "rainfall_status": rain_status,
                "climate_screening_score": round(
                    (temp_score + rain_score) / 2, 2
                ),
                "assessment_scope": (
                    "Annual temperature and rainfall screening only"
                ),
            })

    results_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "climate_crop_suitability.csv"
    results_df.to_csv(output_file, index=False)

    print("C-ACAIS CLIMATE CROP SCREENING")
    print("=============================")
    print(f"County-year records: {len(climate)}")
    print(f"Crop profiles: {len(crops)}")
    print(f"Assessments generated: {len(results_df)}")

    print("\nMean preliminary climate score by county and crop:")
    print(
        results_df.pivot_table(
            index="crop",
            columns="county",
            values="climate_screening_score",
            aggfunc="mean",
        ).round(2).to_string()
    )

    print("\nSample assessments:")
    print(results_df.head(12).to_string(index=False))

    print(f"\nResults saved to: {output_file}")
    print(
        "IMPORTANT: This is a preliminary screen, not a planting "
        "recommendation or validated crop prediction."
    )


if __name__ == "__main__":
    main()
