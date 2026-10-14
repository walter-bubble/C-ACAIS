
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SOIL_FILE = ROOT / "data" / "raw" / "soil_muranga_machakos.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def score_ph(value, opt_min, opt_max, abs_min, abs_max):
    """
    Preliminary heuristic:
    100 = within the optimal pH range
    50-99 = within absolute tolerance but outside optimal range
    0 = outside absolute tolerance
    """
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
    soil = pd.read_csv(SOIL_FILE)
    crops = pd.read_csv(CROP_FILE)

    required_soil = {
        "county", "latitude", "longitude", "ph"
    }
    required_crops = {
        "crop", "ph_opt_min", "ph_opt_max",
        "ph_abs_min", "ph_abs_max"
    }

    if not required_soil.issubset(soil.columns):
        raise ValueError("Soil dataset is missing required columns.")

    if not required_crops.issubset(crops.columns):
        raise ValueError("Crop dataset is missing required columns.")

    # Convert scoring fields to numeric values.
    for column in [
        "ph_opt_min", "ph_opt_max", "ph_abs_min", "ph_abs_max"
    ]:
        crops[column] = pd.to_numeric(crops[column], errors="coerce")

    if crops[list(required_crops - {"crop"})].isna().any().any():
        raise ValueError("Some crop pH requirements are missing or invalid.")

    results = []

    for _, sample in soil.iterrows():
        for _, crop in crops.iterrows():
            score, status = score_ph(
                sample["ph"],
                crop["ph_opt_min"],
                crop["ph_opt_max"],
                crop["ph_abs_min"],
                crop["ph_abs_max"],
            )

            results.append({
                "county": sample["county"],
                "latitude": sample["latitude"],
                "longitude": sample["longitude"],
                "soil_ph": sample["ph"],
                "crop": crop["crop"],
                "ph_score": score,
                "ph_status": status,
                "assessment_scope": "Soil pH only; not overall crop suitability",
            })

    results_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "soil_ph_crop_suitability.csv"
    results_df.to_csv(output_file, index=False)

    print("C-ACAIS SOIL pH CROP ASSESSMENT")
    print("==============================")
    print(f"Soil samples assessed: {len(soil)}")
    print(f"Crops assessed: {len(crops)}")
    print(f"Assessments generated: {len(results_df)}")

    print("\nAverage pH score by county and crop:")
    summary = results_df.pivot_table(
        index="crop",
        columns="county",
        values="ph_score",
        aggfunc="mean",
    )
    print(summary.round(2).to_string())

    print("\nAssessment counts by pH status:")
    print(
        results_df.groupby(["crop", "ph_status"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    print(f"\nResults saved to: {output_file}")
    print("Reminder: these scores assess pH only, not overall suitability.")


if __name__ == "__main__":
    main()
