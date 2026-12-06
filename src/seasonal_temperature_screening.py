from pathlib import Path
import pandas as pd

from crop_suitability_engine import TARGET_COUNTY, TARGET_CROP, score_range

ROOT = Path(__file__).resolve().parent.parent
CLIMATE_FILE = ROOT / "data" / "processed" / "climate_features_2012_2020.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "seasonal_temperature_screening_muranga.csv"

SEASON_TEMP_COLS = {
    "long_rains": "tas_long_rains",
    "short_rains": "tas_short_rains",
}


def classify_temp_status(score: float | None) -> str:
    """Translate numeric FAO temperature suitability score into a status label."""
    if score is None or pd.isna(score):
        return "Unavailable"
    if score == 100.0:
        return "Optimal"
    if score > 0.0:
        return "Tolerated but suboptimal"
    return "Outside absolute range"


def evaluate_muranga_temperature(
    county: str = TARGET_COUNTY,
    crop_name: str = TARGET_CROP,
) -> pd.DataFrame:
    """Screen seasonal temperatures in Murang'a County against Maize FAO thresholds."""
    if not CLIMATE_FILE.exists():
        raise FileNotFoundError(f"Missing climate features file: {CLIMATE_FILE}")
    if not CROP_FILE.exists():
        raise FileNotFoundError(f"Missing crop requirements file: {CROP_FILE}")

    climate = pd.read_csv(CLIMATE_FILE)
    crops = pd.read_csv(CROP_FILE)

    required_climate = {"county", "year", "tas_long_rains", "tas_short_rains"}
    required_crop = {"crop", "temp_opt_min", "temp_opt_max", "temp_abs_min", "temp_abs_max"}

    if not required_climate.issubset(climate.columns):
        raise ValueError("Climate dataset is missing required columns.")
    if not required_crop.issubset(crops.columns):
        raise ValueError("Crop dataset is missing required columns.")

    # Scope strictly to Murang'a County and Maize
    climate["county"] = climate["county"].astype(str).str.strip()
    climate = climate[climate["county"].str.lower() == county.lower()].copy()

    crops["crop"] = crops["crop"].astype(str).str.strip()
    crops = crops[crops["crop"].str.lower() == crop_name.lower()].copy()
    if crops.empty:
        raise ValueError(f"Crop '{crop_name}' not found in {CROP_FILE}")

    for col in ["temp_opt_min", "temp_opt_max", "temp_abs_min", "temp_abs_max"]:
        crops[col] = pd.to_numeric(crops[col], errors="coerce")

    crop_row = crops.head(1).squeeze()

    results = []
    for _, climate_row in climate.iterrows():
        for season, temp_col in SEASON_TEMP_COLS.items():
            temp_val = climate_row[temp_col]
            score = score_range(
                temp_val,
                crop_row["temp_opt_min"],
                crop_row["temp_opt_max"],
                crop_row["temp_abs_min"],
                crop_row["temp_abs_max"],
            )
            results.append({
                "county": county,
                "year": int(climate_row["year"]),
                "season": season,
                "crop": crop_row["crop"],
                "seasonal_temperature_c": round(float(temp_val), 2),
                "temperature_score": round(score, 2) if score is not None else None,
                "temperature_status": classify_temp_status(score),
                "assessment_scope": (
                    "Temperature-only screening; not a validated planting recommendation"
                ),
            })

    results_df = pd.DataFrame(results).sort_values(["year", "season"]).reset_index(drop=True)

    expected_count = len(climate) * len(SEASON_TEMP_COLS)
    if len(results_df) != expected_count:
        raise ValueError("Unexpected number of assessments.")
    if results_df.duplicated(subset=["county", "year", "season", "crop"]).any():
        raise ValueError("Duplicate assessments were found.")
    if results_df["temperature_score"].isna().any():
        raise ValueError("Some temperature scores are missing. Inspect source climate data.")

    return results_df


def main():
    results_df = evaluate_muranga_temperature(county=TARGET_COUNTY, crop_name=TARGET_CROP)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 65)
    print(f"SEASONAL TEMPERATURE SCREENING — {TARGET_COUNTY.upper()} ({TARGET_CROP.upper()})")
    print("=" * 65)
    print(f"Years screened:   {results_df['year'].nunique()} (2012–2020)")
    print(f"Assessments:      {len(results_df)}")

    print("\nSeasonal Summary (Murang'a Maize):")
    summary = (
        results_df.groupby("season")
        .agg(
            mean_temp_c=("seasonal_temperature_c", "mean"),
            min_temp_c=("seasonal_temperature_c", "min"),
            max_temp_c=("seasonal_temperature_c", "max"),
            mean_temp_score=("temperature_score", "mean"),
        )
        .round(2)
    )
    print(summary.to_string())

    print("\nTemperature status counts:")
    print(results_df["temperature_status"].value_counts().to_string())
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
