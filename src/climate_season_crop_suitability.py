from pathlib import Path
import pandas as pd

from crop_suitability_engine import (
    SEASONAL_MAIZE_THRESHOLDS,
    TARGET_COUNTY,
    TARGET_CROP,
    score_range,
)

ROOT = Path(__file__).resolve().parent.parent
CLIMATE_FILE = ROOT / "data" / "processed" / "climate_features_2012_2020.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "climate_season_maize_suitability_muranga.csv"

SEASONS = {
    "long_rains": {
        "rainfall": "long_rains",
        "temperature": "tas_long_rains",
    },
    "short_rains": {
        "rainfall": "short_rains",
        "temperature": "tas_short_rains",
    },
}


def classify_score_status(score: float | None) -> str:
    """Translate numeric FAO suitability score into a descriptive label."""
    if score is None or pd.isna(score):
        return "Unavailable"
    if score == 100.0:
        return "Optimal"
    if score > 0.0:
        return "Tolerated but suboptimal"
    return "Outside absolute range"


def evaluate_muranga_seasonal_climate(
    county: str = TARGET_COUNTY,
    crop_name: str = TARGET_CROP,
) -> pd.DataFrame:
    """Screen seasonal temperature and rainfall in Murang'a against Maize FAO thresholds."""
    if not CLIMATE_FILE.exists():
        raise FileNotFoundError(f"Missing climate features file: {CLIMATE_FILE}")
    if not CROP_FILE.exists():
        raise FileNotFoundError(f"Missing crop requirements file: {CROP_FILE}")

    climate = pd.read_csv(CLIMATE_FILE)
    crops = pd.read_csv(CROP_FILE)

    required_climate = {
        "county", "year", "long_rains", "short_rains",
        "tas_long_rains", "tas_short_rains",
    }
    if not required_climate.issubset(climate.columns):
        raise ValueError("Required seasonal climate columns are missing.")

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
    for _, record in climate.iterrows():
        for season_name, fields in SEASONS.items():
            rainfall = float(record[fields["rainfall"]])
            temperature = float(record[fields["temperature"]])

            temp_score = score_range(
                temperature,
                crop_row["temp_opt_min"],
                crop_row["temp_opt_max"],
                crop_row["temp_abs_min"],
                crop_row["temp_abs_max"],
            )

            rain_score = score_range(
                rainfall,
                SEASONAL_MAIZE_THRESHOLDS["rainfall_opt_min"],
                SEASONAL_MAIZE_THRESHOLDS["rainfall_opt_max"],
                SEASONAL_MAIZE_THRESHOLDS["rainfall_abs_min"],
                SEASONAL_MAIZE_THRESHOLDS["rainfall_abs_max"],
            )

            screening_score = (
                round((temp_score + rain_score) / 2, 2)
                if (temp_score is not None and rain_score is not None)
                else None
            )

            results.append({
                "county": county,
                "year": int(record["year"]),
                "season": season_name,
                "crop": crop_row["crop"],
                "seasonal_temperature_c": round(temperature, 2),
                "seasonal_rainfall_mm": round(rainfall, 2),
                "temperature_score": round(temp_score, 2) if temp_score is not None else None,
                "temperature_status": classify_score_status(temp_score),
                "rainfall_score": round(rain_score, 2) if rain_score is not None else None,
                "rainfall_status": classify_score_status(rain_score),
                "screening_score": screening_score,
                "assessment_scope": (
                    "Seasonal climate screening proxy; not a validated planting recommendation"
                ),
            })

    return pd.DataFrame(results).sort_values(["year", "season"]).reset_index(drop=True)


def main():
    results_df = evaluate_muranga_seasonal_climate(
        county=TARGET_COUNTY,
        crop_name=TARGET_CROP,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 65)
    print(f"SEASONAL CLIMATE MAIZE SCREENING — {TARGET_COUNTY.upper()}")
    print("=" * 65)
    print(f"Assessments: {len(results_df)}")

    print("\nMean seasonal scores (Murang'a Maize, 2012–2020):")
    summary = (
        results_df.groupby("season")
        .agg(
            mean_temp_c=("seasonal_temperature_c", "mean"),
            mean_rain_mm=("seasonal_rainfall_mm", "mean"),
            mean_temp_score=("temperature_score", "mean"),
            mean_rain_score=("rainfall_score", "mean"),
            mean_screening_score=("screening_score", "mean"),
        )
        .round(2)
    )
    print(summary.to_string())
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
