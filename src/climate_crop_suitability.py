from pathlib import Path
import pandas as pd

from crop_suitability_engine import TARGET_COUNTY, TARGET_CROP, score_range

ROOT = Path(__file__).resolve().parent.parent
CLIMATE_FILE = ROOT / "data" / "processed" / "climate_features_2012_2020.csv"
CROP_FILE = ROOT / "data" / "raw" / "crop_requirements.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "climate_maize_suitability_muranga.csv"


def classify_score_status(score: float | None) -> str:
    """Translate numeric FAO suitability score into a descriptive label."""
    if score is None or pd.isna(score):
        return "Unavailable"
    if score == 100.0:
        return "Optimal"
    if score > 0.0:
        return "Tolerated but suboptimal"
    return "Outside absolute range"


def evaluate_muranga_annual_climate(
    county: str = TARGET_COUNTY,
    crop_name: str = TARGET_CROP,
) -> pd.DataFrame:
    """Screen annual temperature and precipitation in Murang'a against Maize FAO thresholds."""
    if not CLIMATE_FILE.exists():
        raise FileNotFoundError(f"Missing climate features file: {CLIMATE_FILE}")
    if not CROP_FILE.exists():
        raise FileNotFoundError(f"Missing crop requirements file: {CROP_FILE}")

    climate = pd.read_csv(CLIMATE_FILE)
    crops = pd.read_csv(CROP_FILE)

    required_climate = {"county", "year", "pr_annual", "tas_annual"}
    required_crops = {
        "crop",
        "temp_opt_min", "temp_opt_max", "temp_abs_min", "temp_abs_max",
        "rainfall_opt_min", "rainfall_opt_max", "rainfall_abs_min", "rainfall_abs_max",
    }

    if not required_climate.issubset(climate.columns):
        raise ValueError("Climate dataset is missing required columns.")
    if not required_crops.issubset(crops.columns):
        raise ValueError("Crop requirements are missing required columns.")

    # Scope strictly to Murang'a County and Maize
    climate["county"] = climate["county"].astype(str).str.strip()
    climate = climate[climate["county"].str.lower() == county.lower()].copy()

    crops["crop"] = crops["crop"].astype(str).str.strip()
    crops = crops[crops["crop"].str.lower() == crop_name.lower()].copy()
    if crops.empty:
        raise ValueError(f"Crop '{crop_name}' not found in {CROP_FILE}")

    for col in ["pr_annual", "tas_annual"]:
        climate[col] = pd.to_numeric(climate[col], errors="coerce")
    for col in sorted(required_crops - {"crop"}):
        crops[col] = pd.to_numeric(crops[col], errors="coerce")

    if climate[["pr_annual", "tas_annual"]].isna().any().any():
        raise ValueError("Climate data has missing or invalid values.")

    crop_row = crops.head(1).squeeze()

    results = []
    for _, record in climate.iterrows():
        temp_val = float(record["tas_annual"])
        rain_val = float(record["pr_annual"])

        temp_score = score_range(
            temp_val,
            crop_row["temp_opt_min"],
            crop_row["temp_opt_max"],
            crop_row["temp_abs_min"],
            crop_row["temp_abs_max"],
        )

        rain_score = score_range(
            rain_val,
            crop_row["rainfall_opt_min"],
            crop_row["rainfall_opt_max"],
            crop_row["rainfall_abs_min"],
            crop_row["rainfall_abs_max"],
        )

        composite = (
            round((temp_score + rain_score) / 2, 2)
            if (temp_score is not None and rain_score is not None)
            else None
        )

        results.append({
            "county": county,
            "year": int(record["year"]),
            "crop": crop_row["crop"],
            "annual_mean_temp_c": round(temp_val, 2),
            "annual_rainfall_mm": round(rain_val, 2),
            "temperature_score": round(temp_score, 2) if temp_score is not None else None,
            "temperature_status": classify_score_status(temp_score),
            "rainfall_score": round(rain_score, 2) if rain_score is not None else None,
            "rainfall_status": classify_score_status(rain_score),
            "climate_screening_score": composite,
            "assessment_scope": "Annual temperature and rainfall screening only",
        })

    return pd.DataFrame(results).sort_values("year").reset_index(drop=True)


def main():
    results_df = evaluate_muranga_annual_climate(
        county=TARGET_COUNTY,
        crop_name=TARGET_CROP,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 65)
    print(f"C-ACAIS ANNUAL CLIMATE MAIZE SCREENING — {TARGET_COUNTY.upper()}")
    print("=" * 65)
    print(f"Years assessed:             {len(results_df)} (2012–2020)")
    print(f"Mean annual climate score:  {results_df['climate_screening_score'].mean():.2f} / 100\n")
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
