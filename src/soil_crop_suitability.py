from pathlib import Path
import pandas as pd

from crop_suitability_engine import TARGET_COUNTY, TARGET_CROP, score_range

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

MURANGA_SOIL_FILE = RAW_DIR / "soil_muranga.csv"
LEGACY_SOIL_FILE = RAW_DIR / "soil_muranga_machakos.csv"
CROP_FILE = RAW_DIR / "crop_requirements.csv"
OUTPUT_FILE = OUTPUT_DIR / "soil_ph_maize_suitability_muranga.csv"


def classify_ph_status(score: float | None) -> str:
    """Translate numeric FAO pH suitability score into an agronomic status label."""
    if score is None or pd.isna(score):
        return "Unavailable"
    if score == 100.0:
        return "Optimal"
    if score > 0.0:
        return "Tolerated but suboptimal"
    return "Outside absolute range"


def evaluate_muranga_soil_ph(
    county: str = TARGET_COUNTY,
    crop_name: str = TARGET_CROP,
) -> pd.DataFrame:
    """Assess soil pH suitability across all Murang'a sampling points for Maize."""
    soil_path = MURANGA_SOIL_FILE if MURANGA_SOIL_FILE.exists() else LEGACY_SOIL_FILE
    if not soil_path.exists():
        raise FileNotFoundError(f"Missing soil dataset: {soil_path}")
    if not CROP_FILE.exists():
        raise FileNotFoundError(f"Missing crop requirements file: {CROP_FILE}")

    soil = pd.read_csv(soil_path)
    crops = pd.read_csv(CROP_FILE)

    required_soil = {"county", "latitude", "longitude", "ph"}
    required_crops = {"crop", "ph_opt_min", "ph_opt_max", "ph_abs_min", "ph_abs_max"}

    if not required_soil.issubset(soil.columns):
        raise ValueError("Soil dataset is missing required columns.")
    if not required_crops.issubset(crops.columns):
        raise ValueError("Crop dataset is missing required columns.")

    # Scope strictly to Murang'a County and Maize
    soil["county"] = soil["county"].astype(str).str.strip()
    soil = soil[soil["county"].str.lower() == county.lower()].copy()
    soil["ph"] = pd.to_numeric(soil["ph"], errors="coerce")

    crops["crop"] = crops["crop"].astype(str).str.strip()
    crops = crops[crops["crop"].str.lower() == crop_name.lower()].copy()
    if crops.empty:
        raise ValueError(f"Crop '{crop_name}' not found in {CROP_FILE}")

    for col in ["ph_opt_min", "ph_opt_max", "ph_abs_min", "ph_abs_max"]:
        crops[col] = pd.to_numeric(crops[col], errors="coerce")

    crop_row = crops.head(1).squeeze()

    results = []
    for _, sample in soil.iterrows():
        score = score_range(
            sample["ph"],
            crop_row["ph_opt_min"],
            crop_row["ph_opt_max"],
            crop_row["ph_abs_min"],
            crop_row["ph_abs_max"],
        )
        results.append({
            "county": county,
            "latitude": sample["latitude"],
            "longitude": sample["longitude"],
            "soil_ph": sample["ph"],
            "crop": crop_row["crop"],
            "ph_score": round(score, 2) if score is not None else None,
            "ph_status": classify_ph_status(score),
            "assessment_scope": "Soil pH only; not overall crop suitability",
        })

    return pd.DataFrame(results)


def main():
    results_df = evaluate_muranga_soil_ph(county=TARGET_COUNTY, crop_name=TARGET_CROP)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 65)
    print(f"C-ACAIS SOIL pH ASSESSMENT — {TARGET_COUNTY.upper()} ({TARGET_CROP.upper()})")
    print("=" * 65)
    print(f"Soil sampling points assessed: {len(results_df)}")
    print(f"Mean soil pH:                  {results_df['soil_ph'].mean():.2f}")
    print(f"Mean pH suitability score:     {results_df['ph_score'].mean():.2f} / 100")

    print("\nAssessment counts by pH status:")
    print(results_df["ph_status"].value_counts().to_string())

    print("\nPoint-by-point soil pH breakdown:")
    print(
        results_df[["latitude", "longitude", "soil_ph", "ph_score", "ph_status"]].to_string(
            index=False
        )
    )
    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
