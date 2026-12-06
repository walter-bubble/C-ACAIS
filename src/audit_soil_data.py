from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

MURANGA_SOIL_FILE = RAW_DIR / "soil_muranga.csv"
LEGACY_SOIL_FILE = RAW_DIR / "soil_muranga_machakos.csv"
AUDIT_FILE = OUTPUT_DIR / "soil_quality_audit_muranga.csv"

TARGET_COUNTY = "Murang'a"

REQUIRED_COLUMNS = [
    "county", "latitude", "longitude", "depth", "ph",
    "nitrogen_total", "phosphorous_extractable",
    "potassium_extractable", "carbon_organic",
    "bulk_density", "clay_content", "sand_content",
    "silt_content", "texture_class",
    "cation_exchange_capacity",
]


def audit_muranga_soil(county: str = TARGET_COUNTY) -> pd.DataFrame:
    """Audit soil property completeness, texture sums, and coordinates for Murang'a County."""
    soil_path = MURANGA_SOIL_FILE if MURANGA_SOIL_FILE.exists() else LEGACY_SOIL_FILE
    if not soil_path.exists():
        raise FileNotFoundError(f"Missing soil dataset: {soil_path}")

    df = pd.read_csv(soil_path)

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Scope strictly to Murang'a County
    df["county"] = df["county"].astype(str).str.strip()
    df = df[df["county"].str.lower() == county.lower()].reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No soil records found for county='{county}' in {soil_path}")

    df["texture_total_pct"] = (
        df["clay_content"] + df["sand_content"] + df["silt_content"]
    )
    df["texture_total_flag"] = ~df["texture_total_pct"].between(98, 102)
    df["duplicate_location_flag"] = df.duplicated(
        subset=["latitude", "longitude"], keep=False
    )
    df["missing_required_flag"] = df[REQUIRED_COLUMNS].isna().any(axis=1)

    return df


def main():
    df = audit_muranga_soil(county=TARGET_COUNTY)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(AUDIT_FILE, index=False)

    print("=" * 60)
    print(f"SOIL QUALITY AUDIT — {TARGET_COUNTY.upper()} COUNTY ONLY")
    print("=" * 60)
    print(f"Murang'a soil samples audited: {len(df)}")
    print(f"Columns checked:               {len(REQUIRED_COLUMNS)}")
    print(f"Missing required fields:       {df[REQUIRED_COLUMNS].isna().sum().sum()}")
    print(f"Texture totals outside 98-102%: {df['texture_total_flag'].sum()}")
    print(f"Duplicate coordinates:         {df['duplicate_location_flag'].sum()}")

    print("\nTexture-total distribution (%):")
    print(df["texture_total_pct"].describe().round(2).to_string())

    print(f"\nAudit saved to: {AUDIT_FILE}")
    print("Original raw soil dataset was not modified.")


if __name__ == "__main__":
    main()
