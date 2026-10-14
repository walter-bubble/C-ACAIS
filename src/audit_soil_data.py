
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "soil_muranga_machakos.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the original data without modifying it.
df = pd.read_csv(RAW_FILE)

required_columns = [
    "county", "latitude", "longitude", "depth", "ph",
    "nitrogen_total", "phosphorous_extractable",
    "potassium_extractable", "carbon_organic",
    "bulk_density", "clay_content", "sand_content",
    "silt_content", "texture_class",
    "cation_exchange_capacity",
]

missing_columns = sorted(set(required_columns) - set(df.columns))
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Check required fields and duplicate coordinates.
df["texture_total_pct"] = (
    df["clay_content"] + df["sand_content"] + df["silt_content"]
)

df["texture_total_flag"] = ~df["texture_total_pct"].between(98, 102)

df["duplicate_location_flag"] = df.duplicated(
    subset=["latitude", "longitude"], keep=False
)

df["missing_required_flag"] = df[required_columns].isna().any(axis=1)

# Save a separate audit file. The raw data remains untouched.
audit_file = OUTPUT_DIR / "soil_quality_audit.csv"
df.to_csv(audit_file, index=False)

print("SOIL QUALITY AUDIT")
print("==================")
print(f"Rows: {len(df)}")
print(f"Columns in original file: {len(required_columns)}")
print(f"Missing required fields: {df[required_columns].isna().sum().sum()}")
print(f"Rows with texture totals outside 98-102%: "
      f"{df['texture_total_flag'].sum()}")
print(f"Rows at duplicate coordinates: "
      f"{df['duplicate_location_flag'].sum()}")

print("\nCounty sample counts:")
print(df["county"].value_counts().to_string())

print("\nTexture-total distribution:")
print(df["texture_total_pct"].describe().round(2).to_string())

print(f"\nAudit saved to: {audit_file}")
print("Original soil dataset was not changed.")
