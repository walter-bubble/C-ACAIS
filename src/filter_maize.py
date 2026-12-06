from pathlib import Path
import pandas as pd

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "Maize-Production-2012-2020-Combined.xlsx"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "maize_muranga.csv"

TARGET_COUNTY = "Murang'a"


def filter_maize_data(
    raw_path: Path = RAW_FILE,
    output_path: Path = OUTPUT_FILE,
    county: str = TARGET_COUNTY,
) -> pd.DataFrame:
    """Extract and save maize production records strictly for Murang'a County."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw maize Excel file: {raw_path}")

    df = pd.read_excel(raw_path, sheet_name="Sheet4")
    df["County"] = df["County"].astype(str).str.strip()
    df = df[df["County"].str.lower() == county.lower()].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main():
    df = filter_maize_data()
    print(f"Saved: {len(df)} records to {OUTPUT_FILE}")
    print(df["County"].value_counts().to_string())
    print("\nPreview:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
