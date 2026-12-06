from pathlib import Path
import pandas as pd

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

TARGET_COUNTY = "Murang'a"


def inspect_file(file_path: Path, county: str = TARGET_COUNTY) -> None:
    """Inspect schema, missing values, duplicates, and preview rows scoped to Murang'a County."""
    print("\n" + "=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    try:
        df = pd.read_csv(file_path)

        # Check for county column (case-insensitive) and filter to Murang'a
        county_col = next(
            (col for col in df.columns if col.strip().lower() == "county"),
            None,
        )

        if county_col is not None:
            df[county_col] = df[county_col].astype(str).str.strip()
            other_counties = sorted(
                c for c in df[county_col].dropna().unique()
                if c.lower() != county.lower()
            )
            if other_counties:
                print(f"Note: Non-target counties present in raw/legacy file: {other_counties}")
            df = df[df[county_col].str.lower() == county.lower()].reset_index(drop=True)
            print(f"Scope:   {county} County only")
        else:
            print("Scope:   Reference table (no county column)")

        print(f"Rows:    {len(df)}")
        print(f"Columns: {len(df.columns)} -> {df.columns.tolist()}")

        missing = df.isnull().sum()
        missing = missing[missing > 0]
        print("\nMissing values:")
        print(missing.to_string() if not missing.empty else "None")

        print(f"\nDuplicate rows: {df.duplicated().sum()}")

        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))

    except Exception as error:
        print(f"ERROR inspecting {file_path.name}: {error}")


def main():
    print("\n" + "#" * 70)
    print(f"C-ACAIS DATASET INSPECTION — {TARGET_COUNTY.upper()} COUNTY ONLY")
    print("#" * 70)

    print("\nRAW DATA FILES")
    print("-" * 70)
    for file in sorted(RAW_DIR.glob("*.csv")):
        inspect_file(file, county=TARGET_COUNTY)

    print("\n\nPROCESSED DATA FILES")
    print("-" * 70)
    for file in sorted(PROCESSED_DIR.glob("*.csv")):
        inspect_file(file, county=TARGET_COUNTY)


if __name__ == "__main__":
    main()
