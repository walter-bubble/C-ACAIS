from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
TARGET_COUNTY = "Murang'a"

FILES = [
    "climate_pr_monthly.csv",
    "climate_cdd_monthly.csv",
    "climate_cwd_monthly.csv",
]


def inspect_climate_sources(county: str | None = TARGET_COUNTY) -> None:
    """Inspect schema, date coverage, and monthly row counts for Murang'a climate files."""
    for filename in FILES:
        path = DATA_DIR / filename

        print("\n" + "=" * 65)
        print(f"FILE: {filename} (Scope: {county or 'All Counties'})")
        print("=" * 65)

        if not path.exists():
            print(f"File not found: {path}")
            continue

        df = pd.read_csv(path)
        if county and "county" in df.columns:
            df["county"] = df["county"].astype(str).str.strip()
            df = df[df["county"].str.lower() == county.lower()].copy()

        print(f"Shape:   {df.shape}")
        print(f"Columns: {df.columns.tolist()}")

        print("\nFirst 8 rows:")
        print(df.head(8).to_string(index=False))

        if "year" in df.columns and not df.empty:
            print(f"\nYear range: {int(df['year'].min())} to {int(df['year'].max())}")

        if "month" in df.columns and not df.empty:
            print(f"Months present: {sorted(df['month'].dropna().unique().astype(int).tolist())}")
            print("\nRows per month:")
            print(df.groupby("month").size().to_string())


def main():
    inspect_climate_sources(county=TARGET_COUNTY)


if __name__ == "__main__":
    main()
