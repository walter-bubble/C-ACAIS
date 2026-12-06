from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "rainfall_risk_analysis.csv"

TARGET_COUNTY = "Murang'a"
EXPECTED_MURANGA_RECORDS = 152  # 76 years (1950–2025) x 2 seasons (long_rains, short_rains)


def audit_rainfall_output(
    file_path: Path = FILE,
    county: str = TARGET_COUNTY,
    expected_records: int = EXPECTED_MURANGA_RECORDS,
) -> pd.DataFrame:
    """Validate schema, completeness, and record counts for Murang'a rainfall risk output."""
    if not file_path.exists():
        raise FileNotFoundError(f"Missing rainfall risk analysis file: {file_path}")

    df = pd.read_csv(file_path)
    df["county"] = df["county"].astype(str).str.strip()

    only_muranga = (df["county"].str.lower() == county.lower()).all()
    duplicates = df.duplicated(subset=["county", "year", "season"], keep=False)

    print("=" * 65)
    print(f"RAINFALL OUTPUT AUDIT — {county.upper()} COUNTY ONLY")
    print("=" * 65)
    print(f"Total records: {len(df)}")
    print(f"Counties:      {df['county'].unique().tolist()}")
    print(f"Years:         {int(df['year'].min())} to {int(df['year'].max())} ({df['year'].nunique()} years)")
    print(f"Seasons:       {df['season'].unique().tolist()}")

    print("\nRecords by county and season:")
    print(df.groupby(["county", "season"]).size().to_string())

    print("\nMissing values by column:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if (missing > 0).any() else "None")

    print("\nRainfall completeness (mm):")
    print(
        df.groupby(["county", "season"])["rainfall_total_mm"]
        .agg(["count", "min", "max"])
        .round(2)
        .to_string()
    )

    print("\nReference period years per county-season:")
    print(df.groupby(["county", "season"])["baseline_years"].first().to_string())

    print("\nRainfall risk flags:")
    print(
        df.groupby(["county", "season"])
        .agg(
            below_p20=("below_baseline_p20", "sum"),
            above_p80=("above_baseline_p80", "sum"),
        )
        .to_string()
    )

    print("\nAudit checks:")
    print(f"Only Murang'a County present:                {only_muranga}")
    print(f"Expected {expected_records} records (76 yrs x 2 seasons): {len(df) == expected_records}")
    print(f"No duplicate records:                        {not duplicates.any()}")
    print(f"No missing rainfall totals:                  {df['rainfall_total_mm'].notna().all()}")
    print(f"All seasons have 3 months:                   {df['months_recorded'].eq(3).all()}")
    print(f"All reference groups have 30 baseline years: {df['baseline_years'].eq(30).all()}")

    return df


def main():
    audit_rainfall_output()


if __name__ == "__main__":
    main()
