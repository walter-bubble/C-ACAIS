
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "processed" / "rainfall_risk_analysis.csv"


def main():
    df = pd.read_csv(FILE)

    print("UPDATED RAINFALL OUTPUT AUDIT")
    print("=============================")
    print(f"Total records: {len(df)}")
    print(f"Counties: {df['county'].nunique()}")
    print(f"Years: {df['year'].min()} to {df['year'].max()}")
    print(f"Unique years: {df['year'].nunique()}")
    print(f"Seasons: {df['season'].nunique()}")

    print("\nRecords by county and season:")
    print(df.groupby(["county", "season"]).size().to_string())

    print("\nDuplicate county-year-season records:")
    duplicates = df.duplicated(
        subset=["county", "year", "season"], keep=False
    )
    print(int(duplicates.sum()))

    print("\nMissing values by column:")
    print(df.isna().sum().to_string())

    print("\nRainfall completeness:")
    print(
        df.groupby(["county", "season"])["rainfall_total_mm"]
        .agg(["count", "min", "max"])
        .round(2)
        .to_string()
    )

    print("\nReference period years per county-season:")
    print(
        df.groupby(["county", "season"])["baseline_years"]
        .first()
        .to_string()
    )

    print("\nRainfall risk flags:")
    print(
        df.groupby(["county", "season"])
        .agg(
            below_p20=("below_baseline_p20", "sum"),
            above_p80=("above_baseline_p80", "sum"),
        )
        .to_string()
    )

    print("\nMonths recorded:")
    print(df["months_recorded"].value_counts(dropna=False).to_string())

    print("\nAudit checks:")
    print(f"Expected 304 records: {len(df) == 304}")
    print(f"No duplicate records: {not duplicates.any()}")
    print(f"No missing rainfall totals: {df['rainfall_total_mm'].notna().all()}")
    print(f"All seasons have 3 months: {df['months_recorded'].eq(3).all()}")
    print(
        "All reference groups have 30 baseline years: "
        f"{df['baseline_years'].eq(30).all()}"
    )


if __name__ == "__main__":
    main()