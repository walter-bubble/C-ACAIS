from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
TARGET_COUNTY = "Murang'a"

FILES = {
    "Rainfall": ("climate_pr_monthly.csv", "pr"),
    "CDD": ("climate_cdd_monthly.csv", "cdd"),
    "CWD": ("climate_cwd_monthly.csv", "cwd"),
}


def audit_missing_climate_values(county: str = TARGET_COUNTY) -> None:
    """Check monthly processed climate datasets for missing values in Murang'a County."""
    for label, (filename, column) in FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            print(f"\nMissing file: {path}")
            continue

        df = pd.read_csv(path)
        if "county" in df.columns:
            df["county"] = df["county"].astype(str).str.strip()
            df = df[df["county"].str.lower() == county.lower()].reset_index(drop=True)

        missing = df[df[column].isna()]

        print(f"\n{'=' * 55}")
        print(f"{label} ({filename}) — {county} County Only")
        print(f"{'=' * 55}")
        print(f"Total Murang'a rows: {len(df)}")
        print(f"Missing '{column}':    {len(missing)}")

        if not missing.empty:
            print("\nMissing values by year:")
            print(missing.groupby("year").size().to_string())

            print("\nFirst 20 missing records:")
            print(
                missing[["county", "year", "month", column]]
                .head(20)
                .to_string(index=False)
            )


def main():
    audit_missing_climate_values(county=TARGET_COUNTY)


if __name__ == "__main__":
    main()
