from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

FILES = {
    "Rainfall": ("climate_pr_monthly.csv", "pr"),
    "CDD": ("climate_cdd_monthly.csv", "cdd"),
    "CWD": ("climate_cwd_monthly.csv", "cwd"),
}

def main():
    for label, (filename, column) in FILES.items():
        path = DATA_DIR / filename
        df = pd.read_csv(path)

        print(f"\n{'=' * 50}")
        print(f"{label}: {filename}")
        print(f"{'=' * 50}")
        print(f"Total rows: {len(df)}")
        print(f"Missing {column}: {df[column].isna().sum()}")

        missing = df[df[column].isna()]

        if not missing.empty:
            print("\nMissing values by county:")
            print(missing.groupby("county").size().to_string())

            print("\nMissing values by year:")
            print(missing.groupby("year").size().to_string())

            print("\nFirst missing records:")
            print(
                missing[["county", "year", "month", column]]
                .head(20)
                .to_string(index=False)
            )

if __name__ == "__main__":
    main()