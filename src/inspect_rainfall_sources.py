from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

FILES = [
    "climate_pr_monthly.csv",
    "climate_cdd_monthly.csv",
    "climate_cwd_monthly.csv",
]

def main():
    for filename in FILES:
        path = DATA_DIR / filename

        print("\n" + "=" * 65)
        print(f"FILE: {filename}")
        print("=" * 65)

        if not path.exists():
            print(f"File not found: {path}")
            continue

        df = pd.read_csv(path)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nShape:")
        print(df.shape)

        print("\nFirst 8 rows:")
        print(df.head(8).to_string(index=False))

        if "year" in df.columns:
            print("\nYear range:")
            print(df["year"].min(), "to", df["year"].max())

        if "month" in df.columns:
            print("\nMonth values:")
            print(sorted(df["month"].dropna().unique().tolist()))

            print("\nRows per month:")
            print(df.groupby("month").size().to_string())

        if "county" in df.columns:
            print("\nRows per county:")
            print(df.groupby("county").size().to_string())

if __name__ == "__main__":
    main()