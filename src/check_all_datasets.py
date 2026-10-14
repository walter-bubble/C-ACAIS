import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def inspect_file(file_path):
    print("\n" + "=" * 70)
    print(f"FILE: {file_path}")
    print("=" * 70)

    try:
        df = pd.read_csv(file_path)

        print("Rows:", len(df))
        print("Columns:", len(df.columns))

        print("\nColumn names:")
        for column in df.columns:
            print(f"  - {column}")

        print("\nMissing values:")
        missing = df.isnull().sum()
        print(missing[missing > 0])

        print("\nDuplicate rows:", df.duplicated().sum())

        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))

    except Exception as error:
        print("ERROR:", error)


print("\n")
print("#" * 70)
print("C-ACAIS DATASET INSPECTION")
print("#" * 70)

print("\nRAW DATA FILES")
print("-" * 70)

for file in sorted(RAW_DIR.glob("*.csv")):
    inspect_file(file)


print("\n\nPROCESSED DATA FILES")
print("-" * 70)

for file in sorted(PROCESSED_DIR.glob("*.csv")):
    inspect_file(file)