import pandas as pd

file_path = "data/raw/crop_requirements.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("CROP REQUIREMENTS DATA VALIDATION")
print("=" * 60)

print("\nNumber of crops:", len(df))

print("\nCrops:")
print(df["crop"].to_string(index=False))

print("\nNumber of columns:", len(df.columns))

print("\nColumns:")
for column in df.columns:
    print("-", column)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nFull dataset:")
print(df.to_string(index=False))