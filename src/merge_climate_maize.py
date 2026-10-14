import pandas as pd
from pathlib import Path


# =========================
# FILE PATHS
# =========================

PROCESSED_DIR = Path("data/processed")

MAIZE_FILE = PROCESSED_DIR / "maize_muranga_machakos.csv"
CLIMATE_FILE = PROCESSED_DIR / "climate_features_2012_2020.csv"

OUTPUT_FILE = PROCESSED_DIR / "climate_maize_2012_2020.csv"


# =========================
# LOAD DATA
# =========================

maize = pd.read_csv(MAIZE_FILE)
climate = pd.read_csv(CLIMATE_FILE)


# =========================
# CLEAN COUNTY NAMES
# =========================

maize["county"] = maize["County"].str.strip()

climate["county"] = climate["county"].str.strip()


# =========================
# CONVERT MAIZE FROM
# LONG FORMAT TO WIDE FORMAT
# =========================

maize_wide = (
    maize
    .pivot_table(
        index=["county", "Year"],
        columns="Indicator",
        values="Value",
        aggfunc="first"
    )
    .reset_index()
)


# =========================
# RENAME COLUMNS
# =========================

maize_wide = maize_wide.rename(
    columns={
        "Year": "year",
        "Area (HA)": "area_ha",
        "Production (MT)": "production_mt",
        "Yield(MT/HA)": "yield_mt_ha"
    }
)


# =========================
# SELECT ONLY REQUIRED
# COLUMNS
# =========================

maize_wide = maize_wide[
    [
        "county",
        "year",
        "area_ha",
        "production_mt",
        "yield_mt_ha"
    ]
]


# =========================
# MERGE CLIMATE + MAIZE
# =========================

combined = pd.merge(
    climate,
    maize_wide,
    on=["county", "year"],
    how="inner"
)


# =========================
# SORT
# =========================

combined = combined.sort_values(
    ["county", "year"]
).reset_index(drop=True)


# =========================
# SAVE
# =========================

combined.to_csv(
    OUTPUT_FILE,
    index=False
)


# =========================
# DISPLAY RESULTS
# =========================

print("\n========================================")
print("COMBINED DATASET")
print("========================================")

print(f"Shape: {combined.shape}")

print("\nColumns:")
print(combined.columns.tolist())

print("\nData:")
print(combined.to_string(index=False))


# =========================
# CHECK MISSING VALUES
# =========================

print("\n========================================")
print("MISSING VALUES")
print("========================================")

print(
    combined.isnull().sum()
)


# =========================
# CHECK MAIZE RECORD COUNT
# =========================

print("\n========================================")
print("RECORDS PER COUNTY")
print("========================================")

print(
    combined.groupby("county")["year"]
    .count()
)


# =========================
# CHECK SUSPICIOUS VALUES
# =========================

print("\n========================================")
print("CHECKING FOR UNUSUALLY SMALL AREAS")
print("========================================")

print(
    combined[
        combined["area_ha"] < 5000
    ][
        [
            "county",
            "year",
            "area_ha",
            "production_mt",
            "yield_mt_ha"
        ]
    ].to_string(index=False)
)


print("\n========================================")
print(f"Saved to: {OUTPUT_FILE}")
print("========================================")