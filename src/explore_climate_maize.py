import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# =========================
# FILE
# =========================

DATA_FILE = Path(
    "data/processed/climate_maize_2012_2020.csv"
)


# =========================
# LOAD DATA
# =========================

df = pd.read_csv(DATA_FILE)

print("\n========================================")
print("DATASET OVERVIEW")
print("========================================")

print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\nColumns:")
print(df.columns.tolist())


# =========================
# YIELD BY COUNTY
# =========================

print("\n========================================")
print("MAIZE YIELD BY COUNTY AND YEAR")
print("========================================")

yield_table = df[
    [
        "county",
        "year",
        "yield_mt_ha"
    ]
].sort_values(
    ["county", "year"]
)

print(
    yield_table.to_string(index=False)
)


# =========================
# AVERAGE YIELD BY COUNTY
# =========================

print("\n========================================")
print("AVERAGE YIELD BY COUNTY")
print("========================================")

county_yield = (
    df.groupby("county")["yield_mt_ha"]
    .agg(["mean", "min", "max"])
)

print(county_yield)


# =========================
# CORRELATION WITH YIELD
# =========================

print("\n========================================")
print("CORRELATION WITH MAIZE YIELD")
print("========================================")

numeric_df = df.select_dtypes(
    include="number"
)

correlations = (
    numeric_df.corr()["yield_mt_ha"]
    .sort_values(
        ascending=False
    )
)

print(correlations)


# =========================
# SAVE CORRELATIONS
# =========================

correlations.to_csv(
    "data/processed/yield_correlations.csv"
)


# =========================
# STRONGEST RELATIONSHIPS
# =========================

print("\n========================================")
print("FEATURES MOST RELATED TO YIELD")
print("========================================")

print(
    correlations[
        correlations.index != "yield_mt_ha"
    ]
    .abs()
    .sort_values(
        ascending=False
    )
)


# =========================
# YIELD TREND
# =========================

plt.figure(figsize=(10, 6))

for county in df["county"].unique():

    county_data = df[
        df["county"] == county
    ]

    plt.plot(
        county_data["year"],
        county_data["yield_mt_ha"],
        marker="o",
        label=county
    )

plt.title(
    "Maize Yield by County and Year"
)

plt.xlabel("Year")

plt.ylabel(
    "Yield (MT/HA)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# =========================
# RAINFALL VS YIELD
# =========================

plt.figure(figsize=(8, 6))

for county in df["county"].unique():

    county_data = df[
        df["county"] == county
    ]

    plt.scatter(
        county_data["pr_annual"],
        county_data["yield_mt_ha"],
        label=county
    )

plt.title(
    "Annual Rainfall vs Maize Yield"
)

plt.xlabel(
    "Annual Rainfall (mm)"
)

plt.ylabel(
    "Yield (MT/HA)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# =========================
# LONG RAINS VS YIELD
# =========================

plt.figure(figsize=(8, 6))

for county in df["county"].unique():

    county_data = df[
        df["county"] == county
    ]

    plt.scatter(
        county_data["long_rains"],
        county_data["yield_mt_ha"],
        label=county
    )

plt.title(
    "Long Rains vs Maize Yield"
)

plt.xlabel(
    "Long Rains (mm)"
)

plt.ylabel(
    "Yield (MT/HA)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# =========================
# DRY DAYS VS YIELD
# =========================

plt.figure(figsize=(8, 6))

for county in df["county"].unique():

    county_data = df[
        df["county"] == county
    ]

    plt.scatter(
        county_data["cdd_annual"],
        county_data["yield_mt_ha"],
        label=county
    )

plt.title(
    "Consecutive Dry Days vs Maize Yield"
)

plt.xlabel(
    "Maximum Consecutive Dry Days"
)

plt.ylabel(
    "Yield (MT/HA)"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


print("\n========================================")
print("EXPLORATION COMPLETE")
print("========================================")