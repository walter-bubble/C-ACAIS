from pathlib import Path
import pandas as pd

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MAIZE_FILE = PROCESSED_DIR / "maize_muranga_machakos.csv"
CLIMATE_FILE = PROCESSED_DIR / "climate_features_2012_2020.csv"
SOIL_FILE = BASE_DIR / "data" / "raw" / "soil_muranga_machakos.csv"

OUTPUT_ANNUAL_FILE = PROCESSED_DIR / "climate_maize_2012_2020.csv"
OUTPUT_SEASONAL_FILE = PROCESSED_DIR / "climate_maize_seasonal_2012_2020.csv"

def load_and_pivot_maize(maize_path: Path = MAIZE_FILE) -> pd.DataFrame:
    """Load long-format NIPFN/KilimoData maize records and pivot to wide county-year format."""
    if not maize_path.exists():
        raise FileNotFoundError(f"Missing maize dataset: {maize_path}")

    maize = pd.read_csv(maize_path)
    maize["county"] = maize["County"].astype(str).str.strip()
    maize["Year"] = pd.to_numeric(maize["Year"], errors="coerce").astype("Int64")
    maize["Value"] = pd.to_numeric(
        maize["Value"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )

    maize_wide = (
        maize.pivot_table(
            index=["county", "Year"],
            columns="Indicator",
            values="Value",
            aggfunc="first",
        )
        .reset_index()
        .rename(
            columns={
                "Year": "year",
                "Area (HA)": "area_ha",
                "Production (MT)": "production_mt",
                "Yield(MT/HA)": "yield_mt_ha",
            }
        )
    )

    required_cols = ["county", "year", "area_ha", "production_mt", "yield_mt_ha"]
    missing = set(required_cols) - set(maize_wide.columns)
    if missing:
        raise ValueError(f"Pivoted maize data missing columns: {sorted(missing)}")

    return maize_wide[required_cols].copy()


def build_combined_dataset(
    maize_path: Path = MAIZE_FILE,
    climate_path: Path = CLIMATE_FILE,
    soil_path: Path = SOIL_FILE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Merge annual climate features, county soil summaries, and maize production records,
    and expand into a seasonal (long_rains / short_rains) modelling table.
    """
    if not climate_path.exists():
        raise FileNotFoundError(f"Missing climate features file: {climate_path}")

    maize_wide = load_and_pivot_maize(maize_path)
    climate = pd.read_csv(climate_path)
    climate["county"] = climate["county"].astype(str).str.strip()
    climate["year"] = pd.to_numeric(climate["year"], errors="coerce").astype("Int64")

    combined = (
        pd.merge(climate, maize_wide, on=["county", "year"], how="inner")
        .sort_values(["county", "year"])
        .reset_index(drop=True)
    )

    if soil_path.exists():
        soil = pd.read_csv(soil_path)
        soil["county"] = soil["county"].astype(str).str.strip()
        numeric_soil_cols = [
            col for col in ["ph", "sand", "silt", "clay", "organic_carbon"]
            if col in soil.columns
        ]
        if numeric_soil_cols:
            for col in numeric_soil_cols:
                soil[col] = pd.to_numeric(soil[col], errors="coerce")
            soil_agg = (
                soil.groupby("county")[numeric_soil_cols]
                .mean()
                .add_prefix("soil_")
                .reset_index()
            )
            combined = combined.merge(soil_agg, on="county", how="left")

    county_medians = combined.groupby("county")["yield_mt_ha"].transform("median")
    combined["yield_above_county_median"] = (combined["yield_mt_ha"] >= county_medians).astype(int)

    seasonal_rows = []
    for _, row in combined.iterrows():
        for season in ["long_rains", "short_rains"]:
            seasonal_rows.append({
                "county": row["county"],
                "code": row.get("code"),
                "year": int(row["year"]),
                "season": season,
                "seasonal_rain_mm": row.get(season),
                "seasonal_temp_c": row.get(f"tas_{season}"),
                "seasonal_hurs_pct": row.get(f"hurs_{season}"),
                "seasonal_cdd_days": row.get(f"cdd_{season}", row.get("cdd_annual")),
                "seasonal_cwd_days": row.get(f"cwd_{season}", row.get("cwd_annual")),
                "seasonal_rx1day_mm": row.get(f"rx1day_{season}", row.get("rx1day_annual")),
                "seasonal_rx5day_mm": row.get(f"rx5day_{season}", row.get("rx5day_annual")),
                "soil_ph": row.get("soil_ph"),
                "area_ha": row["area_ha"],
                "production_mt": row["production_mt"],
                "yield_mt_ha": row["yield_mt_ha"],
                "yield_above_county_median": row["yield_above_county_median"],
            })

    seasonal_df = pd.DataFrame(seasonal_rows)
    return combined, seasonal_df


def main():
    combined, seasonal_df = build_combined_dataset()

    OUTPUT_ANNUAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_ANNUAL_FILE, index=False)
    seasonal_df.to_csv(OUTPUT_SEASONAL_FILE, index=False)

    print("=" * 60)
    print("MERGED CLIMATE-MAIZE DATASET SUMMARY (MURANG'A)")
    print("=" * 60)
    print(f"Annual dataset saved to:   {OUTPUT_ANNUAL_FILE} (shape={combined.shape})")
    print(f"Seasonal dataset saved to: {OUTPUT_SEASONAL_FILE} (shape={seasonal_df.shape})")
    print("\nRecords per county:")
    print(combined.groupby("county")["year"].count().to_string())
    print("\nMissing values (Annual):")
    missing = combined.isnull().sum()
    print(missing[missing > 0].to_string() if (missing > 0).any() else "None")


if __name__ == "__main__":
    main()
