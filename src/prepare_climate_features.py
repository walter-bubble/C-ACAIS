from pathlib import Path
import pandas as pd

# ============================================================
# C-ACAIS CLIMATE FEATURE ENGINEERING (MURANG'A COUNTY ONLY)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "climate_features_2012_2020.csv"

TARGET_YEARS = list(range(2012, 2021))

TARGET_COUNTY = "Murang'a"
TARGET_CODE = "KEN.13326"

SEASONS = {
    "long_rains": list((3, 4, 5)),      # March - May (MAM)
    "short_rains": list((10, 11, 12)),  # October - December (OND)
}

JOIN_KEYS = ["county", "code", "year"]


def load_monthly(variable: str, processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load a monthly processed climate CSV filtered to Murang'a County and 2012-2020."""
    file_path = processed_dir / f"climate_{variable}_monthly.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing climate file: {file_path}")

    df = pd.read_csv(file_path)
    df["county"] = df["county"].astype(str).str.strip()
    return df[
        (df["county"].str.lower() == TARGET_COUNTY.lower())
        & (df["year"].isin(TARGET_YEARS))
    ].copy()


def add_annual_feature(
    base: pd.DataFrame,
    df: pd.DataFrame,
    variable: str,
    agg: str,
    col_name: str | None = None,
) -> pd.DataFrame:
    """Aggregate a monthly climate variable annually and merge onto base."""
    target_col = col_name or f"{variable}_annual"
    grouped = (
        df.groupby(JOIN_KEYS)[variable]
        .agg(agg)
        .reset_index()
        .rename(columns={variable: target_col})
    )
    return base.merge(grouped, on=JOIN_KEYS, how="left")


def add_seasonal_feature(
    base: pd.DataFrame,
    df: pd.DataFrame,
    variable: str,
    months: list[int],
    agg: str,
    col_name: str,
) -> pd.DataFrame:
    """Aggregate a monthly climate variable over specific season months and merge onto base."""
    seasonal = df[df["month"].isin(months)]
    grouped = (
        seasonal.groupby(JOIN_KEYS)[variable]
        .agg(agg)
        .reset_index()
        .rename(columns={variable: col_name})
    )
    return base.merge(grouped, on=JOIN_KEYS, how="left")


def build_climate_features(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Build the complete annual and seasonal agrometeorological feature table for Murang'a."""
    features = pd.DataFrame(
        [
            {"county": TARGET_COUNTY, "code": TARGET_CODE, "year": year}
            for year in TARGET_YEARS
        ]
    )

    datasets = {
        var: load_monthly(var, processed_dir)
        for var in ["cdd", "cwd", "hurs", "pr", "rx1day", "rx5day", "tas", "tasmax", "tasmin"]
    }

    # 1. Rainfall (annual sum + seasonal sums)
    features = add_annual_feature(features, datasets["pr"], "pr", "sum")
    features = add_seasonal_feature(features, datasets["pr"], "pr", SEASONS["long_rains"], "sum", "long_rains")
    features = add_seasonal_feature(features, datasets["pr"], "pr", SEASONS["short_rains"], "sum", "short_rains")

    # 2. Temperature (annual means + seasonal means)
    for temp_var in ["tas", "tasmax", "tasmin"]:
        features = add_annual_feature(features, datasets[temp_var], temp_var, "mean")

    for season_name, months in SEASONS.items():
        features = add_seasonal_feature(
            features, datasets["tas"], "tas", months, "mean", f"tas_{season_name}"
        )

    # 3. Relative Humidity (annual mean + seasonal means)
    features = add_annual_feature(features, datasets["hurs"], "hurs", "mean")
    for season_name, months in SEASONS.items():
        features = add_seasonal_feature(
            features, datasets["hurs"], "hurs", months, "mean", f"hurs_{season_name}"
        )

    # 4. Dry & Wet Spells (annual max + seasonal max for CDD and CWD)
    for spell_var in ["cdd", "cwd"]:
        features = add_annual_feature(features, datasets[spell_var], spell_var, "max")
        for season_name, months in SEASONS.items():
            features = add_seasonal_feature(
                features, datasets[spell_var], spell_var, months, "max", f"{spell_var}_{season_name}"
            )

    # 5. Extreme & Multi-Day Rainfall Intensity (annual max + seasonal max)
    for rx_var in ["rx1day", "rx5day"]:
        features = add_annual_feature(features, datasets[rx_var], rx_var, "max")
        for season_name, months in SEASONS.items():
            features = add_seasonal_feature(
                features, datasets[rx_var], rx_var, months, "max", f"{rx_var}_{season_name}"
            )

    # 6. Warm Spell Duration Index (WSDI)
    wsdi_file = processed_dir / "climate_wsdi_annual.csv"
    if wsdi_file.exists():
        wsdi = pd.read_csv(wsdi_file)
        wsdi["county"] = wsdi["county"].astype(str).str.strip()
        wsdi = wsdi[
            (wsdi["county"].str.lower() == TARGET_COUNTY.lower())
            & (wsdi["year"].isin(TARGET_YEARS))
        ].copy()
        features = features.merge(wsdi[JOIN_KEYS + ["wsdi"]], on=JOIN_KEYS, how="left")

    return features.sort_values(["year"]).reset_index(drop=True)


def main():
    print("=" * 70)
    print("C-ACAIS CLIMATE FEATURE ENGINEERING — MURANG'A COUNTY (2012–2020)")
    print("=" * 70)

    features = build_climate_features()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_FILE, index=False)

    print(f"\nOutput saved to: {OUTPUT_FILE}")
    print(f"Shape: {features.shape}")
    print(f"Columns ({len(features.columns)}): {features.columns.tolist()}")
    print("\nMissing values:")
    print(features.isna().sum().to_string())


if __name__ == "__main__":
    main()
