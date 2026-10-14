import pandas as pd
from pathlib import Path


# ============================================================
# C-ACAIS CLIMATE FEATURE ENGINEERING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "climate_features_2012_2020.csv"


# Years covered by the agricultural production dataset
TARGET_YEARS = list(range(2012, 2021))


# Kenya agricultural rainfall seasons
LONG_RAIN_MONTHS = [3, 4, 5]
SHORT_RAIN_MONTHS = [10, 11, 12]


def load_monthly(variable):

    file = PROCESSED_DIR / f"climate_{variable}_monthly.csv"

    if not file.exists():
        raise FileNotFoundError(
            f"Missing climate file: {file}"
        )

    df = pd.read_csv(file)

    df = df[
        df["year"].isin(TARGET_YEARS)
    ].copy()

    return df


def add_annual_features(base, df, variable, aggregation):

    grouped = (
        df.groupby(["county", "code", "year"])[variable]
        .agg(aggregation)
        .reset_index()
    )

    grouped = grouped.rename(
        columns={
            variable: f"{variable}_annual"
        }
    )

    base = base.merge(
        grouped,
        on=["county", "code", "year"],
        how="left"
    )

    return base


def add_seasonal_mean(base, df, variable, months, name):

    seasonal = df[
        df["month"].isin(months)
    ]

    grouped = (
        seasonal.groupby(["county", "code", "year"])[variable]
        .mean()
        .reset_index()
    )

    grouped = grouped.rename(
        columns={
            variable: name
        }
    )

    base = base.merge(
        grouped,
        on=["county", "code", "year"],
        how="left"
    )

    return base


def add_seasonal_sum(base, df, variable, months, name):

    seasonal = df[
        df["month"].isin(months)
    ]

    grouped = (
        seasonal.groupby(["county", "code", "year"])[variable]
        .sum()
        .reset_index()
    )

    grouped = grouped.rename(
        columns={
            variable: name
        }
    )

    base = base.merge(
        grouped,
        on=["county", "code", "year"],
        how="left"
    )

    return base


def add_seasonal_max(base, df, variable, months, name):

    seasonal = df[
        df["month"].isin(months)
    ]

    grouped = (
        seasonal.groupby(["county", "code", "year"])[variable]
        .max()
        .reset_index()
    )

    grouped = grouped.rename(
        columns={
            variable: name
        }
    )

    base = base.merge(
        grouped,
        on=["county", "code", "year"],
        how="left"
    )

    return base


def main():

    print("=" * 70)
    print("C-ACAIS CLIMATE FEATURE ENGINEERING")
    print("=" * 70)

    # --------------------------------------------------------
    # Create base county-year table
    # --------------------------------------------------------

    counties = [
        ("Machakos", "KEN.13334"),
        ("Murang'a", "KEN.13326")
    ]

    rows = []

    for county, code in counties:

        for year in TARGET_YEARS:

            rows.append(
                {
                    "county": county,
                    "code": code,
                    "year": year
                }
            )

    features = pd.DataFrame(rows)

    print("\nBase table:")
    print(features.shape)

    # --------------------------------------------------------
    # Load climate datasets
    # --------------------------------------------------------

    print("\nLoading climate datasets...")

    cdd = load_monthly("cdd")
    cwd = load_monthly("cwd")
    hurs = load_monthly("hurs")
    pr = load_monthly("pr")
    rx1day = load_monthly("rx1day")
    rx5day = load_monthly("rx5day")
    tas = load_monthly("tas")
    tasmax = load_monthly("tasmax")
    tasmin = load_monthly("tasmin")

    # --------------------------------------------------------
    # Rainfall
    # --------------------------------------------------------

    print("Creating rainfall features...")

    features = add_annual_features(
        features,
        pr,
        "pr",
        "sum"
    )

    features = add_seasonal_sum(
        features,
        pr,
        "pr",
        LONG_RAIN_MONTHS,
        "long_rains"
    )

    features = add_seasonal_sum(
        features,
        pr,
        "pr",
        SHORT_RAIN_MONTHS,
        "short_rains"
    )

    # --------------------------------------------------------
    # Temperature
    # --------------------------------------------------------

    print("Creating temperature features...")

    features = add_annual_features(
        features,
        tas,
        "tas",
        "mean"
    )

    features = add_annual_features(
        features,
        tasmax,
        "tasmax",
        "mean"
    )

    features = add_annual_features(
        features,
        tasmin,
        "tasmin",
        "mean"
    )

    features = add_seasonal_mean(
        features,
        tas,
        "tas",
        LONG_RAIN_MONTHS,
        "tas_long_rains"
    )

    features = add_seasonal_mean(
        features,
        tas,
        "tas",
        SHORT_RAIN_MONTHS,
        "tas_short_rains"
    )

    # --------------------------------------------------------
    # Humidity
    # --------------------------------------------------------

    print("Creating humidity features...")

    features = add_annual_features(
        features,
        hurs,
        "hurs",
        "mean"
    )

    features = add_seasonal_mean(
        features,
        hurs,
        "hurs",
        LONG_RAIN_MONTHS,
        "hurs_long_rains"
    )

    features = add_seasonal_mean(
        features,
        hurs,
        "hurs",
        SHORT_RAIN_MONTHS,
        "hurs_short_rains"
    )

    # --------------------------------------------------------
    # Dry and wet spells
    # --------------------------------------------------------

    print("Creating dry/wet spell features...")

    features = add_annual_features(
        features,
        cdd,
        "cdd",
        "max"
    )

    features = add_annual_features(
        features,
        cwd,
        "cwd",
        "max"
    )

    # --------------------------------------------------------
    # Extreme rainfall
    # --------------------------------------------------------

    print("Creating extreme rainfall features...")

    features = add_annual_features(
        features,
        rx1day,
        "rx1day",
        "max"
    )

    features = add_annual_features(
        features,
        rx5day,
        "rx5day",
        "max"
    )

    # --------------------------------------------------------
    # WSDI
    # --------------------------------------------------------

    wsdi_file = PROCESSED_DIR / "climate_wsdi_annual.csv"

    if wsdi_file.exists():

        wsdi = pd.read_csv(wsdi_file)

        wsdi = wsdi[
            wsdi["year"].isin(TARGET_YEARS)
        ].copy()

        features = features.merge(
            wsdi[
                [
                    "county",
                    "code",
                    "year",
                    "wsdi"
                ]
            ],
            on=[
                "county",
                "code",
                "year"
            ],
            how="left"
        )

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    features = features.sort_values(
        ["county", "year"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    features.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("CLIMATE FEATURE ENGINEERING COMPLETE")
    print("=" * 70)

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("\nShape:")
    print(features.shape)

    print("\nColumns:")
    print(features.columns.tolist())

    print("\nPreview:")
    print(
        features.head(10).to_string(
            index=False
        )
    )

    print("\nMissing values:")
    print(
        features.isna()
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    main()