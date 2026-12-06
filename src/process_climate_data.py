from pathlib import Path
import pandas as pd

# ============================================================
# C-ACAIS CLIMATE DATA PROCESSING (MURANG'A COUNTY ONLY)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# CCKP county codes (scoped strictly to Murang'a County)
COUNTY_CODES = {
    "KEN.13326": "Murang'a",
}

# HD35 is excluded because almost all values are missing
EXCLUDED_VARIABLES = {
    "hd35",
}


def find_climate_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Locate all ERA5/CCKP timeseries Excel files in data/raw."""
    return sorted(
        file for file in raw_dir.glob("era5-*.xlsx")
        if "timeseries" in file.name
    )


def get_variable_name(file_name: str) -> str:
    """Extract the climate variable code from the CCKP filename."""
    parts = file_name.split("_")
    for i, part in enumerate(parts):
        if part == "timeseries" and i + 1 < len(parts):
            return parts[i + 1]
    return "unknown"


def detect_frequency(file_name: str) -> str:
    """Detect whether the CCKP file is monthly or annual."""
    if "_monthly_" in file_name:
        return "monthly"
    if "_annual_" in file_name:
        return "annual"
    return "unknown"


def process_monthly(df: pd.DataFrame, variable: str) -> tuple[Path, pd.DataFrame]:
    """Melt wide monthly columns (YYYY-MM) into long tidy format for Murang'a."""
    monthly_columns = [
        column
        for column in df.columns
        if isinstance(column, str)
        and len(column) == 7
        and column[4] == "-"
    ]

    df_long = df.melt(
        id_vars=["code", "county"],
        value_vars=monthly_columns,
        var_name="date",
        value_name=variable,
    )

    df_long["date"] = pd.to_datetime(df_long["date"], format="%Y-%m")
    df_long["year"] = df_long["date"].dt.year
    df_long["month"] = df_long["date"].dt.month

    df_long = (
        df_long[["county", "code", "year", "month", "date", variable]]
        .sort_values(["county", "date"])
        .reset_index(drop=True)
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PROCESSED_DIR / f"climate_{variable}_monthly.csv"
    df_long.to_csv(output_file, index=False)

    return output_file, df_long


def process_annual(df: pd.DataFrame, variable: str) -> tuple[Path, pd.DataFrame]:
    """Melt wide annual columns into long tidy format for Murang'a."""
    annual_columns = [
        column
        for column in df.columns
        if len(str(column)) == 7
        and str(column)[4] == "-"
        and str(column)[0:4].isdigit()
    ]

    df_long = df.melt(
        id_vars=["code", "county"],
        value_vars=annual_columns,
        var_name="date",
        value_name=variable,
    )

    df_long["year"] = df_long["date"].astype(str).str[:4].astype(int)

    df_long = (
        df_long[["county", "code", "year", variable]]
        .sort_values(["county", "year"])
        .reset_index(drop=True)
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PROCESSED_DIR / f"climate_{variable}_annual.csv"
    df_long.to_csv(output_file, index=False)

    return output_file, df_long


def process_file(file_path: Path) -> None:
    """Read, filter to Murang'a County, and transform one raw CCKP Excel file."""
    print("\n" + "=" * 70)
    print("Processing:", file_path.name)
    print("=" * 70)

    variable = get_variable_name(file_path.name)
    print("Climate variable:", variable)

    if variable in EXCLUDED_VARIABLES:
        print("SKIPPED:", variable, "has almost all values missing.")
        return

    df = pd.read_excel(file_path)
    print("Original shape:", df.shape)

    # Filter strictly to Murang'a County (KEN.13326)
    df = df[df["code"].isin(COUNTY_CODES.keys())].copy()
    df["county"] = df["code"].map(COUNTY_CODES)
    print("Selected counties:", df["county"].unique().tolist())

    frequency = detect_frequency(file_path.name)
    print("Detected frequency:", frequency)

    if frequency == "monthly":
        output_file, processed = process_monthly(df, variable)
    elif frequency == "annual":
        output_file, processed = process_annual(df, variable)
    else:
        print("WARNING: Could not determine frequency.")
        return

    print("Processed shape:", processed.shape)
    print("Missing values:", processed[variable].isna().sum())
    print("Saved:", output_file)


def main():
    print("=" * 70)
    print("C-ACAIS CLIMATE DATA PROCESSING — MURANG'A COUNTY ONLY")
    print("=" * 70)

    files = find_climate_files()
    print("\nClimate files found:", len(files))

    for file in files:
        process_file(file)

    print("\n" + "=" * 70)
    print("CLIMATE PROCESSING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
