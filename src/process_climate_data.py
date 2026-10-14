import pandas as pd
from pathlib import Path


# ============================================================
# C-ACAIS CLIMATE DATA PROCESSING
# ============================================================

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# CCKP county codes
COUNTY_CODES = {
    "KEN.13326": "Murang'a",
    "KEN.13334": "Machakos"
}


# HD35 is excluded because almost all values are missing
EXCLUDED_VARIABLES = {
    "hd35"
}


# ============================================================
# FIND CLIMATE FILES
# ============================================================

def find_climate_files():

    files = []

    for file in RAW_DIR.glob("era5-*.xlsx"):

        if "timeseries" in file.name:
            files.append(file)

    return sorted(files)


# ============================================================
# GET VARIABLE NAME
# ============================================================

def get_variable_name(file_name):

    parts = file_name.split("_")

    for i, part in enumerate(parts):

        if part == "timeseries" and i + 1 < len(parts):
            return parts[i + 1]

    return "unknown"


# ============================================================
# DETECT DATA FREQUENCY
# ============================================================

def detect_frequency(file_name):

    if "_monthly_" in file_name:
        return "monthly"

    if "_annual_" in file_name:
        return "annual"

    return "unknown"


# ============================================================
# PROCESS MONTHLY DATA
# ============================================================

def process_monthly(df, variable):

    monthly_columns = [
        column
        for column in df.columns
        if isinstance(column, str)
        and len(column) == 7
        and column[4] == "-"
    ]

    df_long = df.melt(
        id_vars=["code", "county", "name"],
        value_vars=monthly_columns,
        var_name="date",
        value_name=variable
    )

    df_long["date"] = pd.to_datetime(
        df_long["date"],
        format="%Y-%m"
    )

    df_long["year"] = df_long["date"].dt.year

    df_long["month"] = df_long["date"].dt.month

    df_long = df_long[
        [
            "county",
            "code",
            "year",
            "month",
            "date",
            variable
        ]
    ]

    df_long = df_long.sort_values(
        ["county", "date"]
    ).reset_index(drop=True)

    output_file = (
        PROCESSED_DIR
        / f"climate_{variable}_monthly.csv"
    )

    df_long.to_csv(
        output_file,
        index=False
    )

    return output_file, df_long


# ============================================================
# PROCESS ANNUAL DATA
# ============================================================

def process_annual(df, variable):

    annual_columns = [
        column
        for column in df.columns
        if len(str(column)) == 7
        and str(column)[4] == "-"
        and str(column)[0:4].isdigit()
    ]

    df_long = df.melt(
        id_vars=["code", "name"],
        value_vars=annual_columns,
        var_name="date",
        value_name=variable
    )

    df_long["year"] = (
        df_long["date"]
        .astype(str)
        .str[:4]
        .astype(int)
    )

    df_long = df_long.rename(
        columns={
            "name": "county"
        }
    )

    df_long = df_long[
        [
            "county",
            "code",
            "year",
            variable
        ]
    ]

    df_long = df_long.sort_values(
        ["county", "year"]
    ).reset_index(drop=True)

    output_file = (
        PROCESSED_DIR
        / f"climate_{variable}_annual.csv"
    )

    df_long.to_csv(
        output_file,
        index=False
    )

    return output_file, df_long


# ============================================================
# PROCESS ONE CLIMATE FILE
# ============================================================

def process_file(file_path):

    print("\n" + "=" * 70)

    print(
        "Processing:",
        file_path.name
    )

    print("=" * 70)

    variable = get_variable_name(
        file_path.name
    )

    print(
        "Climate variable:",
        variable
    )

    # --------------------------------------------------------
    # Skip HD35
    # --------------------------------------------------------

    if variable in EXCLUDED_VARIABLES:

        print(
            "SKIPPED:",
            variable,
            "has almost all values missing."
        )

        return

    # --------------------------------------------------------
    # Read Excel file
    # --------------------------------------------------------

    df = pd.read_excel(
        file_path
    )

    print(
        "Original shape:",
        df.shape
    )

    # --------------------------------------------------------
    # Select Murang'a and Machakos
    # --------------------------------------------------------

    df = df[
        df["code"].isin(
            COUNTY_CODES.keys()
        )
    ].copy()

    print(
        "Selected counties:",
        len(df)
    )

    df["county"] = df["code"].map(
        COUNTY_CODES
    )

    # --------------------------------------------------------
    # Detect frequency from filename
    # --------------------------------------------------------

    frequency = detect_frequency(
        file_path.name
    )

    print(
        "Detected frequency:",
        frequency
    )

    # --------------------------------------------------------
    # Process monthly data
    # --------------------------------------------------------

    if frequency == "monthly":

        output_file, processed = process_monthly(
            df,
            variable
        )

    # --------------------------------------------------------
    # Process annual data
    # --------------------------------------------------------

    elif frequency == "annual":

        output_file, processed = process_annual(
            df,
            variable
        )

    # --------------------------------------------------------
    # Unknown frequency
    # --------------------------------------------------------

    else:

        print(
            "WARNING: Could not determine frequency."
        )

        return

    # --------------------------------------------------------
    # Report results
    # --------------------------------------------------------

    print(
        "Processed shape:",
        processed.shape
    )

    print(
        "Missing values:",
        processed[variable].isna().sum()
    )

    print(
        "Saved:",
        output_file
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "C-ACAIS CLIMATE DATA PROCESSING"
    )

    print("=" * 70)

    files = find_climate_files()

    print(
        "\nClimate files found:",
        len(files)
    )

    for file in files:

        process_file(file)

    print(
        "\n" + "=" * 70
    )

    print(
        "CLIMATE PROCESSING COMPLETE"
    )

    print("=" * 70)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()