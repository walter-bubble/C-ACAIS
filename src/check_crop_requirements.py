from pathlib import Path
import pandas as pd

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "raw" / "crop_requirements.csv"
TARGET_CROP = "Maize"


def validate_crop_requirements(
    file_path: Path = FILE_PATH,
    target_crop: str = TARGET_CROP,
) -> pd.DataFrame:
    """Validate FAO EcoCrop requirements schema, missingness, and Maize threshold ordering."""
    if not file_path.exists():
        raise FileNotFoundError(f"Missing crop requirements file: {file_path}")

    df = pd.read_csv(file_path)
    df["crop"] = df["crop"].astype(str).str.strip()

    maize_df = df[df["crop"].str.lower() == target_crop.lower()].copy()
    if maize_df.empty:
        raise ValueError(f"Target crop '{target_crop}' not found in {file_path}")

    # Verify threshold ordering (abs_min <= opt_min <= opt_max <= abs_max)
    row = maize_df.head(1).squeeze()
    for prefix in ["temp", "rainfall", "ph"]:
        abs_min = float(row[f"{prefix}_abs_min"])
        opt_min = float(row[f"{prefix}_opt_min"])
        opt_max = float(row[f"{prefix}_opt_max"])
        abs_max = float(row[f"{prefix}_abs_max"])
        if not (abs_min <= opt_min <= opt_max <= abs_max):
            raise ValueError(
                f"Invalid {prefix} threshold bounds for {target_crop}: "
                f"{abs_min}, {opt_min}, {opt_max}, {abs_max}"
            )

    return df, maize_df


def main():
    df, maize_df = validate_crop_requirements()

    print("=" * 60)
    print("CROP REQUIREMENTS DATA VALIDATION (FAO ECOCROP)")
    print("=" * 60)
    print(f"Total crops in reference table: {len(df)}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if (missing > 0).any() else "None")

    print(f"\nVerified {TARGET_CROP} Ecological Thresholds:")
    print(maize_df.to_string(index=False))


if __name__ == "__main__":
    main()
