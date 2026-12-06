from pathlib import Path
import pandas as pd

from crop_suitability_engine import TARGET_COUNTY, TARGET_CROP

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "processed" / "crop_suitability_historical_screening.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

DETAIL_OUTPUT = OUTPUT_DIR / "crop_suitability_sensitivity_details.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "crop_suitability_sensitivity_summary.csv"

# Alternative hypothetical weighting scenarios across the 4 FAO/CCKP components
SCENARIOS = {
    "baseline": {
        "temperature_score": 0.30,
        "seasonal_rainfall_score": 0.30,
        "cdd_score": 0.20,
        "soil_ph_score": 0.20,
    },
    "rainfall_emphasis": {
        "temperature_score": 0.20,
        "seasonal_rainfall_score": 0.45,
        "cdd_score": 0.20,
        "soil_ph_score": 0.15,
    },
    "dry_spell_emphasis": {
        "temperature_score": 0.20,
        "seasonal_rainfall_score": 0.25,
        "cdd_score": 0.40,
        "soil_ph_score": 0.15,
    },
    "temperature_emphasis": {
        "temperature_score": 0.45,
        "seasonal_rainfall_score": 0.25,
        "cdd_score": 0.15,
        "soil_ph_score": 0.15,
    },
    "equal_weights": {
        "temperature_score": 0.25,
        "seasonal_rainfall_score": 0.25,
        "cdd_score": 0.25,
        "soil_ph_score": 0.25,
    },
}

SCORE_COLUMNS = [
    "temperature_score",
    "seasonal_rainfall_score",
    "cdd_score",
    "soil_ph_score",
]


def run_sensitivity_analysis(
    county: str = TARGET_COUNTY,
    crop_name: str = TARGET_CROP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test how Murang'a Maize suitability scores respond to alternative component weights."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Run validate_crop_suitability.py first to generate {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)
    required_columns = {"county", "year", "season", "crop"} | set(SCORE_COLUMNS)
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Input file is missing columns: {sorted(missing)}")

    # Scope strictly to Murang'a County and Maize
    data["county"] = data["county"].astype(str).str.strip()
    data["crop"] = data["crop"].astype(str).str.strip()
    data = data[
        (data["county"].str.lower() == county.lower())
        & (data["crop"].str.lower() == crop_name.lower())
    ].copy()

    for col in SCORE_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if data[SCORE_COLUMNS].isna().any().any():
        raise ValueError("Missing component scores found. Resolve them before sensitivity analysis.")

    for col in SCORE_COLUMNS:
        if not data[col].between(0, 100).all():
            raise ValueError(f"Invalid score outside 0–100 in {col}.")

    detail_records = []
    for scenario_name, weights in SCENARIOS.items():
        if abs(sum(weights.values()) - 1.0) > 1e-9:
            raise ValueError(f"Weights for {scenario_name} do not sum to 1.")

        scenario_data = data[["county", "year", "season", "crop"]].copy()
        scenario_data["scenario"] = scenario_name
        scenario_data["scenario_score"] = sum(
            data[col] * weight for col, weight in weights.items()
        ).round(2)

        detail_records.append(scenario_data)

    details = pd.concat(detail_records, ignore_index=True)

    summary = (
        details.groupby(["scenario", "county", "season", "crop"])
        .agg(
            years_assessed=("year", "nunique"),
            mean_score=("scenario_score", "mean"),
            min_score=("scenario_score", "min"),
            max_score=("scenario_score", "max"),
            score_std=("scenario_score", "std"),
        )
        .round(2)
        .reset_index()
    )

    return details, summary


def main():
    details, summary = run_sensitivity_analysis(
        county=TARGET_COUNTY,
        crop_name=TARGET_CROP,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    details.to_csv(DETAIL_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("=" * 70)
    print(f"WEIGHT SENSITIVITY ANALYSIS — {TARGET_COUNTY.upper()} ({TARGET_CROP.upper()})")
    print("=" * 70)
    print(f"Seasons evaluated:   {len(details) // len(SCENARIOS)} (2012–2020)")
    print(f"Weighting scenarios: {len(SCENARIOS)}")
    print(f"Detailed output:     {DETAIL_OUTPUT}")
    print(f"Summary output:      {SUMMARY_OUTPUT}\n")

    print("Mean Suitability Score Across Weighting Scenarios:")
    pivot = summary.pivot(
        index="scenario",
        columns="season",
        values="mean_score",
    )
    print(pivot.to_string())

    print("\nFull Scenario Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
