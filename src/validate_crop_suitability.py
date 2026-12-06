from pathlib import Path
import pandas as pd

from crop_suitability_engine import (
    TARGET_COUNTY,
    TARGET_CROP,
    load_inputs,
    run_suitability_engine,
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "processed"

HISTORICAL_OUTPUT = OUTPUT_DIR / "crop_suitability_historical_screening.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "crop_suitability_stability_summary.csv"


def validate_historical_suitability(
    county: str = TARGET_COUNTY,
    crop: str | None = TARGET_CROP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run multi-year historical suitability screening via crop_suitability_engine,
    enforce score integrity checks, and compute seasonal stability statistics.
    """
    climate, soil, crops, rainfall_risk = load_inputs(county=county)

    result = run_suitability_engine(
        climate=climate,
        soil=soil,
        crops=crops,
        rainfall_risk=rainfall_risk,
        target_county=county,
        target_crop=crop,
    )

    if result.empty:
        raise ValueError("The historical screening produced no records.")

    # Integrity check 1: All component and composite scores must lie within [0, 100]
    score_columns = [
        "temperature_score",
        "seasonal_rainfall_score",
        "cdd_score",
        "soil_ph_score",
        "preliminary_score",
    ]
    for column in score_columns:
        valid_mask = result[column].dropna().between(0, 100)
        if not valid_mask.all():
            raise ValueError(f"Scores outside the 0–100 range in {column}.")

    # Integrity check 2: No duplicate county-year-season-crop rows
    duplicates = result.duplicated(subset=["county", "year", "season", "crop"])
    if duplicates.any():
        raise ValueError("Duplicate county/year/season/crop assessments found.")

    # Rank crops within each county, year, and season
    result["rank_within_group"] = (
        result.groupby(["county", "year", "season"])["preliminary_score"]
        .rank(method="min", ascending=False)
    )

    # Summarize seasonal stability across all evaluated years (2012–2020)
    summary = (
        result.groupby(["county", "season", "crop"])
        .agg(
            years_assessed=("year", "nunique"),
            mean_score=("preliminary_score", "mean"),
            min_score=("preliminary_score", "min"),
            max_score=("preliminary_score", "max"),
            score_std=("preliminary_score", "std"),
            mean_rank=("rank_within_group", "mean"),
            best_rank=("rank_within_group", "min"),
            worst_rank=("rank_within_group", "max"),
        )
        .reset_index()
    )
    summary["score_range"] = summary["max_score"] - summary["min_score"]

    return result, summary


def main():
    result, summary = validate_historical_suitability(
        county=TARGET_COUNTY,
        crop=TARGET_CROP,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(HISTORICAL_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    years = sorted(result["year"].unique().tolist())
    score_columns = [
        "temperature_score",
        "seasonal_rainfall_score",
        "cdd_score",
        "soil_ph_score",
        "preliminary_score",
    ]

    print("=" * 70)
    print(f"HISTORICAL SUITABILITY VALIDATION — {TARGET_COUNTY.upper()} ({TARGET_CROP.upper()})")
    print("=" * 70)
    print(f"Years covered ({len(years)}): {years}")
    print(f"Historical screening output: {HISTORICAL_OUTPUT}")
    print(f"Stability summary output:    {SUMMARY_OUTPUT}")
    print(f"Total seasonal records:      {len(result)}")

    print("\nMissing scores:")
    print(result[score_columns].isna().sum().to_string())

    print("\nSeasonal Stability Summary (2012–2020):")
    print(
        summary[
            [
                "county", "season", "crop", "years_assessed",
                "mean_score", "min_score", "max_score", "score_std", "score_range",
            ]
        ].round(2).to_string(index=False)
    )


if __name__ == "__main__":
    main()
