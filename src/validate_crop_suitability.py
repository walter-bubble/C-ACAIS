from pathlib import Path

import pandas as pd

from crop_suitability_engine import (
    SEASONS,
    WEIGHTS,
    get_rainfall_risk,
    load_inputs,
    score_range,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed"

HISTORICAL_OUTPUT = OUTPUT_DIR / "crop_suitability_historical_screening.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "crop_suitability_stability_summary.csv"


def main():
    climate, soil, crops, rainfall_risk = load_inputs()

    # Use only years available in both climate and rainfall-risk datasets.
    climate_years = set(climate["year"].dropna().astype(int))
    risk_years = set(rainfall_risk["year"].dropna().astype(int))
    years = sorted(climate_years & risk_years)

    if not years:
        raise ValueError("No common years found in the climate and rainfall data.")

    records = []

    for year in years:
        climate_year = climate.loc[climate["year"] == year]

        for _, climate_row in climate_year.iterrows():
            county = climate_row["county"]

            county_soil = soil.loc[
                (soil["county"] == county) & soil["ph"].notna()
            ]

            mean_ph = (
                county_soil["ph"].mean()
                if not county_soil.empty
                else None
            )

            for season, temperature_column in SEASONS.items():
                risk_matches = rainfall_risk.loc[
                    (rainfall_risk["county"] == county)
                    & (rainfall_risk["year"] == year)
                    & (rainfall_risk["season"] == season)
                ]

                if len(risk_matches) > 1:
                    raise ValueError(
                        f"Duplicate risk records: {county}, {year}, {season}"
                    )

                if risk_matches.empty:
                    seasonal_rainfall = None
                    anomaly_pct = None
                    risk_flag = "NO_RISK_DATA"
                    risk_note = "No matching historical rainfall record."
                else:
                    risk_row = risk_matches.iloc[0]
                    seasonal_rainfall = risk_row["rainfall_total_mm"]
                    anomaly_pct = risk_row["rainfall_anomaly_pct"]
                    risk_flag, risk_note = get_rainfall_risk(risk_row)

                for _, crop in crops.iterrows():
                    temp_score = score_range(
                        climate_row[temperature_column],
                        crop["temp_opt_min"],
                        crop["temp_opt_max"],
                        crop["temp_abs_min"],
                        crop["temp_abs_max"],
                    )

                    annual_rain_score = score_range(
                        climate_row["pr_annual"],
                        crop["rainfall_opt_min"],
                        crop["rainfall_opt_max"],
                        crop["rainfall_abs_min"],
                        crop["rainfall_abs_max"],
                    )

                    ph_score = score_range(
                        mean_ph,
                        crop["ph_opt_min"],
                        crop["ph_opt_max"],
                        crop["ph_abs_min"],
                        crop["ph_abs_max"],
                    )

                    components = {
                        "temperature": temp_score,
                        "annual_rainfall": annual_rain_score,
                        "soil_ph": ph_score,
                    }

                    if any(value is None for value in components.values()):
                        composite = None
                        status = "INCOMPLETE_INPUT"
                    else:
                        composite = sum(
                            components[name] * WEIGHTS[name]
                            for name in WEIGHTS
                        )
                        status = "PRELIMINARY_SCREENING_ONLY"

                    records.append({
                        "county": county,
                        "year": year,
                        "season": season,
                        "crop": crop["crop"],
                        "temperature_score": temp_score,
                        "annual_rainfall_score": annual_rain_score,
                        "soil_ph_score": ph_score,
                        "preliminary_score": composite,
                        "score_status": status,
                        "seasonal_rainfall_total_mm": seasonal_rainfall,
                        "seasonal_rainfall_anomaly_pct": anomaly_pct,
                        "seasonal_rainfall_risk_flag": risk_flag,
                        "seasonal_rainfall_risk_note": risk_note,
                    })

    result = pd.DataFrame(records)

    if result.empty:
        raise ValueError("The historical screening produced no records.")

    # Basic integrity checks.
    score_columns = [
        "temperature_score",
        "annual_rainfall_score",
        "soil_ph_score",
        "preliminary_score",
    ]

    for column in score_columns:
        invalid = result[column].dropna().between(0, 100)
        if not invalid.all():
            raise ValueError(f"Scores outside the 0–100 range in {column}.")

    duplicates = result.duplicated(
        subset=["county", "year", "season", "crop"]
    )

    if duplicates.any():
        raise ValueError("Duplicate county/year/season/crop assessments found.")

    # Rank crops within each county, year and season.
    result["rank_within_group"] = (
        result.groupby(["county", "year", "season"])["preliminary_score"]
        .rank(method="min", ascending=False)
    )

    # Save every historical screening record.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(HISTORICAL_OUTPUT, index=False)

    # Summarize how much each crop's score varies across historical years.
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
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("Historical screening completed.")
    print(f"Years covered: {years}")
    print(f"Historical output: {HISTORICAL_OUTPUT}")
    print(f"Stability summary: {SUMMARY_OUTPUT}")
    print(f"Historical records: {len(result)}")
    print(f"Duplicate assessments: {duplicates.sum()}")

    print("\nMissing scores:")
    print(result[score_columns].isna().sum())

    print("\nRecords per county, year and season:")
    print(
        result.groupby(["county", "year", "season"])
        .size()
        .value_counts()
        .sort_index()
        .rename("number_of_groups")
    )

    print("\nCrops with the highest mean screening scores:")
    for (county, season), group in summary.groupby(["county", "season"]):
        print(f"\n{county} — {season}")
        print(
            group.sort_values("mean_score", ascending=False)[
                ["crop", "mean_score", "min_score", "max_score", "mean_rank"]
            ].round(2).to_string(index=False)
        )


if __name__ == "__main__":
    main()