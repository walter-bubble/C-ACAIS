
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "crop_suitability_historical_screening.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

DETAIL_OUTPUT = OUTPUT_DIR / "crop_suitability_sensitivity_details.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "crop_suitability_sensitivity_summary.csv"

# Alternative hypothetical weights for comparison.
# These are scenarios, not scientifically validated weights.
SCENARIOS = {
    "baseline": {
        "temperature": 0.40,
        "annual_rainfall": 0.30,
        "soil_ph": 0.30,
    },
    "temperature_emphasis": {
        "temperature": 0.60,
        "annual_rainfall": 0.20,
        "soil_ph": 0.20,
    },
    "rainfall_emphasis": {
        "temperature": 0.25,
        "annual_rainfall": 0.50,
        "soil_ph": 0.25,
    },
    "soil_emphasis": {
        "temperature": 0.25,
        "annual_rainfall": 0.25,
        "soil_ph": 0.50,
    },
    "equal_weights": {
        "temperature": 1 / 3,
        "annual_rainfall": 1 / 3,
        "soil_ph": 1 / 3,
    },
}


def main():
    data = pd.read_csv(INPUT_FILE)

    required_columns = {
        "county",
        "year",
        "season",
        "crop",
        "temperature_score",
        "annual_rainfall_score",
        "soil_ph_score",
    }

    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Input file is missing columns: {sorted(missing)}")

    score_columns = [
        "temperature_score",
        "annual_rainfall_score",
        "soil_ph_score",
    ]

    for column in score_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[score_columns].isna().any().any():
        raise ValueError(
            "Missing component scores found. Resolve them before sensitivity analysis."
        )

    for column in score_columns:
        if not data[column].between(0, 100).all():
            raise ValueError(f"Invalid score outside 0–100 in {column}.")

    group_columns = ["county", "year", "season"]
    detail_records = []

    for scenario_name, weights in SCENARIOS.items():
        if abs(sum(weights.values()) - 1.0) > 1e-9:
            raise ValueError(
                f"Weights for {scenario_name} do not sum to 1."
            )

        scenario_data = data.copy()
        scenario_data["scenario"] = scenario_name

        scenario_data["scenario_score"] = (
            scenario_data["temperature_score"] * weights["temperature"]
            + scenario_data["annual_rainfall_score"] * weights["annual_rainfall"]
            + scenario_data["soil_ph_score"] * weights["soil_ph"]
        )

        scenario_data["scenario_rank"] = (
            scenario_data.groupby(group_columns)["scenario_score"]
            .rank(method="min", ascending=False)
        )

        detail_records.append(
            scenario_data[
                group_columns
                + [
                    "crop",
                    "scenario",
                    "scenario_score",
                    "scenario_rank",
                ]
            ]
        )

    details = pd.concat(detail_records, ignore_index=True)

    # Save every score and ranking under every weighting scenario.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    details.to_csv(DETAIL_OUTPUT, index=False)

    # Count how often each crop ranks first.
    first_place = details.loc[details["scenario_rank"] == 1].copy()

    top_counts = (
        first_place.groupby(["scenario", "crop"])
        .size()
        .rename("first_place_count")
        .reset_index()
    )

    # Summarize average scores and rankings for each crop and scenario.
    summary = (
        details.groupby(["scenario", "county", "season", "crop"])
        .agg(
            mean_score=("scenario_score", "mean"),
            min_score=("scenario_score", "min"),
            max_score=("scenario_score", "max"),
            mean_rank=("scenario_rank", "mean"),
        )
        .reset_index()
    )

    summary = summary.merge(
        top_counts,
        on=["scenario", "crop"],
        how="left",
    )

    summary["first_place_count"] = (
        summary["first_place_count"].fillna(0).astype(int)
    )

    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("Sensitivity analysis completed.")
    print(f"Historical records: {len(data)}")
    print(f"Weighting scenarios: {len(SCENARIOS)}")
    print(f"Detailed output: {DETAIL_OUTPUT}")
    print(f"Summary output: {SUMMARY_OUTPUT}")

    print("\nFirst-place counts across all county-year-season groups:")
    print(
        top_counts.pivot(
            index="crop",
            columns="scenario",
            values="first_place_count",
        ).fillna(0).astype(int).to_string()
    )

    print("\nMean crop rankings by scenario and county:")
    print(
        summary.groupby(["scenario", "county", "crop"])["mean_rank"]
        .mean()
        .round(2)
        .to_string()
    )

    print(
        "\nInterpretation: rankings that remain high across scenarios are "
        "less sensitive to these chosen weights. This is not proof of "
        "real-world crop performance or predictive accuracy."
    )


if __name__ == "__main__":
    main()
