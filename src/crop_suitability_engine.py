from pathlib import Path
from typing import Optional
import pandas as pd

# Project root: c-acais-ai/
ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PATHS = {
    "climate": ROOT / "data" / "processed" / "climate_features_2012_2020.csv",
    "soil": ROOT / "data" / "raw" / "soil_muranga_machakos.csv",
    "crops": ROOT / "data" / "raw" / "crop_requirements.csv",
    "rainfall_risk": ROOT / "data" / "processed" / "rainfall_risk_analysis.csv",
    "output": ROOT / "data" / "processed" / "integrated_crop_suitability.csv",
}

TARGET_COUNTY = "Murang'a"
TARGET_CROP = "Maize"

WEIGHTS = {
    "temperature": 0.30,
    "seasonal_rainfall": 0.30,
    "cdd": 0.20,
    "soil_ph": 0.20,
}

FALLBACK_WEIGHTS_NO_CDD = {
    "temperature": 0.40,
    "seasonal_rainfall": 0.35,
    "soil_ph": 0.25,
}

SEASONS = {
    "long_rains": {
        "temp_col": "tas_long_rains",
        "cdd_col": "cdd_long_rains",
    },
    "short_rains": {
        "temp_col": "tas_short_rains",
        "cdd_col": "cdd_short_rains",
    },
}

SEASONAL_MAIZE_THRESHOLDS = {
    "rainfall_opt_min": 500.0,
    "rainfall_opt_max": 800.0,
    "rainfall_abs_min": 300.0,
    "rainfall_abs_max": 1200.0,
    "cdd_opt_min": 0.0,
    "cdd_opt_max": 7.0,
    "cdd_abs_min": 0.0,
    "cdd_abs_max": 21.0,
}


def to_bool(value) -> bool:
    """Safely interpret common boolean values read from CSV files."""
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def score_range(
    value: float,
    optimal_min: float,
    optimal_max: float,
    absolute_min: float,
    absolute_max: float,
) -> Optional[float]:
    """
    Score a measurement against FAO optimal and absolute thresholds.

    Returns:
        100.0: inside optimal range
        50.0–99.0: between absolute and optimal ranges
        0.0: outside absolute range
        None: required data or valid ranges are missing
    """
    values = [value, optimal_min, optimal_max, absolute_min, absolute_max]
    if any(pd.isna(item) for item in values):
        return None
    if absolute_min > optimal_min or optimal_min > optimal_max or optimal_max > absolute_max:
        return None
    if value < absolute_min or value > absolute_max:
        return 0.0
    if optimal_min <= value <= optimal_max:
        return 100.0

    if value < optimal_min:
        width = optimal_min - absolute_min
        return 100.0 if width <= 0 else 50.0 + 49.0 * (value - absolute_min) / width

    width = absolute_max - optimal_max
    return 100.0 if width <= 0 else 99.0 - 49.0 * (value - optimal_max) / width


def get_rainfall_risk(row: pd.Series) -> tuple[str, str]:
    """Classify seasonal historical rainfall anomaly flags without scoring crops."""
    below = to_bool(row["below_baseline_p20"])
    above = to_bool(row["above_baseline_p80"])

    if below and above:
        return "CHECK_DATA", "Both low and high rainfall flags are set; inspect the source data."
    if below:
        return "LOW_RAINFALL_SIGNAL", "Seasonal rainfall is below the historical 20th-percentile threshold."
    if above:
        return "HIGH_RAINFALL_SIGNAL", "Seasonal rainfall is above the historical 80th-percentile threshold."
    return "WITHIN_REFERENCE_BAND", "Seasonal rainfall is within the normal historical reference band."


def load_inputs(
    paths: dict = DEFAULT_PATHS,
    county: str = TARGET_COUNTY,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, validate schemas, filter to Murang'a County, and coerce numeric types."""
    climate = pd.read_csv(paths["climate"])
    soil = pd.read_csv(paths["soil"])
    crops = pd.read_csv(paths["crops"])
    rainfall_risk = pd.read_csv(paths["rainfall_risk"])

    required_climate = {"county", "year", "tas_long_rains", "tas_short_rains"}
    required_soil = {"county", "ph"}
    required_crops = {
        "crop",
        "temp_opt_min", "temp_opt_max", "temp_abs_min", "temp_abs_max",
        "rainfall_opt_min", "rainfall_opt_max", "rainfall_abs_min", "rainfall_abs_max",
        "ph_opt_min", "ph_opt_max", "ph_abs_min", "ph_abs_max",
    }
    required_risk = {
        "county", "year", "season", "rainfall_total_mm",
        "rainfall_anomaly_pct", "below_baseline_p20", "above_baseline_p80",
    }

    checks = [
        ("climate", climate, required_climate),
        ("soil", soil, required_soil),
        ("crops", crops, required_crops),
        ("rainfall risk", rainfall_risk, required_risk),
    ]

    for name, frame, required in checks:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} file is missing required columns: {sorted(missing)}")

    # Scope strictly to target county (Murang'a)
    for frame in (climate, soil, rainfall_risk):
        frame["county"] = frame["county"].astype(str).str.strip()

    climate = climate[climate["county"].str.lower() == county.lower()].copy()
    soil = soil[soil["county"].str.lower() == county.lower()].copy()
    rainfall_risk = rainfall_risk[rainfall_risk["county"].str.lower() == county.lower()].copy()

    optional_climate_cols = ["pr_annual", "cdd", "cdd_long_rains", "cdd_short_rains"]
    for col in ["year", "tas_long_rains", "tas_short_rains"] + optional_climate_cols:
        if col in climate.columns:
            climate[col] = pd.to_numeric(climate[col], errors="coerce")

    for col in ["year", "rainfall_total_mm", "rainfall_anomaly_pct"]:
        rainfall_risk[col] = pd.to_numeric(rainfall_risk[col], errors="coerce")

    for col in required_crops - {"crop"}:
        crops[col] = pd.to_numeric(crops[col], errors="coerce")

    soil["ph"] = pd.to_numeric(soil["ph"], errors="coerce")

    if crops["crop"].duplicated().any():
        duplicates = crops.loc[crops["crop"].duplicated(), "crop"].tolist()
        raise ValueError(f"Duplicate crop requirements found: {duplicates}")

    return climate, soil, crops, rainfall_risk


def _resolve_cdd_value(climate_row: pd.Series, cdd_col: str) -> Optional[float]:
    """Extract seasonal CDD value, falling back to generic 'cdd' column if present."""
    if cdd_col in climate_row.index and pd.notna(climate_row[cdd_col]):
        return float(climate_row[cdd_col])
    if "cdd" in climate_row.index and pd.notna(climate_row["cdd"]):
        return float(climate_row["cdd"])
    return None


def _score_crop_for_season(
    climate_row: pd.Series,
    crop: pd.Series,
    temp_col: str,
    seasonal_rainfall_total: Optional[float],
    cdd_val: Optional[float],
    county_mean_ph: Optional[float],
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], str]:
    """Compute individual component scores and weighted preliminary suitability score."""
    is_maize = str(crop["crop"]).strip().lower() == "maize"

    temp_score = score_range(
        climate_row[temp_col],
        crop["temp_opt_min"],
        crop["temp_opt_max"],
        crop["temp_abs_min"],
        crop["temp_abs_max"],
    )

    if is_maize:
        rain_score = score_range(
            seasonal_rainfall_total,
            SEASONAL_MAIZE_THRESHOLDS["rainfall_opt_min"],
            SEASONAL_MAIZE_THRESHOLDS["rainfall_opt_max"],
            SEASONAL_MAIZE_THRESHOLDS["rainfall_abs_min"],
            SEASONAL_MAIZE_THRESHOLDS["rainfall_abs_max"],
        )
    else:
        rain_score = score_range(
            seasonal_rainfall_total,
            crop["rainfall_opt_min"],
            crop["rainfall_opt_max"],
            crop["rainfall_abs_min"],
            crop["rainfall_abs_max"],
        )

    cdd_score = score_range(
        cdd_val,
        SEASONAL_MAIZE_THRESHOLDS["cdd_opt_min"],
        SEASONAL_MAIZE_THRESHOLDS["cdd_opt_max"],
        SEASONAL_MAIZE_THRESHOLDS["cdd_abs_min"],
        SEASONAL_MAIZE_THRESHOLDS["cdd_abs_max"],
    )

    ph_score = score_range(
        county_mean_ph,
        crop["ph_opt_min"],
        crop["ph_opt_max"],
        crop["ph_abs_min"],
        crop["ph_abs_max"],
    )

    core_components = [temp_score, rain_score, ph_score]
    if any(v is None for v in core_components):
        return temp_score, rain_score, cdd_score, ph_score, None, "INCOMPLETE_INPUT"

    if cdd_score is not None:
        preliminary_score = (
            temp_score * WEIGHTS["temperature"]
            + rain_score * WEIGHTS["seasonal_rainfall"]
            + cdd_score * WEIGHTS["cdd"]
            + ph_score * WEIGHTS["soil_ph"]
        )
        return temp_score, rain_score, cdd_score, ph_score, preliminary_score, "FAO_GUARDRAIL_SCORED_WITH_CDD"

    preliminary_score = (
        temp_score * FALLBACK_WEIGHTS_NO_CDD["temperature"]
        + rain_score * FALLBACK_WEIGHTS_NO_CDD["seasonal_rainfall"]
        + ph_score * FALLBACK_WEIGHTS_NO_CDD["soil_ph"]
    )
    return temp_score, rain_score, cdd_score, ph_score, preliminary_score, "FAO_GUARDRAIL_SCORED_NO_CDD"


def run_suitability_engine(
    climate: pd.DataFrame,
    soil: pd.DataFrame,
    crops: pd.DataFrame,
    rainfall_risk: pd.DataFrame,
    target_years: Optional[list[int]] = None,
    target_county: str = TARGET_COUNTY,
    target_crop: Optional[str] = TARGET_CROP,
) -> pd.DataFrame:
    """
    Compute deterministic FAO agro-climatic suitability scores for Murang'a County
    across all shared years (2012–2020) to feed back-testing, RF training, and UI APIs.
    """
    shared_years = sorted(
        set(climate["year"].dropna().astype(int))
        & set(rainfall_risk["year"].dropna().astype(int))
    )
    if not shared_years:
        raise ValueError("No shared years exist between climate and rainfall-risk data.")

    years_to_run = target_years if target_years is not None else shared_years
    climate_filtered = climate[
        (climate["year"].isin(years_to_run))
        & (climate["county"].str.lower() == target_county.lower())
    ].copy()

    if target_crop:
        crops = crops[crops["crop"].str.lower() == target_crop.lower()].copy()

    soil_summary = (
        soil[soil["ph"].notna()]
        .groupby("county")["ph"]
        .agg(county_mean_soil_ph="mean", soil_ph_sample_count="count")
        .to_dict("index")
    )

    records = []
    for _, climate_row in climate_filtered.iterrows():
        county = climate_row["county"]
        year = int(climate_row["year"])
        soil_info = soil_summary.get(
            county, {"county_mean_soil_ph": None, "soil_ph_sample_count": 0}
        )
        county_mean_ph = soil_info["county_mean_soil_ph"]

        for season, season_cols in SEASONS.items():
            temp_col = season_cols["temp_col"]
            cdd_val = _resolve_cdd_value(climate_row, season_cols["cdd_col"])

            risk_rows = rainfall_risk[
                (rainfall_risk["county"] == county)
                & (rainfall_risk["year"] == year)
                & (rainfall_risk["season"] == season)
            ]

            if len(risk_rows) > 1:
                raise ValueError(
                    f"Duplicate rainfall-risk rows for {county}, {year}, {season}."
                )

            if risk_rows.empty:
                seasonal_rainfall_total = None
                rainfall_anomaly_pct = None
                risk_flag = "NO_RISK_DATA"
                risk_note = "No matching seasonal rainfall-risk record was found."
            else:
                risk_row = risk_rows.head(1).squeeze()
                seasonal_rainfall_total = risk_row["rainfall_total_mm"]
                rainfall_anomaly_pct = risk_row["rainfall_anomaly_pct"]
                risk_flag, risk_note = get_rainfall_risk(risk_row)

            for _, crop in crops.iterrows():
                (
                    temp_score,
                    rain_score,
                    cdd_score,
                    ph_score,
                    preliminary_score,
                    score_status,
                ) = _score_crop_for_season(
                    climate_row=climate_row,
                    crop=crop,
                    temp_col=temp_col,
                    seasonal_rainfall_total=seasonal_rainfall_total,
                    cdd_val=cdd_val,
                    county_mean_ph=county_mean_ph,
                )

                records.append({
                    "county": county,
                    "year": year,
                    "season": season,
                    "crop": crop["crop"],
                    "temperature_c": climate_row[temp_col],
                    "temperature_score": temp_score,
                    "seasonal_rainfall_total_mm": seasonal_rainfall_total,
                    "seasonal_rainfall_score": rain_score,
                    "cdd_days": cdd_val,
                    "cdd_score": cdd_score,
                    "county_mean_soil_ph": county_mean_ph,
                    "soil_ph_sample_count": soil_info["soil_ph_sample_count"],
                    "soil_ph_score": ph_score,
                    "preliminary_score": preliminary_score,
                    "score_status": score_status,
                    "seasonal_rainfall_anomaly_pct": rainfall_anomaly_pct,
                    "seasonal_rainfall_risk_flag": risk_flag,
                    "seasonal_rainfall_risk_note": risk_note,
                })

    return pd.DataFrame(records)


def main():
    climate, soil, crops, rainfall_risk = load_inputs(county=TARGET_COUNTY)
    output = run_suitability_engine(
        climate,
        soil,
        crops,
        rainfall_risk,
        target_county=TARGET_COUNTY,
        target_crop=TARGET_CROP,
    )

    DEFAULT_PATHS["output"].parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(DEFAULT_PATHS["output"], index=False)

    years = sorted(output["year"].unique().tolist())
    print(f"County: {TARGET_COUNTY} | Crop: {TARGET_CROP}")
    print(f"Processed years ({len(years)}): {years}")
    print(f"Output saved to: {DEFAULT_PATHS['output']} (shape={output.shape})")
    print("\nSeasonal Maize Suitability Results (2012–2020):")
    print(
        output.sort_values(["year", "season"])[
            [
                "year", "season", "temperature_score", "seasonal_rainfall_score",
                "cdd_score", "soil_ph_score", "preliminary_score",
                "seasonal_rainfall_risk_flag",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

