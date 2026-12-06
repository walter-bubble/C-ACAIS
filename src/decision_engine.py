from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from database import DB_PATH, get_connection, init_db, log_simulation, seed_database

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

SEASONAL_MAIZE_FILE = PROCESSED_DIR / "climate_maize_seasonal_2012_2020.csv"
MODEL_ARTIFACT_PATH = MODELS_DIR / "rf_planting_model.joblib"

TARGET_COUNTY = "Murang'a"

RF_FEATURES = [
    "seasonal_rain_mm",
    "seasonal_temp_c",
    "seasonal_hurs_pct",
    "seasonal_cdd_days",
    "seasonal_cwd_days",
    "seasonal_rx5day_mm",
]

# Multi-Criteria Expected Utility weights (Utility Maximization Theory)
BASE_EU_WEIGHTS = {
    "moisture_adequacy": 0.45,
    "dry_spell_safety": 0.35,
    "season_length": 0.20,
}

# Risk-tolerance adjustments (reflects farmer risk preferences in Section 2.2.1)
RISK_TOLERANCE_PROFILES = {
    "conservative": {"moisture_adequacy": 0.40, "dry_spell_safety": 0.45, "season_length": 0.15},
    "balanced": {"moisture_adequacy": 0.45, "dry_spell_safety": 0.35, "season_length": 0.20},
    "aggressive": {"moisture_adequacy": 0.50, "dry_spell_safety": 0.25, "season_length": 0.25},
}


def train_or_load_rf_model(force_retrain: bool = False) -> dict:
    """Train Random Forest on Murang'a seasonal climate-yield data and persist with joblib."""
    if MODEL_ARTIFACT_PATH.exists() and not force_retrain:
        return joblib.load(MODEL_ARTIFACT_PATH)

    if not SEASONAL_MAIZE_FILE.exists():
        raise FileNotFoundError(
            f"Missing seasonal training dataset: {SEASONAL_MAIZE_FILE}. "
            "Run merge_climate_maize.py first."
        )

    df = pd.read_csv(SEASONAL_MAIZE_FILE)
    df["county"] = df["county"].astype(str).str.strip()
    df = df[df["county"].str.lower() == TARGET_COUNTY.lower()].copy()

    available_features = [c for c in RF_FEATURES if c in df.columns]
    clean_df = df.dropna(subset=available_features + ["yield_above_county_median"]).copy()

    X = clean_df[available_features]
    y = clean_df["yield_above_county_median"].astype(int)

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=3,
        min_samples_leaf=2,
        random_state=42,
    )
    rf.fit(X, y)

    artifact = {
        "model": rf,
        "features": available_features,
        "feature_medians": X.median().to_dict(),
        "training_samples": len(clean_df),
        "county": TARGET_COUNTY,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_ARTIFACT_PATH)
    return artifact


def infer_season_from_month(month: int) -> tuple[str, str]:
    """Map calendar month in Murang'a County to agricultural season."""
    if month in (2, 3, 4, 5, 6):
        return "long_rains", "Long Rains (MAM)"
    if month in (9, 10, 11, 12, 1):
        return "short_rains", "Short Rains (OND)"
    return "dry_transition", "Off-Season Dry Transition (Jul–Aug)"


def get_muranga_climatology(month: int, db_path: Path = DB_PATH) -> dict:
    """Retrieve historical Murang'a monthly climatology & mean soil pH from SQLite."""
    if not db_path.exists():
        seed_database(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                AVG(pr_mm) AS mean_pr_mm,
                AVG(cdd_days) AS mean_cdd_days,
                AVG(cwd_days) AS mean_cwd_days,
                AVG(tas_c) AS mean_tas_c,
                AVG(hurs_pct) AS mean_hurs_pct,
                COUNT(*) AS sample_years
            FROM weather_monthly
            WHERE LOWER(county) = LOWER(?) AND month = ?
            """,
            (TARGET_COUNTY, month),
        ).fetchone()

        soil_row = conn.execute(
            "SELECT AVG(ph) AS mean_ph, COUNT(*) AS soil_points FROM soil_profiles WHERE LOWER(county) = LOWER(?)",
            (TARGET_COUNTY,),
        ).fetchone()

    return {
        "mean_pr_mm": round(float(row["mean_pr_mm"] or 90.0), 1),
        "mean_cdd_days": round(float(row["mean_cdd_days"] or 7.0), 1),
        "mean_cwd_days": round(float(row["mean_cwd_days"] or 12.0), 1),
        "mean_tas_c": round(float(row["mean_tas_c"] or 20.5), 1),
        "mean_hurs_pct": round(float(row["mean_hurs_pct"] or 72.0), 1),
        "sample_years": int(row["sample_years"] or 0),
        "mean_soil_ph": round(float(soil_row["mean_ph"] or 5.63), 2),
        "soil_points": int(soil_row["soil_points"] or 0),
    }


def _clamp01(val: float) -> float:
    return float(np.clip(val, 0.0, 1.0))


def _estimate_remaining_season_rain(candidate_dt: date, db_path: Path = DB_PATH) -> float:
    """Sum historical Murang'a rainfall across the remaining ~110 days of the growing cycle."""
    cycle_months = sorted({(candidate_dt + timedelta(days=30 * i)).month for i in range(4)})
    total_mm = 0.0
    for m in cycle_months:
        clim = get_muranga_climatology(m, db_path)
        total_mm += clim["mean_pr_mm"]
    return round(total_mm, 1)


def evaluate_planting_decision(
    candidate_date: str,
    observed_7d_rain_mm: float,
    forecast_14d_rain_mm: float,
    forecast_dry_spell_days: float,
    delay_days: int = 10,
    temperature_c: Optional[float] = None,
    humidity_pct: Optional[float] = None,
    risk_tolerance: str = "balanced",
    save_to_db: bool = True,
) -> dict:
    """
    Compare 'Plant Immediately' vs. 'Wait for a Later Date' for Murang'a maize farmers
    using the hybrid Random Forest model, FAO-56 moisture rules, and Expected Utility.
    """
    dt_now = datetime.strptime(candidate_date, "%Y-%m-%d").date()
    dt_wait = dt_now + timedelta(days=int(delay_days))

    season_key, season_label = infer_season_from_month(dt_now.month)
    clim_now = get_muranga_climatology(dt_now.month)
    clim_wait = get_muranga_climatology(dt_wait.month)

    temp_val = float(temperature_c) if temperature_c is not None else clim_now["mean_tas_c"]
    hurs_val = float(humidity_pct) if humidity_pct is not None else clim_now["mean_hurs_pct"]

    # 1. Predict empirical seasonal suitability probability with Random Forest
    artifact = train_or_load_rf_model()
    rf_model = artifact["model"]
    medians = artifact["feature_medians"]

    rem_rain_now = _estimate_remaining_season_rain(dt_now)
    rem_rain_wait = _estimate_remaining_season_rain(dt_wait)

    feature_vector = pd.DataFrame([{
        "seasonal_rain_mm": rem_rain_now,
        "seasonal_temp_c": temp_val,
        "seasonal_hurs_pct": hurs_val,
        "seasonal_cdd_days": max(float(forecast_dry_spell_days), clim_now["mean_cdd_days"]),
        "seasonal_cwd_days": medians.get("seasonal_cwd_days", clim_now["mean_cwd_days"]),
        "seasonal_rx5day_mm": max(float(observed_7d_rain_mm), medians.get("seasonal_rx5day_mm", 45.0)),
    }])[artifact["features"]]

    rf_prob = float(rf_model.predict_proba(feature_vector)[0][1])

    # 2. FAO-56 / EcoCrop Biological Guardrails
    guardrail_warnings = []
    if season_key == "dry_transition":
        guardrail_warnings.append(
            "Selected date falls in Murang'a's July–August dry transition; rain-fed sowing carries high crop failure risk."
        )
    if observed_7d_rain_mm < 20.0 and forecast_14d_rain_mm < 25.0:
        guardrail_warnings.append(
            "Cumulative moisture (<20 mm past 7d and <25 mm next 14d) is below FAO maize germination threshold."
        )
    if forecast_dry_spell_days >= 10:
        guardrail_warnings.append(
            f"Projected {forecast_dry_spell_days:.0f}-day consecutive dry spell risks seedling desiccation after emergence."
        )
    if not (15.0 <= temp_val <= 30.0):
        guardrail_warnings.append(
            f"Air temperature ({temp_val:.1f} °C) lies outside FAO maize optimal thermal range (18–28 °C)."
        )

    weights = RISK_TOLERANCE_PROFILES.get(risk_tolerance.lower(), BASE_EU_WEIGHTS)

    # 3. Evaluate Option A: PLANT IMMEDIATELY
    # Germination requires ~25 mm recent/imminent rain + good 14-day follow-up (~50 mm)
    moisture_now = _clamp01(
        0.45 * _clamp01(observed_7d_rain_mm / 30.0)
        + 0.35 * _clamp01(forecast_14d_rain_mm / 55.0)
        + 0.20 * _clamp01((hurs_val - 45.0) / 35.0)
    )
    dry_safety_now = _clamp01(1.0 - (max(float(forecast_dry_spell_days) - 3.0, 0.0) / 12.0))
    if observed_7d_rain_mm < 15.0 or forecast_dry_spell_days >= 10:
        dry_safety_now *= 0.65  # FAO false-onset guardrail penalty

    season_len_now = _clamp01(rem_rain_now / 380.0)
    if season_key == "dry_transition":
        season_len_now *= 0.35

    eu_now = 100.0 * (
        weights["moisture_adequacy"] * (0.80 * moisture_now + 0.20 * rf_prob)
        + weights["dry_spell_safety"] * (0.80 * dry_safety_now + 0.20 * rf_prob)
        + weights["season_length"] * season_len_now
    )

    # 4. Evaluate Option B: WAIT FOR LATER DATE (+delay_days)
    # Waiting trades off shorter remaining growing season against expected rainfall buildup
    expected_wait_14d_rain = 0.55 * float(forecast_14d_rain_mm) + 0.45 * (clim_wait["mean_pr_mm"] * 0.5)
    moisture_wait = _clamp01(
        0.65 * _clamp01(expected_wait_14d_rain / 50.0)
        + 0.35 * _clamp01(clim_wait["mean_pr_mm"] / 120.0)
    )
    # Waiting avoids the immediate dry spell if rains are ramping up historically
    wait_cdd_est = max(float(forecast_dry_spell_days) * 0.55, clim_wait["mean_cdd_days"] * 0.85)
    dry_safety_wait = _clamp01(1.0 - (max(wait_cdd_est - 3.0, 0.0) / 14.0))

    delay_penalty = max(0.75, 1.0 - (int(delay_days) / 90.0))
    season_len_wait = delay_penalty * _clamp01(rem_rain_wait / 380.0)
    if season_key == "dry_transition":
        season_len_wait *= 0.45

    eu_wait = 100.0 * (
        weights["moisture_adequacy"] * (0.75 * moisture_wait + 0.25 * rf_prob)
                + weights["dry_spell_safety"] * (0.75 * dry_safety_wait + 0.25 * rf_prob)
        + weights["season_length"] * season_len_wait
    )

    eu_now = round(eu_now, 2)
    eu_wait = round(eu_wait, 2)
    utility_diff = round(abs(eu_now - eu_wait), 2)

    if season_key == "dry_transition" and max(eu_now, eu_wait) < 45.0:
        recommendation = "DEFER_TO_NEXT_SEASON"
        headline = "Defer Sowing — Off-Season Dry Period"
    elif eu_now >= eu_wait:
        recommendation = "PLANT_NOW"
        headline = "Plant Immediately"
    else:
        recommendation = "WAIT"
        headline = f"Wait {delay_days} Days (Target: {dt_wait.isoformat()})"

    # Explicit uncertainty & confidence communication (Section 2.2.4)
    if utility_diff >= 10.0 and clim_now["sample_years"] >= 30:
        confidence_level = "High"
    elif utility_diff >= 4.0:
        confidence_level = "Moderate"
    else:
        confidence_level = "Low (Close Trade-Off)"

    result = {
        "county": TARGET_COUNTY,
        "crop": "Maize (Zea mays)",
        "candidate_date": dt_now.isoformat(),
        "delayed_date": dt_wait.isoformat(),
        "delay_days": int(delay_days),
        "season": season_key,
        "season_label": season_label,
        "risk_tolerance": risk_tolerance.lower(),
        "temperature_c": round(temp_val, 1),
        "humidity_pct": round(hurs_val, 1),
        "rf_favorable_probability_pct": round(rf_prob * 100, 1),
        "recommendation": recommendation,
        "headline": headline,
        "utility_margin": utility_diff,
        "confidence_level": confidence_level,
        "guardrail_warnings": guardrail_warnings,
        "uncertainty_note": (
            "Comparative scores combine 1950–2025 Murang'a climatology, 2012–2020 yield patterns, "
            "and your short-term weather inputs. Weather forecasts carry inherent uncertainty; "
            "outputs guide risk trade-offs rather than guarantee harvest yields."
        ),
        "muranga_baseline": {
            "historical_month_rain_mm": clim_now["mean_pr_mm"],
            "historical_month_cdd_days": clim_now["mean_cdd_days"],
            "delayed_month_rain_mm": clim_wait["mean_pr_mm"],
            "county_mean_soil_ph": clim_now["mean_soil_ph"],
        },
        "plant_now": {
            "expected_utility": eu_now,
            "moisture_adequacy_pct": round(moisture_now * 100, 1),
            "dry_spell_safety_pct": round(dry_safety_now * 100, 1),
            "season_length_adequacy_pct": round(season_len_now * 100, 1),
            "estimated_cycle_rain_mm": rem_rain_now,
        },
        "wait_option": {
            "expected_utility": eu_wait,
            "moisture_adequacy_pct": round(moisture_wait * 100, 1),
            "dry_spell_safety_pct": round(dry_safety_wait * 100, 1),
            "season_length_adequacy_pct": round(season_len_wait * 100, 1),
            "estimated_cycle_rain_mm": rem_rain_wait,
        },
    }

    if save_to_db:
        payload = {
            "observed_7d_rain_mm": observed_7d_rain_mm,
            "forecast_14d_rain_mm": forecast_14d_rain_mm,
            "forecast_dry_spell_days": forecast_dry_spell_days,
        }
        result["simulation_id"] = log_simulation(payload, result)

    return result


if __name__ == "__main__":
    # Quick smoke test simulating a false rain onset in mid-March in Murang'a
    sample = evaluate_planting_decision(
        candidate_date="2026-03-15",
        observed_7d_rain_mm=12.0,
        forecast_14d_rain_mm=18.0,
        forecast_dry_spell_days=11.0,
        delay_days=10,
        risk_tolerance="balanced",
    )
    print("=" * 65)
    print(f"LIVE DECISION ENGINE TEST — {sample['county']} ({sample['season_label']})")
    print("=" * 65)
    print(f"Recommendation:    {sample['headline']} (Confidence: {sample['confidence_level']})")
    print(f"EU Plant Now:      {sample['plant_now']['expected_utility']} / 100")
    print(f"EU Wait (+10d):    {sample['wait_option']['expected_utility']} / 100")
    print(f"RF Suitability:    {sample['rf_favorable_probability_pct']}%")
    print(f"Warnings:          {sample['guardrail_warnings']}")

