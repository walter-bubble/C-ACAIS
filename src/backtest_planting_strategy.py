from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

SEASONAL_MAIZE_FILE = PROCESSED_DIR / "climate_maize_seasonal_2012_2020.csv"
MONTHLY_FILES = {
    "pr": PROCESSED_DIR / "climate_pr_monthly.csv",
    "cdd": PROCESSED_DIR / "climate_cdd_monthly.csv",
    "cwd": PROCESSED_DIR / "climate_cwd_monthly.csv",
    "tas": PROCESSED_DIR / "climate_tas_monthly.csv",
    "hurs": PROCESSED_DIR / "climate_hurs_monthly.csv",
}

OUTPUT_DETAIL_FILE = PROCESSED_DIR / "backtest_muranga_2012_2020_details.csv"
OUTPUT_SUMMARY_FILE = PROCESSED_DIR / "backtest_muranga_summary_comparison.csv"

TARGET_COUNTY = "Murang'a"
TARGET_YEARS = list(range(2012, 2021))

# Traditional Fixed Calendar vs. Delayed Window (Month indices)
SEASON_WINDOWS = {
    "long_rains": {
        "fixed_month": 3,     # March (Fixed Calendar)
        "delayed_month": 4,   # April (Wait window)
        "tail_month": 5,      # May (Remaining season)
    },
    "short_rains": {
        "fixed_month": 10,    # October (Fixed Calendar)
        "delayed_month": 11,  # November (Wait window)
        "tail_month": 12,     # December (Remaining season)
    },
}

# Agronomic & Expected Utility parameters (FAO-56 / Utility Maximization)
GERMINATION_MIN_RAIN_MM = 60.0    # Minimum monthly onset rain for reliable germination
GERMINATION_OPT_RAIN_MM = 120.0   # Optimal onset monthly rain
CRITICAL_CDD_DAYS = 12.0          # Dry-spell threshold risking seedling desiccation
REMAINING_SEASON_MIN_MM = 220.0   # Minimum rainfall needed after delayed sowing

EU_WEIGHTS = {
    "moisture_adequacy": 0.45,
    "dry_spell_safety": 0.35,
    "season_length": 0.20,
}


def load_monthly_panel(county: str = TARGET_COUNTY) -> pd.DataFrame:
    """Merge monthly CCKP climate indicators into a single county-year-month panel."""
    merged = None
    for var, path in MONTHLY_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing monthly climate file: {path}")
        df = pd.read_csv(path)
        df["county"] = df["county"].astype(str).str.strip()
        df = df[
            (df["county"].str.lower() == county.lower())
            & (df["year"].isin(TARGET_YEARS))
        ][["county", "year", "month", var]].copy()

        merged = df if merged is None else merged.merge(df, on=["county", "year", "month"], how="outer")

    return merged.sort_values(["year", "month"]).reset_index(drop=True)


def _clamp01(val: float) -> float:
    return float(np.clip(val, 0.0, 1.0))


def compute_expected_utility(
    onset_pr: float,
    onset_cdd: float,
    onset_hurs: float,
    rf_favorable_prob: float,
    remaining_rain_mm: float,
    is_delayed: bool,
) -> dict:
    """
    Compute Multi-Criteria Expected Utility (0-100 scale) for a candidate planting window.
    Combines Random Forest empirical probability with FAO crop-water guardrails.
    """
    rain_ratio = _clamp01((onset_pr - 20.0) / (GERMINATION_OPT_RAIN_MM - 20.0))
    humidity_factor = _clamp01((onset_hurs - 45.0) / 35.0) if pd.notna(onset_hurs) else 0.7
    moisture_score = 0.65 * rain_ratio + 0.15 * humidity_factor + 0.20 * rf_favorable_prob

    cdd_safety = _clamp01(1.0 - (max(onset_cdd - 4.0, 0.0) / 18.0))
    if onset_pr < GERMINATION_MIN_RAIN_MM or onset_cdd > CRITICAL_CDD_DAYS:
        cdd_safety *= 0.65  # FAO biological guardrail penalty for false rain onset
    dry_spell_safety = 0.75 * cdd_safety + 0.25 * rf_favorable_prob

    rem_ratio = _clamp01(remaining_rain_mm / REMAINING_SEASON_MIN_MM)
    base_length_factor = 0.78 if is_delayed else 1.00
    season_length_score = base_length_factor * (0.40 + 0.60 * rem_ratio)

    expected_utility = 100.0 * (
        EU_WEIGHTS["moisture_adequacy"] * moisture_score
        + EU_WEIGHTS["dry_spell_safety"] * dry_spell_safety
        + EU_WEIGHTS["season_length"] * season_length_score
    )

    return {
        "expected_utility": round(expected_utility, 2),
        "moisture_score": round(moisture_score * 100, 1),
        "dry_spell_safety": round(dry_spell_safety * 100, 1),
        "season_length_score": round(season_length_score * 100, 1),
    }


def train_and_predict_loyo(seasonal_df: pd.DataFrame) -> pd.DataFrame:
    """
    Train Random Forest using Leave-One-Year-Out (LOYO) cross-validation so each
    Murang'a test year is predicted out-of-sample without data leakage.
    """
    feature_cols = [
        "seasonal_rain_mm",
        "seasonal_temp_c",
        "seasonal_hurs_pct",
        "seasonal_cdd_days",
        "seasonal_cwd_days",
        "seasonal_rx5day_mm",
    ]
    available_features = [c for c in feature_cols if c in seasonal_df.columns]
    df = seasonal_df.dropna(subset=available_features + ["yield_above_county_median"]).copy()

    df["rf_favorable_prob"] = np.nan
    df["rf_pred_favorable"] = np.nan

    for test_year in sorted(df["year"].unique()):
        train_mask = df["year"] != test_year
        test_mask = df["year"] == test_year

        X_train = df.loc[train_mask, available_features]
        y_train = df.loc[train_mask, "yield_above_county_median"]
        X_test = df.loc[test_mask, available_features]

        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=3,
            min_samples_leaf=2,
            random_state=42,
        )
        rf.fit(X_train, y_train)

        probs = rf.predict_proba(X_test)[:, 1]
        df.loc[test_mask, "rf_favorable_prob"] = probs
        df.loc[test_mask, "rf_pred_favorable"] = (probs >= 0.5).astype(int)

    return df


def _get_month_row(monthly_df: pd.DataFrame, year: int, month: int) -> pd.Series:
    """Safely extract a single year-month row as a Series."""
    subset = monthly_df[(monthly_df["year"] == year) & (monthly_df["month"] == month)]
    if subset.empty:
        raise ValueError(f"Missing monthly climate record for year={year}, month={month}")
    return subset.head(1).squeeze()


def run_historical_backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Murang'a back-test comparing Hybrid DSS vs. Fixed Calendar."""
    if not SEASONAL_MAIZE_FILE.exists():
        raise FileNotFoundError(
            f"Run merge_climate_maize.py first to generate {SEASONAL_MAIZE_FILE}"
        )

    seasonal_all = pd.read_csv(SEASONAL_MAIZE_FILE)
    seasonal_scored = train_and_predict_loyo(seasonal_all)
    muranga_seasons = seasonal_scored[
        seasonal_scored["county"].str.lower() == TARGET_COUNTY.lower()
    ].copy()

    monthly_df = load_monthly_panel(TARGET_COUNTY)

    results = []
    for _, row in muranga_seasons.iterrows():
        year = int(row["year"])
        season = row["season"]
        win = SEASON_WINDOWS[season]

        m_fixed = _get_month_row(monthly_df, year, win["fixed_month"])
        m_delay = _get_month_row(monthly_df, year, win["delayed_month"])
        m_tail = _get_month_row(monthly_df, year, win["tail_month"])

        rf_prob = float(row["rf_favorable_prob"])

        # Option A: Plant Immediately (Fixed Calendar Month: March / October)
        rem_rain_now = float(m_fixed["pr"] + m_delay["pr"] + m_tail["pr"])
        eu_now = compute_expected_utility(
            onset_pr=float(m_fixed["pr"]),
            onset_cdd=float(m_fixed["cdd"]),
            onset_hurs=float(m_fixed["hurs"]),
            rf_favorable_prob=rf_prob,
            remaining_rain_mm=rem_rain_now,
            is_delayed=False,
        )

        # Option B: Wait for Later Date (April / November)
        rem_rain_wait = float(m_delay["pr"] + m_tail["pr"])
        eu_wait = compute_expected_utility(
            onset_pr=float(m_delay["pr"]),
            onset_cdd=float(m_delay["cdd"]),
            onset_hurs=float(m_delay["hurs"]),
            rf_favorable_prob=rf_prob,
            remaining_rain_mm=rem_rain_wait,
            is_delayed=True,
        )

        if eu_wait["expected_utility"] > eu_now["expected_utility"]:
            model_choice = "WAIT"
            chosen_eu = eu_wait["expected_utility"]
            chosen_pr = float(m_delay["pr"])
            chosen_cdd = float(m_delay["cdd"])
            chosen_rem_rain = rem_rain_wait
        else:
            model_choice = "PLANT_NOW"
            chosen_eu = eu_now["expected_utility"]
            chosen_pr = float(m_fixed["pr"])
            chosen_cdd = float(m_fixed["cdd"])
            chosen_rem_rain = rem_rain_now

        fixed_false_onset = (
            float(m_fixed["pr"]) < GERMINATION_MIN_RAIN_MM
            or float(m_fixed["cdd"]) > CRITICAL_CDD_DAYS
        )
        model_false_onset = (
            chosen_pr < GERMINATION_MIN_RAIN_MM
            or chosen_cdd > CRITICAL_CDD_DAYS
        )
        model_truncation_risk = (
            model_choice == "WAIT" and chosen_rem_rain < REMAINING_SEASON_MIN_MM
        )

        delay_was_better = fixed_false_onset and (
            float(m_delay["pr"]) >= GERMINATION_MIN_RAIN_MM
            and float(m_delay["cdd"]) <= CRITICAL_CDD_DAYS
            and rem_rain_wait >= REMAINING_SEASON_MIN_MM
        )
        optimal_action = "WAIT" if delay_was_better else "PLANT_NOW"

        results.append({
            "year": year,
            "season": season,
            "yield_mt_ha": round(float(row["yield_mt_ha"]), 3),
            "rf_favorable_prob": round(rf_prob, 3),
            "fixed_month_pr_mm": round(float(m_fixed["pr"]), 1),
            "fixed_month_cdd": round(float(m_fixed["cdd"]), 1),
            "delayed_month_pr_mm": round(float(m_delay["pr"]), 1),
            "delayed_month_cdd": round(float(m_delay["cdd"]), 1),
            "eu_plant_now": eu_now["expected_utility"],
            "eu_wait": eu_wait["expected_utility"],
            "model_recommendation": model_choice,
            "optimal_ground_truth": optimal_action,
            "decision_hit": int(model_choice == optimal_action),
            "fixed_false_onset_exposed": int(fixed_false_onset),
            "model_false_onset_exposed": int(model_false_onset),
            "model_truncation_risk": int(model_truncation_risk),
            "fixed_realized_eu": eu_now["expected_utility"],
            "model_realized_eu": chosen_eu,
        })

    detail_df = pd.DataFrame(results).sort_values(["year", "season"]).reset_index(drop=True)

    n_seasons = len(detail_df)
    summary_df = pd.DataFrame([
        {
            "Strategy": "Traditional Fixed Calendar (March / October)",
            "Seasons_Evaluated": n_seasons,
            "Plant_Now_Count": n_seasons,
            "Wait_Count": 0,
            "Decision_Hit_Rate_Pct": round(
                100.0 * (detail_df["optimal_ground_truth"] == "PLANT_NOW").mean(), 1
            ),
            "False_Onset_Dry_Spell_Exposure_Pct": round(
                100.0 * detail_df["fixed_false_onset_exposed"].mean(), 1
            ),
            "Season_Truncation_Risk_Pct": 0.0,
            "Mean_Expected_Utility_Score": round(detail_df["fixed_realized_eu"].mean(), 2),
        },
        {
            "Strategy": "Proposed Hybrid RF + Expected Utility DSS",
            "Seasons_Evaluated": n_seasons,
            "Plant_Now_Count": int((detail_df["model_recommendation"] == "PLANT_NOW").sum()),
            "Wait_Count": int((detail_df["model_recommendation"] == "WAIT").sum()),
            "Decision_Hit_Rate_Pct": round(100.0 * detail_df["decision_hit"].mean(), 1),
            "False_Onset_Dry_Spell_Exposure_Pct": round(
                100.0 * detail_df["model_false_onset_exposed"].mean(), 1
            ),
            "Season_Truncation_Risk_Pct": round(
                100.0 * detail_df["model_truncation_risk"].mean(), 1
            ),
            "Mean_Expected_Utility_Score": round(detail_df["model_realized_eu"].mean(), 2),
        },
    ])

    return detail_df, summary_df


def main():
    detail_df, summary_df = run_historical_backtest()

    OUTPUT_DETAIL_FILE.parent.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(OUTPUT_DETAIL_FILE, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY_FILE, index=False)

    print("=" * 80)
    print("HISTORICAL BACK-TESTING: MURANG'A COUNTY (16 EVALUATED SEASONS)")
    print("=" * 80)
    print("\n1. SEASON-BY-SEASON SIMULATION RESULTS:")
    print(
        detail_df[
            [
                "year", "season", "fixed_month_pr_mm", "fixed_month_cdd",
                "delayed_month_pr_mm", "delayed_month_cdd",
                "eu_plant_now", "eu_wait", "model_recommendation",
                "optimal_ground_truth", "decision_hit",
            ]
        ].to_string(index=False)
    )

    print("\n2. BENCHMARK COMPARISON (HYBRID MODEL VS. FIXED CALENDAR):")
    print(summary_df.to_string(index=False))
    print(f"\nSaved detailed results to: {OUTPUT_DETAIL_FILE}")
    print(f"Saved summary table to:    {OUTPUT_SUMMARY_FILE}")


if __name__ == "__main__":
    main()
