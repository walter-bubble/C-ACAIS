import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

DB_PATH = DATA_DIR / "c_acais.db"
TARGET_COUNTY = "Murang'a"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create normalized relational tables matching Chapter 3 ERD specifications."""
    schema_sql = """
    CREATE TABLE IF NOT EXISTS weather_monthly (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        county TEXT NOT NULL,
        year INTEGER NOT NULL,
        month INTEGER NOT NULL,
        pr_mm REAL,
        cdd_days REAL,
        cwd_days REAL,
        tas_c REAL,
        hurs_pct REAL,
        UNIQUE(county, year, month)
    );

    CREATE TABLE IF NOT EXISTS soil_profiles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        county TEXT NOT NULL,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        depth TEXT DEFAULT '0-20',
        ph REAL,
        nitrogen_total REAL,
        phosphorous_extractable REAL,
        potassium_extractable REAL,
        carbon_organic REAL,
        bulk_density REAL,
        clay_content REAL,
        sand_content REAL,
        silt_content REAL,
        texture_class TEXT,
        cation_exchange_capacity REAL
    );

    CREATE TABLE IF NOT EXISTS maize_production (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        county TEXT NOT NULL,
        year INTEGER NOT NULL,
        area_ha REAL,
        production_mt REAL,
        yield_mt_ha REAL,
        yield_above_median INTEGER,
        UNIQUE(county, year)
    );

    CREATE TABLE IF NOT EXISTS crop_thresholds (
        crop TEXT PRIMARY KEY,
        temp_opt_min REAL,
        temp_opt_max REAL,
        temp_abs_min REAL,
        temp_abs_max REAL,
        rainfall_opt_min REAL,
        rainfall_opt_max REAL,
        rainfall_abs_min REAL,
        rainfall_abs_max REAL,
        ph_opt_min REAL,
        ph_opt_max REAL,
        ph_abs_min REAL,
        ph_abs_max REAL
    );

    CREATE TABLE IF NOT EXISTS planting_simulations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        county TEXT NOT NULL,
        candidate_date TEXT NOT NULL,
        season TEXT NOT NULL,
        delay_days INTEGER NOT NULL,
        risk_tolerance TEXT NOT NULL,
        observed_7d_rain_mm REAL NOT NULL,
        forecast_14d_rain_mm REAL NOT NULL,
        forecast_dry_spell_days REAL NOT NULL,
        temperature_c REAL,
        humidity_pct REAL,
        eu_plant_now REAL NOT NULL,
        eu_wait REAL NOT NULL,
        recommendation TEXT NOT NULL,
        confidence_level TEXT NOT NULL,
        result_json TEXT NOT NULL
    );
    """
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def seed_database(db_path: Path = DB_PATH, county: str = TARGET_COUNTY) -> dict:
    """Populate SQLite tables from processed Murang'a CSV datasets."""
    init_db(db_path)
    counts = {}

    with get_connection(db_path) as conn:
        # 1. Seed monthly weather panel (pr, cdd, cwd, tas, hurs)
        monthly_vars = {
            "pr": "pr_mm",
            "cdd": "cdd_days",
            "cwd": "cwd_days",
            "tas": "tas_c",
            "hurs": "hurs_pct",
        }
        merged_weather = None
        for var, col_alias in monthly_vars.items():
            path = PROCESSED_DIR / f"climate_{var}_monthly.csv"
            if path.exists():
                df = pd.read_csv(path)
                df["county"] = df["county"].astype(str).str.strip()
                df = df[df["county"].str.lower() == county.lower()][["county", "year", "month", var]]
                df = df.rename(columns={var: col_alias})
                merged_weather = (
                    df if merged_weather is None
                    else merged_weather.merge(df, on=["county", "year", "month"], how="outer")
                )

        if merged_weather is not None and not merged_weather.empty:
            conn.execute("DELETE FROM weather_monthly WHERE LOWER(county) = LOWER(?)", (county,))
            merged_weather.to_sql("weather_monthly", conn, if_exists="append", index=False)
            counts["weather_monthly"] = len(merged_weather)

        # 2. Seed Murang'a soil profiles
        soil_path = RAW_DIR / "soil_muranga.csv"
        if not soil_path.exists():
            soil_path = RAW_DIR / "soil_muranga_machakos.csv"

        if soil_path.exists():
            soil_df = pd.read_csv(soil_path)
            soil_df["county"] = soil_df["county"].astype(str).str.strip()
            soil_df = soil_df[soil_df["county"].str.lower() == county.lower()].copy()
            valid_cols = [
                "county", "latitude", "longitude", "depth", "ph",
                "nitrogen_total", "phosphorous_extractable", "potassium_extractable",
                "carbon_organic", "bulk_density", "clay_content", "sand_content",
                "silt_content", "texture_class", "cation_exchange_capacity",
            ]
            soil_df = soil_df[[c for c in valid_cols if c in soil_df.columns]]
            conn.execute("DELETE FROM soil_profiles WHERE LOWER(county) = LOWER(?)", (county,))
            soil_df.to_sql("soil_profiles", conn, if_exists="append", index=False)
            counts["soil_profiles"] = len(soil_df)

        # 3. Seed historical maize production (2012-2020)
        maize_path = PROCESSED_DIR / "climate_maize_2012_2020.csv"
        if maize_path.exists():
            maize_df = pd.read_csv(maize_path)
            maize_df["county"] = maize_df["county"].astype(str).str.strip()
            maize_df = maize_df[maize_df["county"].str.lower() == county.lower()][
                ["county", "year", "area_ha", "production_mt", "yield_mt_ha", "yield_above_county_median"]
            ].rename(columns={"yield_above_county_median": "yield_above_median"})
            conn.execute("DELETE FROM maize_production WHERE LOWER(county) = LOWER(?)", (county,))
            maize_df.to_sql("maize_production", conn, if_exists="append", index=False)
            counts["maize_production"] = len(maize_df)

               # 4. Seed FAO EcoCrop thresholds (filtered to Maize and valid table columns)
        crops_path = RAW_DIR / "crop_requirements.csv"
        if crops_path.exists():
            crops_df = pd.read_csv(crops_path)
            crops_df["crop"] = crops_df["crop"].astype(str).str.strip()
            crops_df = crops_df[crops_df["crop"].str.lower() == "maize"].copy()
            valid_crop_cols = [
                "crop",
                "temp_opt_min", "temp_opt_max", "temp_abs_min", "temp_abs_max",
                "rainfall_opt_min", "rainfall_opt_max", "rainfall_abs_min", "rainfall_abs_max",
                "ph_opt_min", "ph_opt_max", "ph_abs_min", "ph_abs_max",
            ]
            crops_df = crops_df[[c for c in valid_crop_cols if c in crops_df.columns]]
            conn.execute("DELETE FROM crop_thresholds")
            crops_df.to_sql("crop_thresholds", conn, if_exists="append", index=False)
            counts["crop_thresholds"] = len(crops_df)
            return counts



def log_simulation(payload: dict, result: dict, db_path: Path = DB_PATH) -> int:
    """Persist a planting-date simulation query and its comparative output in SQLite."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO planting_simulations (
                created_at, county, candidate_date, season, delay_days, risk_tolerance,
                observed_7d_rain_mm, forecast_14d_rain_mm, forecast_dry_spell_days,
                temperature_c, humidity_pct, eu_plant_now, eu_wait,
                recommendation, confidence_level, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                result["county"],
                result["candidate_date"],
                result["season"],
                int(result["delay_days"]),
                result["risk_tolerance"],
                float(payload["observed_7d_rain_mm"]),
                float(payload["forecast_14d_rain_mm"]),
                float(payload["forecast_dry_spell_days"]),
                result.get("temperature_c"),
                result.get("humidity_pct"),
                float(result["plant_now"]["expected_utility"]),
                float(result["wait_option"]["expected_utility"]),
                result["recommendation"],
                result["confidence_level"],
                json.dumps(result),
            ),
        )
        return int(cursor.lastrowid)


def get_recent_simulations(limit: int = 10, db_path: Path = DB_PATH) -> list[dict]:
    """Fetch recent planting simulations from SQLite for dashboard history display."""
    if not db_path.exists():
        return []
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, candidate_date, season, delay_days, risk_tolerance,
                   observed_7d_rain_mm, forecast_14d_rain_mm, forecast_dry_spell_days,
                   eu_plant_now, eu_wait, recommendation, confidence_level
            FROM planting_simulations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    summary = seed_database()
    print("=" * 60)
    print(f"SQLITE DATABASE INITIALIZED: {DB_PATH}")
    print("=" * 60)
    for table, row_count in summary.items():
        print(f"  - {table}: {row_count} rows loaded")
