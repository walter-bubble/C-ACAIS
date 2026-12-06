from datetime import date
from pathlib import Path
from flask import Flask, jsonify, render_template, request

from backtest_planting_strategy import OUTPUT_SUMMARY_FILE
from database import DB_PATH, get_recent_simulations, init_db, seed_database
from decision_engine import evaluate_planting_decision, get_muranga_climatology
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))


def ensure_ready() -> None:
    """Ensure SQLite database is initialized and seeded before serving requests."""
    if not DB_PATH.exists():
        seed_database(DB_PATH)
    else:
        init_db(DB_PATH)


@app.route("/", methods=["GET"])
def index():
    """Render the lightweight mobile-first Murang'a maize planting dashboard."""
    ensure_ready()
    today_iso = date.today().isoformat()
    recent = get_recent_simulations(limit=5)
    return render_template("index.html", default_date=today_iso, recent_simulations=recent)


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    """Evaluate 'Plant Immediately' vs. 'Wait for a Later Date' for Murang'a County."""
    ensure_ready()
    data = request.get_json(silent=True) or {}

    try:
        candidate_date = str(data.get("candidate_date", "")).strip()
        if not candidate_date:
            return jsonify({"error": "Candidate planting date is required."}), 400

        observed_7d_rain = float(data.get("observed_7d_rain_mm", 0))
        forecast_14d_rain = float(data.get("forecast_14d_rain_mm", 0))
        forecast_dry_spell = float(data.get("forecast_dry_spell_days", 0))
        delay_days = int(data.get("delay_days", 10))
        risk_tolerance = str(data.get("risk_tolerance", "balanced")).strip().lower()

        temp_raw = data.get("temperature_c")
        hurs_raw = data.get("humidity_pct")
        temperature_c = float(temp_raw) if temp_raw not in (None, "") else None
        humidity_pct = float(hurs_raw) if hurs_raw not in (None, "") else None

        if observed_7d_rain < 0 or forecast_14d_rain < 0 or forecast_dry_spell < 0:
            return jsonify({"error": "Rainfall and dry-spell days cannot be negative."}), 400
        if not (3 <= delay_days <= 21):
            return jsonify({"error": "Delay window must be between 3 and 21 days."}), 400

        result = evaluate_planting_decision(
            candidate_date=candidate_date,
            observed_7d_rain_mm=observed_7d_rain,
            forecast_14d_rain_mm=forecast_14d_rain,
            forecast_dry_spell_days=forecast_dry_spell,
            delay_days=delay_days,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
            risk_tolerance=risk_tolerance,
            save_to_db=True,
        )
        return jsonify({"status": "ok", "result": result})

    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        return jsonify({"error": f"Evaluation failed: {err}"}), 500


@app.route("/api/climatology/<int:month>", methods=["GET"])
def api_climatology(month: int):
    """Return historical Murang'a monthly climatology & soil baseline for auto-fill."""
    if not (1 <= month <= 12):
        return jsonify({"error": "Month must be between 1 and 12."}), 400
    ensure_ready()
    return jsonify(get_muranga_climatology(month))


@app.route("/api/history", methods=["GET"])
def api_history():
    """Return recent simulation logs from SQLite."""
    ensure_ready()
    return jsonify({"simulations": get_recent_simulations(limit=8)})


@app.route("/api/backtest-summary", methods=["GET"])
def api_backtest_summary():
    """Serve historical back-testing benchmark table (2012–2020) for transparency."""
    if not OUTPUT_SUMMARY_FILE.exists():
        return jsonify({"rows": []})
    df = pd.read_csv(OUTPUT_SUMMARY_FILE)
    return jsonify({"rows": df.to_dict(orient="records")})


if __name__ == "__main__":
    ensure_ready()
    app.run(host="127.0.0.1", port=5000, debug=True)
