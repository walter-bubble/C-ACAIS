import os
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

SAMPLING_POINTS_FILE = RAW_DIR / "soil_sampling_points.csv"
LEGACY_COMBINED_SOIL_FILE = RAW_DIR / "soil_muranga_machakos.csv"
OUTPUT_FILE = RAW_DIR / "soil_muranga.csv"

TARGET_COUNTY = "Murang'a"
ISDA_BASE_URL = "https://api.isda-africa.com/isdasoil/v2"
ISDA_LOGIN_URL = "https://api.isda-africa.com/login"

PROPERTIES = [
    "ph",
    "nitrogen_total",
    "phosphorous_extractable",
    "potassium_extractable",
    "carbon_organic",
    "bulk_density",
    "clay_content",
    "sand_content",
    "silt_content",
    "texture_class",
    "cation_exchange_capacity",
]


def get_token() -> str:
    """Authenticate against the iSDAsoil API using credentials from .env."""
    username = os.getenv("ISDA_USERNAME")
    password = os.getenv("ISDA_PASSWORD")
    client_secret = os.getenv("ISDA_CLIENT_SECRET")

    if not all([username, password, client_secret]):
        raise EnvironmentError(
            "Missing ISDA_USERNAME, ISDA_PASSWORD, or ISDA_CLIENT_SECRET in .env"
        )

    response = requests.post(
        ISDA_LOGIN_URL,
        data={
            "username": username,
            "password": password,
            "client_secret": client_secret,
        },
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def get_soil_property(
    token: str,
    latitude: float,
    longitude: float,
    property_name: str,
    max_retries: int = 3,
):
    """Query a single 0–20 cm soil property from iSDAsoil with automatic retries."""
    url = f"{ISDA_BASE_URL}/soilproperty"
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "lon": longitude,
        "lat": latitude,
        "depth": "0-20",
        "property": property_name,
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            return data["property"][property_name]["value"]["value"]
        except (requests.exceptions.RequestException, KeyError, IndexError) as error:
            print(f"  Attempt {attempt}/{max_retries} failed for {property_name}: {error}")
            if attempt == max_retries:
                return None


def collect_soil_data(
    token: str,
    points_path: Path = SAMPLING_POINTS_FILE,
    county: str = TARGET_COUNTY,
) -> pd.DataFrame:
    """Fetch iSDAsoil properties strictly for sampling points inside Murang'a County."""
    if not points_path.exists():
        raise FileNotFoundError(f"Missing sampling points file: {points_path}")

    locations_df = pd.read_csv(points_path)
    locations_df["county"] = locations_df["county"].astype(str).str.strip()
    locations_df = locations_df[
        locations_df["county"].str.lower() == county.lower()
    ].reset_index(drop=True)

    if locations_df.empty:
        raise ValueError(f"No sampling points found for county='{county}' in {points_path}")

    records = []
    total_points = len(locations_df)

    for idx, location in locations_df.iterrows():
        lat = float(location["latitude"])
        lon = float(location["longitude"])

        print("\n" + "=" * 60)
        print(f"Point {idx + 1}/{total_points} | County: {county} | Lat: {lat}, Lon: {lon}")
        print("=" * 60)

        record = {
            "county": county,
            "latitude": lat,
            "longitude": lon,
            "depth": "0-20",
        }

        for prop in PROPERTIES:
            print(f"Getting {prop}...")
            val = get_soil_property(token, lat, lon, prop)
            record[prop] = val
            print(f"  {val}")

        records.append(record)

    return pd.DataFrame(records)


def extract_muranga_from_existing_csv(
    legacy_path: Path = LEGACY_COMBINED_SOIL_FILE,
    output_path: Path = OUTPUT_FILE,
) -> pd.DataFrame:
    """Create soil_muranga.csv directly from previously downloaded soil_muranga_machakos.csv."""
    if not legacy_path.exists():
        raise FileNotFoundError(f"Missing legacy soil file: {legacy_path}")

    df = pd.read_csv(legacy_path)
    df["county"] = df["county"].astype(str).str.strip()
    muranga_df = df[df["county"].str.lower() == TARGET_COUNTY.lower()].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    muranga_df.to_csv(output_path, index=False)
    return muranga_df


def main():
    # Use already-collected Murang'a records if available; otherwise query iSDAsoil API
    if LEGACY_COMBINED_SOIL_FILE.exists() and not OUTPUT_FILE.exists():
        print(f"Extracting {TARGET_COUNTY} records from {LEGACY_COMBINED_SOIL_FILE.name}...")
        df = extract_muranga_from_existing_csv()
        print(f"Saved {len(df)} Murang'a soil records to: {OUTPUT_FILE}")
        return

    print("Connecting to iSDAsoil API...")
    token = get_token()
    print("Successfully authenticated.")

    df = collect_soil_data(token)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("SOIL DATA COLLECTION COMPLETE (MURANG'A COUNTY ONLY)")
    print("=" * 60)
    print(f"Records collected: {len(df)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
