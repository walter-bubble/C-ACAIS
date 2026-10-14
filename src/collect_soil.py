import requests
import os
import pandas as pd
from dotenv import load_dotenv

# Load .env
load_dotenv()

# iSDAsoil API
BASE_URL = "https://api.isda-africa.com/isdasoil/v2"

USERNAME = os.getenv("ISDA_USERNAME")
PASSWORD = os.getenv("ISDA_PASSWORD")
CLIENT_SECRET = os.getenv("ISDA_CLIENT_SECRET")

# Soil properties we need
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
    "cation_exchange_capacity"
]

# Load sampling points generated from county boundaries
sampling_points_file = "data/raw/soil_sampling_points.csv"

locations_df = pd.read_csv(sampling_points_file)

LOCATIONS = locations_df.to_dict("records")


def get_token():

    url = "https://api.isda-africa.com/login"

    data = {
        "username": USERNAME,
        "password": PASSWORD,
        "client_secret": CLIENT_SECRET
    }

    response = requests.post(url, data=data)

    response.raise_for_status()

    return response.json()["access_token"]


def get_soil_property(token, latitude, longitude, property_name):

    url = f"{BASE_URL}/soilproperty"

    headers = {
        "Authorization": f"Bearer {token}"
    }

    params = {
        "lon": longitude,
        "lat": latitude,
        "depth": "0-20",
        "property": property_name
    }

    for attempt in range(1, 4):

        try:

            response = requests.get(
                url,
                headers=headers,
                params=params,
                timeout=15
            )

            response.raise_for_status()

            data = response.json()

            # Navigate through the iSDAsoil response
            property_data = data["property"][property_name][0]

            value = property_data["value"]["value"]

            return value

        except requests.exceptions.RequestException as error:

            print(f"  Attempt {attempt}/3 failed: {error}")

            if attempt < 3:
                print("  Retrying...")
            else:
                print("  Giving up on this property.")
                return None

def collect_soil_data(token):

    records = []

    total_points = len(LOCATIONS)

    for point_number, location in enumerate(LOCATIONS, start=1):

        county = location["county"]
        latitude = location["latitude"]
        longitude = location["longitude"]

        print()
        print("=" * 60)
        print(f"Point {point_number}/{total_points}")
        print(f"County: {county}")
        print(f"Latitude: {latitude}")
        print(f"Longitude: {longitude}")
        print("=" * 60)

        record = {
            "county": county,
            "latitude": latitude,
            "longitude": longitude,
            "depth": "0-20"
        }

        for property_name in PROPERTIES:

            print(f"Getting {property_name}...")

            try:

                value = get_soil_property(
                    token,
                    latitude,
                    longitude,
                    property_name
                )

                record[property_name] = value

                print(f"  {value}")

            except Exception as error:

                print(f"  Failed: {error}")

                record[property_name] = None

        records.append(record)

    return records


def main():

    print("Connecting to iSDAsoil...")

    token = get_token()

    print("Successfully authenticated.")

    records = collect_soil_data(token)

    # Convert to DataFrame
    df = pd.DataFrame(records)

    # Output path
    output_path = "data/raw/soil_muranga_machakos.csv"

    # Save CSV
    df.to_csv(output_path, index=False)

    print()
    print("=" * 60)
    print("SOIL DATA COLLECTION COMPLETE")
    print("=" * 60)

    print(f"Records collected: {len(df)}")
    print(f"Saved to: {output_path}")

    print()
    print(df)


if __name__ == "__main__":
    main()