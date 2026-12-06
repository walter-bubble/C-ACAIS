from pathlib import Path
import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

BOUNDARY_FILE = RAW_DIR / "kenya_counties.geojson"
OUTPUT_FILE = RAW_DIR / "soil_sampling_points.csv"

TARGET_COUNTY = "Murang'a"
COUNTY_ALIASES = {"murang'a", "muranga"}
POINTS_COUNT = 20

BOUNDARY_URL = (
    "https://github.com/wmgeolab/geoBoundaries/"
    "raw/main/releaseData/gbOpen/KEN/ADM1/"
    "geoBoundaries-KEN-ADM1.geojson"
)


def load_kenya_boundaries(boundary_path: Path = BOUNDARY_FILE) -> gpd.GeoDataFrame:
    """Download Kenya ADM1 county boundaries if not cached locally, then load via GeoPandas."""
    if not boundary_path.exists():
        print("Downloading Kenya county boundaries...")
        boundary_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(BOUNDARY_URL, timeout=60)
        response.raise_for_status()
        boundary_path.write_bytes(response.content)
        print(f"County boundaries saved to: {boundary_path}")

    return gpd.read_file(boundary_path)


def find_county_column(counties: gpd.GeoDataFrame) -> str:
    """Detect the county name column in the GeoJSON attributes."""
    for candidate in ["shapeName", "NAME_1", "NAME", "name"]:
        if candidate in counties.columns:
            return candidate
    raise ValueError("Could not automatically find the county name column.")


def generate_muranga_sampling_points(
    points_per_county: int = POINTS_COUNT,
) -> pd.DataFrame:
    """Generate evenly distributed spatial soil sampling coordinates inside Murang'a County."""
    counties = load_kenya_boundaries()
    county_col = find_county_column(counties)

    muranga = counties[
        counties[county_col].astype(str).str.strip().str.lower().isin(COUNTY_ALIASES)
    ].copy()

    if len(muranga) != 1:
        available = counties[county_col].sort_values().tolist()
        raise ValueError(
            f"Expected 1 boundary polygon for {TARGET_COUNTY}, found {len(muranga)}. "
            f"Available counties: {available}"
        )

    muranga = muranga.to_crs("EPSG:4326")
    polygon = muranga.geometry.head(1).squeeze()
    minx, miny, maxx, maxy = polygon.bounds

    grid_size = 8
    lon_values = [minx + (maxx - minx) * i / (grid_size - 1) for i in range(grid_size)]
    lat_values = [miny + (maxy - miny) * i / (grid_size - 1) for i in range(grid_size)]

    candidates = [
        Point(lon, lat)
        for lon in lon_values
        for lat in lat_values
        if polygon.contains(Point(lon, lat))
    ]

    if len(candidates) > points_per_county:
        step = len(candidates) / points_per_county
        selected = [candidates[int(i * step)] for i in range(points_per_county)]
    else:
        selected = candidates

    return pd.DataFrame([
        {
            "county": TARGET_COUNTY,
            "latitude": round(pt.y, 6),
            "longitude": round(pt.x, 6),
        }
        for pt in selected
    ])


def main():
    points_df = generate_muranga_sampling_points(points_per_county=POINTS_COUNT)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    points_df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 60)
    print(f"SOIL SAMPLING POINTS CREATED — {TARGET_COUNTY.upper()} COUNTY ONLY")
    print("=" * 60)
    print(f"Total points: {len(points_df)}")
    print(f"Saved to:     {OUTPUT_FILE}\n")
    print(points_df.to_string(index=False))


if __name__ == "__main__":
    main()
