import requests
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point


# ---------------------------------------------------------
# 1. Download Kenya county boundaries
# ---------------------------------------------------------

print("Downloading Kenya county boundaries...")

boundary_url = (
    "https://github.com/wmgeolab/geoBoundaries/"
    "raw/main/releaseData/gbOpen/KEN/ADM1/"
    "geoBoundaries-KEN-ADM1.geojson"
)

response = requests.get(boundary_url, timeout=60)
response.raise_for_status()

with open("data/raw/kenya_counties.geojson", "wb") as file:
    file.write(response.content)

print("County boundaries downloaded.")


# ---------------------------------------------------------
# 2. Read the boundaries
# ---------------------------------------------------------

counties = gpd.read_file(
    "data/raw/kenya_counties.geojson"
)

print()
print("Available columns:")
print(counties.columns.tolist())


# ---------------------------------------------------------
# 3. Find the county-name column
# ---------------------------------------------------------

name_columns = [
    "shapeName",
    "shapeName",
    "NAME_1",
    "NAME",
    "name"
]

county_column = None

for column in name_columns:
    if column in counties.columns:
        county_column = column
        break

if county_column is None:
    raise ValueError(
        "Could not automatically find the county name column."
    )

print()
print("County name column:", county_column)


# ---------------------------------------------------------
# 4. Select our two counties
# ---------------------------------------------------------

target_counties = counties[
    counties[county_column]
    .astype(str)
    .str.lower()
    .isin(["murang'a", "muranga", "machakos"])
].copy()


if len(target_counties) != 2:

    print()
    print("Could not find both counties automatically.")
    print("Available counties:")

    print(
        counties[county_column]
        .sort_values()
        .tolist()
    )

    raise ValueError(
        "Please check the county names in the boundary dataset."
    )


print()
print("Selected counties:")
print(target_counties[county_column].tolist())


# ---------------------------------------------------------
# 5. Convert to WGS84
# ---------------------------------------------------------

target_counties = target_counties.to_crs("EPSG:4326")


# ---------------------------------------------------------
# 6. Generate grid points
# ---------------------------------------------------------

sampling_points = []

points_per_county = 20

for _, county in target_counties.iterrows():

    county_name = county[county_column]

    polygon = county.geometry

    minx, miny, maxx, maxy = polygon.bounds

    # Generate a grid larger than necessary,
    # then keep only points inside the county.
    grid_size = 8

    longitude_values = [
        minx + (maxx - minx) * i / (grid_size - 1)
        for i in range(grid_size)
    ]

    latitude_values = [
        miny + (maxy - miny) * i / (grid_size - 1)
        for i in range(grid_size)
    ]

    candidates = []

    for longitude in longitude_values:

        for latitude in latitude_values:

            point = Point(longitude, latitude)

            if polygon.contains(point):

                candidates.append(point)

    # Select evenly spaced candidates
    if len(candidates) > points_per_county:

        step = len(candidates) / points_per_county

        selected = [
            candidates[int(i * step)]
            for i in range(points_per_county)
        ]

    else:

        selected = candidates

    for point in selected:

        sampling_points.append({
            "county": county_name,
            "latitude": point.y,
            "longitude": point.x
        })


# ---------------------------------------------------------
# 7. Save sampling points
# ---------------------------------------------------------

points_df = pd.DataFrame(sampling_points)

output_file = "data/raw/soil_sampling_points.csv"

points_df.to_csv(
    output_file,
    index=False
)


# ---------------------------------------------------------
# 8. Display results
# ---------------------------------------------------------

print()
print("=" * 60)
print("SOIL SAMPLING POINTS CREATED")
print("=" * 60)

print(points_df.groupby("county").size())

print()
print("Total points:", len(points_df))

print()
print("Saved to:")
print(output_file)

print()
print(points_df)