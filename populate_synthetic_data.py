"""
=============================================================
SYNTHETIC DATA POPULATION SCRIPT
Populates the field_analysis table with 500 realistic records
to prepare for ML model training in Project 2
=============================================================
WHY SYNTHETIC DATA?
- Real satellite/farm data is expensive and hard to obtain
- 10 records is far too few to train a reliable ML model
- Synthetic data generated from realistic distributions is a
  legitimate and common technique in ML when data is scarce
- In production, SGA would have millions of real field records
=============================================================
"""

import mysql.connector        # MySQL Connector: connects Python to MySQL
import numpy as np             # NumPy: for generating realistic random distributions
import pandas as pd            # Pandas: for organizing and previewing the data
from shapely.geometry import Polygon  # Shapely: for creating field boundary polygons
import geopandas as gpd        # GeoPandas: for GIS calculations (area, perimeter etc.)

# -------------------------------------------------------
# 1. DEFINE REALISTIC DATA RANGES
#
# These ranges are based on real agricultural data for
# the Saskatchewan prairie region of Canada.
# We want synthetic data that looks and behaves like
# real farm field data — not just pure random noise.
# -------------------------------------------------------

print(">>> Step 1: Defining realistic data ranges for Saskatchewan farmland...")

# Crop types commonly grown in Saskatchewan
CROP_TYPES = ["Wheat", "Canola", "Barley", "Corn", "Soybean", "Oat", "Flax", "Lentil"]

# Saskatchewan farmland roughly spans these coordinates
LAT_MIN, LAT_MAX = 49.5, 55.0   # Latitude range for Saskatchewan
LON_MIN, LON_MAX = -110.0, -102.0  # Longitude range for Saskatchewan

# Typical farm field sizes in Saskatchewan (hectares)
# Most fields range from 50 to 500 hectares
FIELD_SIZE_MIN = 0.03   # in degrees (approx 50 ha)
FIELD_SIZE_MAX = 0.25   # in degrees (approx 500 ha)

np.random.seed(99)  # Fix seed for reproducibility — same synthetic data every run

NUM_RECORDS = 500   # Total records we want in the table (including the 10 already there)

# -------------------------------------------------------
# 2. GENERATE SYNTHETIC FIELD DATA
#
# We generate each field as a rectangle defined by:
# - A random bottom-left corner (lon, lat)
# - A random width and height in degrees
# Then calculate the same GIS features as Project 1
# -------------------------------------------------------

print(">>> Step 2: Generating 500 synthetic farm field records...")

records = []

for i in range(1, NUM_RECORDS + 1):
    # Generate a unique field ID (S = Synthetic, padded to 4 digits)
    field_id = f"S{i:04d}"
    field_name = f"Synthetic Field {i}"
    crop_type = np.random.choice(CROP_TYPES)

    # Random bottom-left corner of the field rectangle
    lon = np.random.uniform(LON_MIN, LON_MAX - FIELD_SIZE_MAX)
    lat = np.random.uniform(LAT_MIN, LAT_MAX - FIELD_SIZE_MAX)

    # Random width and height of the field
    width = np.random.uniform(FIELD_SIZE_MIN, FIELD_SIZE_MAX)
    height = np.random.uniform(FIELD_SIZE_MIN, FIELD_SIZE_MAX)

    # Create the field polygon from 4 corners
    polygon = Polygon([
        (lon, lat),
        (lon + width, lat),
        (lon + width, lat + height),
        (lon, lat + height)
    ])

    # --- Calculate GIS features ---

    # Create a temporary GeoDataFrame to use GeoPandas calculations
    # We reproject to EPSG:3857 (meters) for accurate area and perimeter
    gdf_temp = gpd.GeoDataFrame({"geometry": [polygon]}, crs="EPSG:4326")
    gdf_metric = gdf_temp.to_crs("EPSG:3857")

    # Area in hectares (1 hectare = 10,000 sq meters)
    area_hectares = round(gdf_metric.geometry.area[0] / 10000, 2)

    # Centroid coordinates (center point of the field)
    # Calculate in metric CRS then convert back to lat/lon for storage
    centroid_metric = gdf_metric.geometry.centroid[0]
    centroid_gdf = gpd.GeoDataFrame({"geometry": [centroid_metric]}, crs="EPSG:3857")
    centroid_latlon = centroid_gdf.to_crs("EPSG:4326").geometry[0]
    centroid_lat = round(centroid_latlon.y, 6)
    centroid_lon = round(centroid_latlon.x, 6)

    # Perimeter in meters
    perimeter_m = round(gdf_metric.geometry.length[0], 2)

    # Shape complexity index: perimeter / sqrt(area in sq meters)
    # Higher value = more irregular shaped field
    shape_index = round(perimeter_m / np.sqrt(gdf_metric.geometry.area[0]), 4)

    # --- Simulate NDVI score ---
    # We use a beta distribution to make NDVI scores realistic:
    # Most fields are moderate to healthy, fewer are in poor condition
    # Beta(2,2) gives a bell curve centered around 0.5
    # We scale it to our 0.1 - 0.85 range
    ndvi_score = round(float(np.random.beta(2, 2)) * 0.75 + 0.1, 3)
    ndvi_score = min(ndvi_score, 0.85)  # Cap at 0.85

    # Categorize health status based on NDVI
    if ndvi_score < 0.2:
        health_status = "Poor"
    elif ndvi_score < 0.5:
        health_status = "Moderate"
    else:
        health_status = "Healthy"

    records.append((
        field_id, field_name, crop_type, area_hectares,
        centroid_lat, centroid_lon, perimeter_m, shape_index,
        ndvi_score, health_status
    ))

# Preview the generated data as a DataFrame before inserting
df_preview = pd.DataFrame(records, columns=[
    "field_id", "field_name", "crop_type", "area_hectares",
    "centroid_lat", "centroid_lon", "perimeter_m", "shape_index",
    "ndvi_score", "health_status"
])

print("\nSample of generated data (first 10 rows):")
print(df_preview[["field_id", "crop_type", "area_hectares", "ndvi_score", "health_status"]].head(10))

print(f"\nHealth status distribution across all {NUM_RECORDS} records:")
print(df_preview["health_status"].value_counts())

print(f"\nCrop type distribution:")
print(df_preview["crop_type"].value_counts())

# -------------------------------------------------------
# 3. INSERT INTO MYSQL
#
# We use ON DUPLICATE KEY UPDATE so this script is safe
# to run multiple times without duplicating data.
# The 10 real records from Project 1 (F001-F010) will
# be preserved — only synthetic records (S0001+) are added.
# -------------------------------------------------------

print("\n>>> Step 3: Connecting to MySQL and inserting synthetic records...")

conn = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="ayuze86",
    password="1Kanada1",    # MySQL password
    database="stonebridge"  # Target database
)

cursor = conn.cursor()

# Make sure the table exists (in case someone runs this before Project 1)
cursor.execute("""
    CREATE TABLE IF NOT EXISTS field_analysis (
        field_id        VARCHAR(10) PRIMARY KEY,
        field_name      VARCHAR(100),
        crop_type       VARCHAR(50),
        area_hectares   FLOAT,
        centroid_lat    FLOAT,
        centroid_lon    FLOAT,
        perimeter_m     FLOAT,
        shape_index     FLOAT,
        ndvi_score      FLOAT,
        health_status   VARCHAR(20),
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

insert_query = """
    INSERT INTO field_analysis
    (field_id, field_name, crop_type, area_hectares, centroid_lat, centroid_lon,
     perimeter_m, shape_index, ndvi_score, health_status)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        ndvi_score=VALUES(ndvi_score),
        health_status=VALUES(health_status)
"""

# Insert all 500 records in one batch for efficiency
# executemany() is faster than looping cursor.execute() 500 times
cursor.executemany(insert_query, records)

conn.commit()
print(f">>> {cursor.rowcount} rows inserted/updated in MySQL table 'field_analysis'")

cursor.close()
conn.close()

# -------------------------------------------------------
# 4. VERIFY THE DATA
# -------------------------------------------------------

print("\n>>> Step 4: Verifying data in MySQL...")

conn = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="ayuze86",
    password="1Kanada1",
    database="stonebridge"
)

cursor = conn.cursor()

# Count total records
cursor.execute("SELECT COUNT(*) FROM field_analysis")
total = cursor.fetchone()[0]
print(f">>> Total records in field_analysis table: {total}")

# Count by health status
cursor.execute("SELECT health_status, COUNT(*) as count FROM field_analysis GROUP BY health_status")
print("\nHealth status breakdown in database:")
for row in cursor.fetchall():
    print(f"   {row[0]}: {row[1]} fields")

# Count by crop type
cursor.execute("SELECT crop_type, COUNT(*) as count FROM field_analysis GROUP BY crop_type ORDER BY count DESC")
print("\nCrop type breakdown in database:")
for row in cursor.fetchall():
    print(f"   {row[0]}: {row[1]} fields")

cursor.close()
conn.close()

print("\n✅ SYNTHETIC DATA POPULATION COMPLETE!")
print(f"   - {total} records now in MySQL field_analysis table")
print("   - Data is realistic and ready for ML model training")
print("\n   >>> Ready for Project 2: ML Crop Yield Loss Classifier!")