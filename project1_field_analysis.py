"""
=============================================================
PROJECT 1: Field Boundary Detection & Crop Health Analysis
Inspired by SGA's GeoAI - Field Boundary Detection & Analysis
=============================================================
Skills used: Python, GIS (GeoPandas), MySQL

WHAT THIS SCRIPT DOES:
- Creates 10 simulated farm field boundaries as GIS polygons
- Calculates key spatial features for each field (area, centroid, perimeter, shape)
- Simulates NDVI crop health scores (in real life these come from satellite imagery)
- Saves all results to MySQL database
- Generates an interactive HTML map colored by crop health
=============================================================
"""

import geopandas as gpd       # GeoPandas: extends Pandas to handle geographic/spatial data (polygons, points, lines)
import pandas as pd            # Pandas: data manipulation and analysis
import folium                  # Folium: creates interactive maps in HTML using Leaflet.js
import mysql.connector         # MySQL Connector: allows Python to talk to MySQL database
import numpy as np             # NumPy: numerical computations, used here for random NDVI simulation
from shapely.geometry import Polygon  # Shapely: creates and manipulates geometric shapes like polygons

# -------------------------------------------------------
# 1. CREATE SAMPLE AGRICULTURAL FIELD DATA
#
# In real life, field boundaries come from:
#   - Satellite image analysis (detecting field edges using AI)
#   - Government farm registries (e.g. USDA CropLand data)
#   - Drone surveys
#
# Here we manually create 10 rectangular polygons
# representing farm fields near Saskatoon, SK.
# Each polygon is defined by 4 corner coordinates (lon, lat).
# -------------------------------------------------------

print(">>> Step 1: Creating sample field boundary data...")

fields_data = {
    "field_id": ["F001", "F002", "F003", "F004", "F005",
                 "F006", "F007", "F008", "F009", "F010"],

    "field_name": ["North Wheat Field", "South Canola Field", "East Barley Field",
                   "West Corn Field", "Central Soy Field", "Ridge Oat Field",
                   "Valley Wheat Field", "Hillside Canola Field", "Lakeside Barley Field",
                   "Prairie Corn Field"],

    "crop_type": ["Wheat", "Canola", "Barley", "Corn", "Soybean",
                  "Oat", "Wheat", "Canola", "Barley", "Corn"],

    # Each Polygon() takes a list of (longitude, latitude) corner points
    # These coordinates place our simulated fields near Saskatoon, Saskatchewan
    "geometry": [
        Polygon([(-106.65, 52.10), (-106.60, 52.10), (-106.60, 52.14), (-106.65, 52.14)]),
        Polygon([(-106.55, 52.10), (-106.50, 52.10), (-106.50, 52.14), (-106.55, 52.14)]),
        Polygon([(-106.45, 52.10), (-106.40, 52.10), (-106.40, 52.14), (-106.45, 52.14)]),
        Polygon([(-106.65, 52.15), (-106.60, 52.15), (-106.60, 52.19), (-106.65, 52.19)]),
        Polygon([(-106.55, 52.15), (-106.50, 52.15), (-106.50, 52.19), (-106.55, 52.19)]),
        Polygon([(-106.45, 52.15), (-106.40, 52.15), (-106.40, 52.19), (-106.45, 52.19)]),
        Polygon([(-106.65, 52.20), (-106.60, 52.20), (-106.60, 52.24), (-106.65, 52.24)]),
        Polygon([(-106.55, 52.20), (-106.50, 52.20), (-106.50, 52.24), (-106.55, 52.24)]),
        Polygon([(-106.45, 52.20), (-106.40, 52.20), (-106.40, 52.24), (-106.45, 52.24)]),
        Polygon([(-106.35, 52.20), (-106.30, 52.20), (-106.30, 52.24), (-106.35, 52.24)]),
    ]
}

# GeoDataFrame is like a regular Pandas DataFrame but with a special 'geometry' column
# CRS = Coordinate Reference System
# EPSG:4326 is the standard GPS coordinate system (latitude/longitude in degrees)
# used by Google Maps, GPS devices, and most satellite data
gdf = gpd.GeoDataFrame(fields_data, crs="EPSG:4326")

# -------------------------------------------------------
# 2. CALCULATE GIS FEATURES
# -------------------------------------------------------

print(">>> Step 2: Calculating GIS features...")

# --- Area Calculation ---
# We cannot accurately measure area in degrees (EPSG:4326) because
# degrees have different physical sizes at different latitudes.
# So we first reproject to EPSG:3857 (Web Mercator) which uses
# meters as its unit — giving us accurate area measurements.
# Think of it like converting from a curved globe to a flat ruler.
gdf_metric = gdf.to_crs("EPSG:3857")

# .area returns area in square meters, divide by 10000 to get hectares
# 1 hectare = 10,000 square meters (roughly 2.5 acres)
gdf["area_hectares"] = (gdf_metric.geometry.area / 10000).round(2)

# --- Centroid Coordinates ---
# The centroid is the geometric center point of each field polygon.
# Like finding the center of an oddly shaped piece of land.
# Useful for placing map markers, spatial joins, and distance calculations.
# We extract the latitude (y) and longitude (x) of each centroid.
gdf["centroid_lat"] = gdf_metric.geometry.centroid.to_crs("EPSG:4326").y.round(6)
gdf["centroid_lon"] = gdf_metric.geometry.centroid.to_crs("EPSG:4326").x.round(6)

# --- Perimeter in Meters ---
# .length gives the total boundary length of each field polygon in meters
# (measured in the metric projection EPSG:3857 for accuracy).
# Useful for estimating fencing costs, irrigation planning, etc.
gdf["perimeter_m"] = gdf_metric.geometry.length.round(2)

# --- Shape Complexity Index ---
# This tells us how irregular or complex the shape of a field is.
# Formula: perimeter / sqrt(area)
# - A perfect square has the LOWEST possible shape index
# - A very jagged, irregular shaped field has a HIGHER shape index
# Why does this matter? Irregular fields are harder to farm efficiently
# (turning machinery, spray coverage gaps, etc.)
# In Project 2, this becomes a useful ML feature for yield prediction.
gdf["shape_index"] = (gdf["perimeter_m"] / np.sqrt(gdf_metric.geometry.area)).round(4)

# -------------------------------------------------------
# 3. SIMULATE NDVI CROP HEALTH SCORES
#
# NDVI = Normalized Difference Vegetation Index
# It measures how healthy/green the vegetation is, using satellite imagery.
# Scale: -1 to +1
#   > 0.5   = Healthy dense crops (green)
#   0.2-0.5 = Moderate / stressed crops (orange)
#   < 0.2   = Poor / dying crops or bare soil (red)
#
# In real life, NDVI is calculated from satellite light bands:
#   NDVI = (Near-Infrared - Red) / (Near-Infrared + Red)
# Healthy plants absorb red light but strongly reflect near-infrared.
#
# Here we simulate with random numbers for demonstration.
# np.random.seed(42) ensures we get the same "random" numbers
# every time we run — important for reproducibility.
# -------------------------------------------------------

print(">>> Step 3: Simulating NDVI crop health scores...")

np.random.seed(42)  # Fix random seed so results are consistent every run
gdf["ndvi_score"] = np.round(np.random.uniform(0.1, 0.85, len(gdf)), 3)

# Categorize NDVI score into human-readable health status
def ndvi_category(ndvi):
    if ndvi < 0.2:
        return "Poor"
    elif ndvi < 0.5:
        return "Moderate"
    else:
        return "Healthy"

gdf["health_status"] = gdf["ndvi_score"].apply(ndvi_category)

# Print summary to console so we can verify the data looks right
print(gdf[["field_id", "field_name", "crop_type", "area_hectares", "ndvi_score", "health_status"]])

# -------------------------------------------------------
# 4. SAVE TO MYSQL DATABASE
#
# We store all field data in MySQL so that:
# - It persists beyond this script (not lost when script ends)
# - Project 2 ML model can query it directly as training data
# - It mirrors a real production GeoAI pipeline where
#   field data is stored in a database and queried by multiple systems
# -------------------------------------------------------

print("\n>>> Step 4: Connecting to MySQL and saving results...")

conn = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="ayuze86",
    password="1Kanada1",       # MySQL password
    database="stonebridge"  # Target database
)

cursor = conn.cursor()

# Create the table if it does not already exist
# Each column stores one feature we calculated above
cursor.execute("""
    CREATE TABLE IF NOT EXISTS field_analysis (
        field_id        VARCHAR(10) PRIMARY KEY,   -- Unique identifier for each field
        field_name      VARCHAR(100),              -- Human readable field name
        crop_type       VARCHAR(50),               -- Type of crop planted
        area_hectares   FLOAT,                     -- Field area in hectares
        centroid_lat    FLOAT,                     -- Center point latitude
        centroid_lon    FLOAT,                     -- Center point longitude
        perimeter_m     FLOAT,                     -- Field boundary length in meters
        shape_index     FLOAT,                     -- Shape complexity (higher = more irregular)
        ndvi_score      FLOAT,                     -- Crop health score (0 to 1)
        health_status   VARCHAR(20),               -- Poor / Moderate / Healthy
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP  -- When record was inserted
    )
""")

# Insert each field row into the database
# ON DUPLICATE KEY UPDATE: if field_id already exists, just update
# the NDVI score and health status instead of throwing an error.
# This makes the script safe to run multiple times without duplicating data.
insert_query = """
    INSERT INTO field_analysis 
    (field_id, field_name, crop_type, area_hectares, centroid_lat, centroid_lon,
     perimeter_m, shape_index, ndvi_score, health_status)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        ndvi_score=VALUES(ndvi_score),
        health_status=VALUES(health_status)
"""

for _, row in gdf.iterrows():
    cursor.execute(insert_query, (
        row["field_id"], row["field_name"], row["crop_type"],
        row["area_hectares"], row["centroid_lat"], row["centroid_lon"],
        row["perimeter_m"], row["shape_index"], row["ndvi_score"], row["health_status"]
    ))

conn.commit()  # Commit = permanently save all inserts to the database
print(f">>> {cursor.rowcount} rows saved to MySQL table 'field_analysis'")

cursor.close()
conn.close()  # Always close the connection when done to free up resources

# -------------------------------------------------------
# 5. CREATE INTERACTIVE FOLIUM MAP
#
# Folium generates an HTML file with an interactive map
# powered by Leaflet.js (a popular JavaScript mapping library).
# Each field polygon is drawn on the map and colored by health status.
# Hovering over a field shows a popup with its details.
# This is the kind of visual output a GeoAI company like SGA
# would show to farmers or insurance assessors.
# -------------------------------------------------------

print("\n>>> Step 5: Generating interactive map...")

# Map each health status to a display color
def get_color(status):
    return {"Healthy": "green", "Moderate": "orange", "Poor": "red"}.get(status, "gray")

# Initialize the map centered over our field area in Saskatchewan
# zoom_start=10 gives a good regional view showing all fields
m = folium.Map(location=[52.17, -106.50], zoom_start=10, tiles="OpenStreetMap")

# Loop through each field and draw its polygon on the map
for _, row in gdf.iterrows():
    # Folium expects coordinates as (lat, lon) but Shapely stores them as (lon, lat)
    # So we flip the order here
    coords = [(lat, lon) for lon, lat in row.geometry.exterior.coords]

    folium.Polygon(
        locations=coords,
        color=get_color(row["health_status"]),       # Border color
        fill=True,
        fill_color=get_color(row["health_status"]),  # Fill color
        fill_opacity=0.5,                            # 50% transparent so map shows through
        tooltip=folium.Tooltip(f"""
            <b>{row['field_name']}</b><br>
            Crop: {row['crop_type']}<br>
            Area: {row['area_hectares']} ha<br>
            NDVI: {row['ndvi_score']}<br>
            Status: {row['health_status']}
        """)  # Tooltip popup appears when you hover over a field on the map
    ).add_to(m)

# Add a legend to the bottom-left corner of the map
# This is raw HTML injected into the Folium map
legend_html = """
<div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
     background-color: white; padding: 15px; border-radius: 8px;
     border: 2px solid grey; font-size: 14px;">
    <b>Crop Health (NDVI)</b><br>
    <i style="background:green;width:12px;height:12px;display:inline-block;"></i> Healthy (NDVI > 0.5)<br>
    <i style="background:orange;width:12px;height:12px;display:inline-block;"></i> Moderate (0.2 - 0.5)<br>
    <i style="background:red;width:12px;height:12px;display:inline-block;"></i> Poor (NDVI < 0.2)
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))

# Save the map as an HTML file in the same folder as this script
# Open it in any browser (Chrome, Firefox, Edge) to view interactively
map_file = "field_crop_health_map.html"
m.save(map_file)
print(f">>> Map saved as '{map_file}' — open in your browser!")

print("\n✅ PROJECT 1 COMPLETE!")
print("   - Field boundaries created as GIS polygons")
print("   - GIS features calculated (area, centroid, perimeter, shape index)")
print("   - NDVI crop health scores simulated")
print("   - All data stored in MySQL (ayuze86mysqlDB > field_analysis)")
print("   - Interactive map saved as field_crop_health_map.html")
print("\n   >>> Ready for Project 2: ML Crop Yield Loss Classifier!")