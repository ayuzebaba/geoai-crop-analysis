"""
=============================================================
PROJECT 2: ML Crop Yield Loss Classifier
Inspired by SGA's GeoAI - Crop Yield Loss Assessment
=============================================================
Skills used: Python, MySQL, Machine Learning (scikit-learn)

WHAT THIS SCRIPT DOES:
- Pulls 510 field records from MySQL (built in Project 1)
- Engineers new features: rainfall, soil quality, temperature
- Creates target variable: Yield Loss (Low / Medium / High)
- Trains a Random Forest Classifier to predict yield loss
- Evaluates model with accuracy, confusion matrix, feature importance
- Saves predictions back to MySQL
- Generates an interactive map colored by predicted yield loss
=============================================================
"""

import mysql.connector                              # Connect Python to MySQL
import pandas as pd                                 # Data manipulation
import numpy as np                                  # Numerical computations
import folium                                       # Interactive maps
import geopandas as gpd                             # GIS operations
from shapely.geometry import Polygon                # Field boundary polygons
from sklearn.ensemble import RandomForestClassifier # Our ML model
from sklearn.model_selection import train_test_split # Split data into train/test sets
from sklearn.metrics import (                       # Model evaluation tools
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder      # Convert text labels to numbers for ML

# -------------------------------------------------------
# 1. PULL DATA FROM MYSQL
#
# The database is our single source of truth.
# We pull all 510 records that we built in Projects 1
# and the synthetic data population script.
# This is how real ML pipelines work — data lives in a
# database and the model queries it fresh every run.
# -------------------------------------------------------

print(">>> Step 1: Pulling field data from MySQL...")

conn = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="ayuze86",
    password="1Kanada1",
    database="stonebridge"
)

# Read entire field_analysis table directly into a Pandas DataFrame
# pd.read_sql() is a powerful shortcut — no need to loop through cursor rows
query = "SELECT * FROM field_analysis"
df = pd.read_sql(query, conn)
conn.close()

print(f">>> Pulled {len(df)} records from MySQL")
print(df[["field_id", "crop_type", "area_hectares", "ndvi_score", "health_status"]].head(5))

# -------------------------------------------------------
# 2. FEATURE ENGINEERING
#
# Feature engineering = creating new input variables that
# help the model make better predictions.
# These are the factors that affect crop yield in real life.
# In a real system, SGA would pull these from:
#   - Weather APIs (rainfall, temperature)
#   - Soil survey databases (soil quality)
#   - Historical farm records
# Here we simulate them realistically based on crop type and NDVI.
# -------------------------------------------------------

print("\n>>> Step 2: Engineering new features...")

np.random.seed(42)  # Fix seed for reproducibility

n = len(df)

# --- Rainfall (mm) ---
# Saskatchewan average growing season rainfall: 200-450mm
# Fields with healthy NDVI tend to have received more rainfall
# We add NDVI influence to make rainfall correlated with crop health
# (more realistic than pure random)
df["rainfall_mm"] = np.round(
    200 + (df["ndvi_score"] * 200) + np.random.normal(0, 30, n), 1
)

# --- Soil Quality Score (1-10) ---
# 1 = very poor soil, 10 = excellent soil
# Larger fields tend to have been cultivated longer = better soil
# We add area influence to make soil quality slightly correlated with field size
df["soil_quality"] = np.round(
    np.clip(3 + (df["area_hectares"] / 500) * 4 + np.random.normal(0, 1.5, n), 1, 10), 1
)

# --- Average Growing Season Temperature (Celsius) ---
# Saskatchewan growing season (May-Aug) average: 14-22 degrees C
# Most crops have an optimal temperature range
df["temperature_avg"] = np.round(
    np.random.uniform(14, 22, n), 1
)

# --- Days Without Rain ---
# Consecutive dry days during growing season
# Negatively correlated with NDVI (more dry days = lower NDVI)
df["dry_days"] = np.round(
    np.clip(60 - (df["ndvi_score"] * 50) + np.random.normal(0, 8, n), 0, 90)
).astype(int)

print("New features added: rainfall_mm, soil_quality, temperature_avg, dry_days")
print(df[["field_id", "rainfall_mm", "soil_quality", "temperature_avg", "dry_days"]].head(5))

# -------------------------------------------------------
# 3. CREATE TARGET VARIABLE — YIELD LOSS
#
# The target variable is what we want the model to PREDICT.
# We derive yield loss from a combination of features:
#   - Low NDVI = more yield loss
#   - Low rainfall = more yield loss
#   - Low soil quality = more yield loss
#   - More dry days = more yield loss
#
# We calculate a "yield loss score" and bin it into 3 categories:
#   Low    = good harvest, minimal losses
#   Medium = moderate losses
#   High   = significant crop losses (insurance claim territory!)
# -------------------------------------------------------

print("\n>>> Step 3: Creating Yield Loss target variable...")

# Yield loss score combines all negative factors
# Each factor is normalized to contribute equally to the score
# Higher score = higher yield loss
df["yield_loss_score"] = (
    (1 - df["ndvi_score"]) * 0.35 +          # NDVI has 35% influence (most important)
    (1 - df["rainfall_mm"] / 450) * 0.25 +   # Rainfall has 25% influence
    (1 - df["soil_quality"] / 10) * 0.20 +   # Soil quality has 20% influence
    (df["dry_days"] / 90) * 0.20             # Dry days has 20% influence
)

# Bin the score into 3 yield loss categories
# pd.qcut divides data into equal-sized groups based on percentiles
# This ensures balanced classes for better ML training
df["yield_loss"] = pd.qcut(
    df["yield_loss_score"],
    q=3,
    labels=["Low", "Medium", "High"]
)

print("Yield Loss distribution:")
print(df["yield_loss"].value_counts())

# -------------------------------------------------------
# 4. PREPARE DATA FOR ML MODEL
#
# ML models only understand numbers — not text.
# So we need to:
# 1. Select our input features (X)
# 2. Select our target variable (y)
# 3. Convert any text columns to numbers
# 4. Split into training set (80%) and test set (20%)
#
# Train/Test Split explained:
#   - Training set: model LEARNS from this data
#   - Test set: model is EVALUATED on this data (never seen before)
#   - This simulates how the model performs on real new fields
# -------------------------------------------------------

print("\n>>> Step 4: Preparing data for ML model...")

# Select input features (X) — these are what the model uses to predict
# We include both GIS features (from Project 1) and new engineered features
feature_columns = [
    "area_hectares",    # Field size
    "perimeter_m",      # Field boundary length
    "shape_index",      # Field shape complexity
    "ndvi_score",       # Crop health from satellite
    "rainfall_mm",      # Rainfall during growing season
    "soil_quality",     # Soil quality score
    "temperature_avg",  # Average temperature
    "dry_days"          # Consecutive dry days
]

# We also include crop type but need to convert text to numbers first
# LabelEncoder converts: Wheat=7, Canola=1, Barley=0, etc.
le_crop = LabelEncoder()
df["crop_type_encoded"] = le_crop.fit_transform(df["crop_type"])
feature_columns.append("crop_type_encoded")

X = df[feature_columns]  # Input features matrix

# Target variable (y) — what we want to predict
# Also needs to be encoded to numbers: Low=1, Medium=2, High=0
le_yield = LabelEncoder()
y = le_yield.fit_transform(df["yield_loss"])

print(f"Features (X): {feature_columns}")
print(f"Target classes: {le_yield.classes_}")  # Shows the mapping

# Split data: 80% for training, 20% for testing
# random_state=42 ensures the same split every run (reproducibility)
# stratify=y ensures equal proportion of Low/Medium/High in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {len(X_train)} records (80%)")
print(f"Test set size:     {len(X_test)} records (20%)")

# -------------------------------------------------------
# 5. TRAIN THE RANDOM FOREST MODEL
#
# Random Forest builds many decision trees and combines
# their predictions by majority vote.
#
# Key parameters:
# n_estimators=200  = build 200 decision trees
#                     more trees = more reliable but slower
# max_depth=10      = each tree can be at most 10 levels deep
#                     prevents overfitting (memorizing training data)
# random_state=42   = reproducibility
# -------------------------------------------------------

print("\n>>> Step 5: Training Random Forest Classifier...")
print("    Building 200 decision trees — this takes a few seconds...")

rf_model = RandomForestClassifier(
    n_estimators=200,   # Number of trees in the forest
    max_depth=10,       # Maximum depth of each tree
    random_state=42,    # For reproducibility
    n_jobs=-1           # Use all CPU cores to speed up training
)

# .fit() is where the actual learning happens
# The model studies X_train and y_train to find patterns
rf_model.fit(X_train, y_train)

print("    Training complete!")

# -------------------------------------------------------
# 6. EVALUATE THE MODEL
#
# We test the model on X_test (data it has NEVER seen)
# and compare predictions to the real y_test answers.
#
# Accuracy = % of correct predictions
# Precision = of all fields predicted as High loss, how many actually were?
# Recall    = of all actual High loss fields, how many did we catch?
# F1 Score  = balance between precision and recall
#
# Confusion Matrix shows exactly where the model got confused
# -------------------------------------------------------

print("\n>>> Step 6: Evaluating model performance...")

# Make predictions on the test set
y_pred = rf_model.predict(X_test)

# Overall accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy:.2%}")
print("   (This means the model correctly predicted yield loss")
print(f"    for {accuracy:.2%} of the {len(X_test)} test fields)\n")

# Detailed performance per class
print("Classification Report:")
print("(Precision, Recall and F1-Score for each yield loss category)")
print(classification_report(y_test, y_pred, target_names=le_yield.classes_))

# Confusion Matrix
# Rows = actual yield loss, Columns = predicted yield loss
# Diagonal = correct predictions, Off-diagonal = mistakes
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print("(Rows = Actual, Columns = Predicted)")
cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {c}" for c in le_yield.classes_],
    columns=[f"Predicted {c}" for c in le_yield.classes_]
)
print(cm_df)

# -------------------------------------------------------
# 7. FEATURE IMPORTANCE
#
# One of the best things about Random Forest is it tells
# you WHICH features mattered most for predictions.
# This is invaluable for:
# - Understanding what drives yield loss
# - Reporting to farmers and insurance companies
# - Deciding which data to collect in future
# -------------------------------------------------------

print("\n>>> Step 7: Feature Importance Analysis...")
print("(Which factors most influence yield loss prediction?)\n")

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

for _, row in importance_df.iterrows():
    bar = "█" * int(row["importance"] * 100)  # Visual bar chart in terminal
    print(f"   {row['feature']:<25} {bar} {row['importance']:.3f}")

# -------------------------------------------------------
# 8. SAVE PREDICTIONS BACK TO MYSQL
#
# We add the model's predictions back to the database.
# This completes the full pipeline:
# Data in DB → ML Model → Predictions back in DB
# In production, SGA would use these predictions to
# automatically flag high-risk fields for insurance review.
# -------------------------------------------------------

print("\n>>> Step 8: Saving predictions back to MySQL...")

# Predict yield loss for ALL 510 records (not just test set)
all_predictions_encoded = rf_model.predict(X)
all_predictions = le_yield.inverse_transform(all_predictions_encoded)  # Convert numbers back to labels
df["yield_loss_predicted"] = all_predictions

# Also get prediction confidence (probability of the predicted class)
# This tells us how confident the model is about each prediction
prediction_proba = rf_model.predict_proba(X)
df["prediction_confidence"] = np.round(prediction_proba.max(axis=1), 3)

conn = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="ayuze86",
    password="1Kanada1",
    database="stonebridge"
)
cursor = conn.cursor()

# Add new columns to the table if they don't exist yet
try:
    cursor.execute("ALTER TABLE field_analysis ADD COLUMN yield_loss_predicted VARCHAR(20)")
    cursor.execute("ALTER TABLE field_analysis ADD COLUMN prediction_confidence FLOAT")
    cursor.execute("ALTER TABLE field_analysis ADD COLUMN rainfall_mm FLOAT")
    cursor.execute("ALTER TABLE field_analysis ADD COLUMN soil_quality FLOAT")
    cursor.execute("ALTER TABLE field_analysis ADD COLUMN temperature_avg FLOAT")
    cursor.execute("ALTER TABLE field_analysis ADD COLUMN dry_days INT")
except:
    pass  # Columns already exist — that's fine, just continue

# Update each record with its prediction
update_query = """
    UPDATE field_analysis
    SET yield_loss_predicted = %s,
        prediction_confidence = %s,
        rainfall_mm = %s,
        soil_quality = %s,
        temperature_avg = %s,
        dry_days = %s
    WHERE field_id = %s
"""

for _, row in df.iterrows():
    cursor.execute(update_query, (
        row["yield_loss_predicted"],
        row["prediction_confidence"],
        row["rainfall_mm"],
        row["soil_quality"],
        row["temperature_avg"],
        row["dry_days"],
        row["field_id"]
    ))

conn.commit()
print(f">>> Predictions saved for all {len(df)} fields in MySQL!")
cursor.close()
conn.close()

# -------------------------------------------------------
# 9. GENERATE UPDATED INTERACTIVE MAP
#
# We generate a new map showing yield loss predictions
# instead of NDVI health status.
# This is what SGA would show to crop insurance assessors —
# a map highlighting which fields are at HIGH risk of yield loss
# so they can prioritize their inspection resources.
# -------------------------------------------------------

print("\n>>> Step 9: Generating Yield Loss prediction map...")

# We need geometry to draw the fields on the map
# Recreate the polygons from centroid and approximate size
# (In real life you'd store the actual polygon WKT in the DB)

def get_yield_color(loss):
    # Red = High loss (urgent!), Orange = Medium, Green = Low
    return {"High": "red", "Medium": "orange", "Low": "green"}.get(loss, "gray")

m = folium.Map(location=[52.17, -106.50], zoom_start=10, tiles="OpenStreetMap")

# Only map the first 10 real fields (F001-F010) since we have their exact polygons
real_fields = df[df["field_id"].str.startswith("F")].head(10)

# Recreate the original field polygons (same as Project 1)
field_polygons = [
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

for i, (_, row) in enumerate(real_fields.iterrows()):
    coords = [(lat, lon) for lon, lat in field_polygons[i].exterior.coords]
    folium.Polygon(
        locations=coords,
        color=get_yield_color(row["yield_loss_predicted"]),
        fill=True,
        fill_color=get_yield_color(row["yield_loss_predicted"]),
        fill_opacity=0.6,
        tooltip=folium.Tooltip(f"""
            <b>{row['field_name']}</b><br>
            Crop: {row['crop_type']}<br>
            Area: {row['area_hectares']} ha<br>
            NDVI: {row['ndvi_score']}<br>
            Rainfall: {row['rainfall_mm']} mm<br>
            Soil Quality: {row['soil_quality']}/10<br>
            Dry Days: {row['dry_days']}<br>
            <b>Predicted Yield Loss: {row['yield_loss_predicted']}</b><br>
            Model Confidence: {row['prediction_confidence']:.0%}
        """)
    ).add_to(m)

# Legend
legend_html = """
<div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
     background-color: white; padding: 15px; border-radius: 8px;
     border: 2px solid grey; font-size: 14px;">
    <b>🌾 Predicted Yield Loss</b><br>
    <i style="background:green;width:12px;height:12px;display:inline-block;"></i> Low — Good harvest<br>
    <i style="background:orange;width:12px;height:12px;display:inline-block;"></i> Medium — Some losses<br>
    <i style="background:red;width:12px;height:12px;display:inline-block;"></i> High — Significant losses<br>
    <br><small>Powered by Random Forest ML Model</small>
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))

map_file = "field_yield_loss_map.html"
m.save(map_file)
print(f">>> Map saved as '{map_file}' — open in your browser!")

print("\n✅ PROJECT 2 COMPLETE!")
print("   - 510 field records pulled from MySQL")
print("   - 4 new features engineered (rainfall, soil quality, temperature, dry days)")
print("   - Yield Loss target variable created (Low / Medium / High)")
print("   - Random Forest model trained on 408 records (80%)")
print("   - Model evaluated on 102 records (20%)")
print("   - Predictions saved back to MySQL for all 510 fields")
print("   - Interactive yield loss map saved as field_yield_loss_map.html")
print("\n   >>> Ready for Project 3: Field Boundary Detection with Deep Learning!")