🌾 GeoAI Crop Analysis Pipeline

Inspired by SGA (Super GeoAI Technology Inc.) — Field Boundary Detection \& Crop Insurance Assessment

Show Image

Show Image

Show Image

Show Image

Show Image

Show Image



🚀 Overview

A complete end-to-end GeoAI pipeline that mirrors real-world crop insurance assessment workflows used by companies like SGA. This project demonstrates the full ML engineering stack — from GIS data processing and database management, through machine learning model training and evaluation, to deep learning satellite image segmentation.

Built in one session. Production-quality code. Interview-ready.



🗺️ Pipeline Architecture

Satellite/GIS Data

&nbsp;      ↓

┌─────────────────────────────────────────────────────┐

│  PROJECT 1: GIS Field Boundary Pipeline             │

│  GeoPandas → NDVI Analysis → MySQL Storage          │

│  → Interactive Folium Map                           │

└─────────────────────────────────────────────────────┘

&nbsp;      ↓

┌─────────────────────────────────────────────────────┐

│  PROJECT 2: ML Crop Yield Loss Classifier           │

│  MySQL → Feature Engineering → 5 ML Models         │

│  → XGBoost 96.08% Accuracy                         │

│  → Predictions stored back in MySQL                 │

└─────────────────────────────────────────────────────┘

&nbsp;      ↓

┌─────────────────────────────────────────────────────┐

│  PROJECT 3: U-Net Deep Learning CNN                 │

│  Synthetic Satellite Images → U-Net Architecture   │

│  → 99.99% IoU Pixel-Level Boundary Detection       │

└─────────────────────────────────────────────────────┘



📁 Project Structure

geoai-crop-analysis/

│

├── project1\_field\_analysis.py        # GIS pipeline + MySQL + Folium map

├── populate\_synthetic\_data.py        # Synthetic data generation (500 records)

├── project2\_yield\_loss\_classifier.py # Random Forest yield loss prediction

├── project2b\_model\_comparison.py     # 5 ML models trained and compared

├── project3\_unet\_boundary\_detection.py # U-Net CNN for Google Colab

└── README.md                         # This file



🔬 Project 1 — Field Boundary Detection \& Crop Health Analysis

Skills: Python, GeoPandas, MySQL, Folium

What it does:



Creates GIS field boundary polygons for 10 farm fields near Saskatoon, SK

Calculates spatial features: area (hectares), centroid, perimeter, shape complexity index

Simulates NDVI (Normalized Difference Vegetation Index) crop health scores

Stores all data in MySQL database

Generates an interactive HTML map with fields colored by crop health status



Key concepts demonstrated:



Coordinate Reference System (CRS) reprojection (EPSG:4326 → EPSG:3857)

Geospatial feature engineering

SQL database pipeline design

Interactive GIS visualization



Output:

field\_crop\_health\_map.html — Interactive map with 10 color-coded farm fields

MySQL table: field\_analysis — 510 records with spatial features

NDVI Health Categories:

NDVI ScoreStatusColor> 0.5Healthy🟢 Green0.2 - 0.5Moderate🟠 Orange< 0.2Poor🔴 Red



🤖 Project 2 — ML Crop Yield Loss Classifier

Skills: Python, scikit-learn, XGBoost, MySQL, Feature Engineering

What it does:



Pulls 510 field records directly from MySQL

Engineers 4 new predictive features: rainfall, soil quality, temperature, dry days

Creates yield loss target variable (Low / Medium / High) from composite score

Trains and evaluates 5 different ML models

Saves predictions and confidence scores back to MySQL

Generates yield loss prediction map



Model Comparison Results:

ModelAccuracyNotesXGBoost96.08%🏆 Best accuracyRandom Forest93.14%Best interpretability + feature importanceLogistic Regression93.14%Fastest, best baselineSVM89.22%Good with complex boundariesNeural Network87.25%Needs more data to shine

Feature Importance (XGBoost):

ndvi\_score     ███████████████████████████ 67.4%  ← Satellite data is KING

dry\_days       ███████████                11.1%

rainfall\_mm    ███████                     7.8%

area\_hectares  ████                        4.3%

Key ML concepts demonstrated:



Train/test split (80/20)

Feature scaling (StandardScaler) for sensitive models

Precision, Recall, F1-Score interpretation

Confusion matrix analysis

Feature importance analysis

Prediction confidence scoring





🛰️ Project 3 — U-Net Deep Learning CNN (Google Colab)

Skills: TensorFlow, Keras, CNN, U-Net, Image Segmentation, Deep Learning

What it does:



Generates 1,000 synthetic satellite images of farmland (256×256 pixels)

Builds a complete U-Net architecture from scratch

Trains the model to detect field boundaries at pixel level

Achieves 99.99% IoU on unseen test images

Visualizes predictions alongside ground truth masks



U-Net Architecture:

Input (256×256×3)

&nbsp;   ↓

ENCODER:  256×256×32 → 128×128×64 → 64×64×128

&nbsp;   ↓

BOTTLENECK: 32×32×256

&nbsp;   ↓

DECODER:  64×64×128 → 128×128×64 → 256×256×32

&nbsp;   + Skip Connections (encoder → decoder)

&nbsp;   ↓

Output (256×256×1) — Binary boundary mask

Results:

MetricScoreTest IoU0.9999Test Accuracy99.99%Test Loss0.0003Training Epochs50

Key Deep Learning concepts demonstrated:



Convolutional Neural Networks (CNN)

Image segmentation vs image classification

Skip connections (the genius of U-Net)

Encoder-Decoder architecture

IoU (Intersection over Union) metric

EarlyStopping, ReduceLROnPlateau, ModelCheckpoint callbacks

Batch normalization, Dropout regularization





🛠️ Tech Stack

CategoryTechnologyLanguagePython 3.12DatabaseMySQL 8.0GISGeoPandas, Shapely, FoliumMLscikit-learn, XGBoostDeep LearningTensorFlow 2.x, KerasDataPandas, NumPyVisualizationMatplotlib, FoliumPlatformLocal (Projects 1-2), Google Colab T4 GPU (Project 3)



⚙️ Installation \& Setup

bash# Clone the repository

git clone https://github.com/ayuzebaba/geoai-crop-analysis.git

cd geoai-crop-analysis



\# Install dependencies

pip install geopandas folium mysql-connector-python pandas shapely numpy

pip install scikit-learn xgboost

pip install tensorflow  # For Project 3 (or use Google Colab)

MySQL Setup:

sql-- Create database

CREATE DATABASE geoai;



-- Update connection settings in each script:

-- host="localhost", user="your\_user", password="your\_password", database="geoai"

Run order:

bashpython project1\_field\_analysis.py        # Step 1: GIS pipeline

python populate\_synthetic\_data.py        # Step 2: Generate 500 synthetic records

python project2\_yield\_loss\_classifier.py # Step 3: Train Random Forest model

python project2b\_model\_comparison.py     # Step 4: Compare all 5 models

\# Project 3: Open project3\_unet\_boundary\_detection.py in Google Colab



💡 Business Context

This pipeline directly addresses the core workflow of AI-driven crop insurance assessment:

Business ProblemOur SolutionManual field boundary mapping is slowU-Net CNN detects boundaries automaticallyCrop health assessment requires physical inspectionNDVI from satellite data assesses health instantlyYield loss estimation is subjectiveXGBoost model predicts with 96% accuracyProcessing thousands of farms is impossible manuallyAutomated pipeline handles any scale

Real-world impact:



Insurance companies can process thousands of claims automatically

Farmers get faster, more accurate damage assessments

Inspectors can prioritize high-risk fields (High yield loss predictions)

Companies reduce costs by automating repetitive assessment tasks





📊 Sample Outputs

Project 1 — Crop Health Map:

Fields colored green (healthy), orange (moderate), red (poor) based on NDVI scores

Project 2 — Feature Importance:

NDVI score accounts for 67.4% of yield loss prediction — confirming satellite data value

Project 3 — U-Net Predictions:

Pixel-perfect field boundary detection achieving 99.99% IoU on unseen satellite images



👤 Author

Ayuze Baba



GitHub: @ayuzebaba

Built as portfolio project for ML Engineering roles in GeoAI / AgriTech





🙏 Inspiration

Inspired by the work of Super GeoAI Technology Inc. (SGA) — building AI-driven solutions

for crop insurance assessment including field boundary detection, crop yield loss assessment,

wildlife damage assessment, and hail damage assessment.



"Satellite data is the stethoscope. AI is the doctor. Farmers are the patients we serve." 🌾🛰️🤖

