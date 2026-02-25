"""
=============================================================
PROJECT 2B: Crop Yield Loss — Multiple ML Models Comparison
=============================================================
We train the SAME dataset on 5 different ML models and compare
their performance side by side. This is standard practice in
ML engineering — you never just pick one model blindly.
You try several and pick the best one for your use case.

Models compared:
1. Random Forest      — our Project 2 baseline
2. Logistic Regression — simple linear model, good baseline
3. XGBoost            — powerful gradient boosting, industry favourite
4. SVM                — Support Vector Machine, good for complex boundaries
5. Neural Network     — deep learning, most powerful but needs most data
=============================================================
"""

import mysql.connector
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings("ignore")  # Suppress minor warnings for clean output

# Try to import XGBoost — needs separate installation
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not installed. Run: pip install xgboost")
    print("    Continuing with other models...\n")

# -------------------------------------------------------
# 1. PULL DATA FROM MYSQL (same as Project 2)
# -------------------------------------------------------

print(">>> Step 1: Pulling field data from MySQL...")

conn = mysql.connector.connect(
    host="localhost",
    port=3306,
    user="ayuze86",
    password="1Kanada1",
    database="stonebridge"
)

df = pd.read_sql("SELECT * FROM field_analysis", conn)
conn.close()
print(f">>> Pulled {len(df)} records from MySQL")

# -------------------------------------------------------
# 2. FEATURE ENGINEERING (same as Project 2)
# -------------------------------------------------------

print(">>> Step 2: Engineering features...")

np.random.seed(42)
n = len(df)

df["rainfall_mm"] = np.round(200 + (df["ndvi_score"] * 200) + np.random.normal(0, 30, n), 1)
df["soil_quality"] = np.round(np.clip(3 + (df["area_hectares"] / 500) * 4 + np.random.normal(0, 1.5, n), 1, 10), 1)
df["temperature_avg"] = np.round(np.random.uniform(14, 22, n), 1)
df["dry_days"] = np.round(np.clip(60 - (df["ndvi_score"] * 50) + np.random.normal(0, 8, n), 0, 90)).astype(int)

# Create yield loss score and target variable
df["yield_loss_score"] = (
    (1 - df["ndvi_score"]) * 0.35 +
    (1 - df["rainfall_mm"] / 450) * 0.25 +
    (1 - df["soil_quality"] / 10) * 0.20 +
    (df["dry_days"] / 90) * 0.20
)

df["yield_loss"] = pd.qcut(df["yield_loss_score"], q=3, labels=["Low", "Medium", "High"])

# -------------------------------------------------------
# 3. PREPARE FEATURES AND TARGET
# -------------------------------------------------------

print(">>> Step 3: Preparing features and target variable...")

feature_columns = [
    "area_hectares", "perimeter_m", "shape_index", "ndvi_score",
    "rainfall_mm", "soil_quality", "temperature_avg", "dry_days"
]

# Encode crop type (text → number)
le_crop = LabelEncoder()
df["crop_type_encoded"] = le_crop.fit_transform(df["crop_type"])
feature_columns.append("crop_type_encoded")

X = df[feature_columns]

# Encode target variable (Low/Medium/High → 0/1/2)
le_yield = LabelEncoder()
y = le_yield.fit_transform(df["yield_loss"])

# Split into 80% training, 20% testing
# Same split for ALL models so comparison is fair
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------------------------------
# FEATURE SCALING — VERY IMPORTANT EXPLANATION
#
# Some models (Logistic Regression, SVM, Neural Network)
# are sensitive to the SCALE of input features.
# For example: area_hectares ranges from 50-500
#              ndvi_score ranges from 0-1
# The model might think area matters MORE just because
# its numbers are bigger — which is wrong!
#
# StandardScaler fixes this by transforming all features
# to have mean=0 and standard deviation=1.
# Formula: scaled_value = (value - mean) / std_deviation
#
# Random Forest and XGBoost do NOT need scaling because
# they use decision trees which split on relative values.
# But it never hurts to scale for those models either.
#
# We fit the scaler on TRAINING data only, then apply
# it to test data — to avoid "data leakage" (accidentally
# letting test data influence the training process).
# -------------------------------------------------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # Fit AND transform training data
X_test_scaled = scaler.transform(X_test)          # Only transform test data (no fitting!)

print(f"Training set: {len(X_train)} records | Test set: {len(X_test)} records")

# -------------------------------------------------------
# 4. DEFINE ALL MODELS
#
# Each model has different strengths and weaknesses.
# See detailed explanation below each model definition.
# -------------------------------------------------------

print("\n>>> Step 4: Defining all ML models...")

models = {}

# ---
# MODEL 1: RANDOM FOREST
# How it works: Builds hundreds of decision trees, each trained
# on a random subset of data and features. Final prediction
# is the majority vote across all trees.
# Strengths: Handles mixed data well, gives feature importance,
#            resistant to overfitting, works without scaling
# Weaknesses: Slower than simple models, less interpretable than
#             a single decision tree
# Best for: Tabular data with mixed feature types (our case!)
# ---
models["Random Forest"] = RandomForestClassifier(
    n_estimators=200,   # 200 trees in the forest
    max_depth=10,       # Limit tree depth to prevent overfitting
    random_state=42,
    n_jobs=-1           # Use all CPU cores
)

# ---
# MODEL 2: LOGISTIC REGRESSION
# How it works: Finds a LINEAR boundary between classes.
# Despite the name it's a CLASSIFICATION model, not regression.
# It calculates the probability of each class using the
# sigmoid function: P = 1 / (1 + e^(-z))
# where z = w1*feature1 + w2*feature2 + ... (weighted sum)
# Strengths: Fast, simple, highly interpretable, good baseline
# Weaknesses: Can't capture complex non-linear patterns.
#             If the relationship between features and yield
#             loss is curved/complex, it will struggle.
# Best for: Simple problems, good starting baseline to beat
# REQUIRES feature scaling!
# ---
models["Logistic Regression"] = LogisticRegression(
    max_iter=1000,      # Maximum iterations to find optimal weights
                        # Default 100 is often not enough — increase to avoid warnings
    random_state=42,
    multi_class="auto"  # Automatically handles 3 classes (Low/Medium/High)
)

# ---
# MODEL 3: XGBOOST (Extreme Gradient Boosting)
# How it works: Builds trees SEQUENTIALLY — each new tree
# focuses on correcting the mistakes of the previous trees.
# This is called "boosting" — the model boosts its performance
# by learning from its own errors step by step.
# Formula: Final prediction = sum of all tree predictions
#          Each tree has a learning_rate weight applied
# Strengths: Usually highest accuracy on tabular data,
#            winner of most Kaggle competitions,
#            handles missing values automatically
# Weaknesses: More hyperparameters to tune, can overfit
#             if not tuned carefully
# Best for: When you need maximum accuracy on structured/tabular data
# Industry: Used by banks, insurance companies, tech giants
# ---
if XGBOOST_AVAILABLE:
    models["XGBoost"] = XGBClassifier(
        n_estimators=200,       # Number of boosting rounds (trees)
        max_depth=6,            # Depth of each tree
        learning_rate=0.1,      # How much each tree contributes to final answer
                                # Lower = slower learning but more accurate
        random_state=42,
        eval_metric="mlogloss", # Loss function for multi-class problems
        verbosity=0             # Suppress XGBoost's own output
    )

# ---
# MODEL 4: SUPPORT VECTOR MACHINE (SVM)
# How it works: Finds the OPTIMAL boundary (hyperplane) between
# classes that maximizes the margin (gap) between classes.
# With the RBF kernel it can handle non-linear boundaries by
# projecting data into higher dimensions where it becomes linearly separable.
# Think of it like: if you can't draw a straight line to separate
# two groups on a flat table, lift one group into 3D space where
# you suddenly CAN separate them with a flat plane.
# Strengths: Very effective in high-dimensional spaces,
#            works well with clear class separation,
#            memory efficient
# Weaknesses: Slow on large datasets (our 510 records is fine),
#             hard to interpret, sensitive to feature scaling
# Best for: Complex classification with clear boundaries,
#           smaller to medium datasets
# REQUIRES feature scaling!
# ---
models["SVM"] = SVC(
    kernel="rbf",       # Radial Basis Function kernel — handles non-linear boundaries
                        # Other options: 'linear', 'poly', 'sigmoid'
    C=1.0,              # Regularization parameter — how strictly to avoid misclassification
                        # Higher C = tries harder to classify all training points correctly
                        # but risks overfitting
    gamma="scale",      # How far the influence of a single training example reaches
                        # 'scale' = automatically set based on feature variance
    random_state=42,
    probability=True    # Enable probability estimates (needed for confidence scores)
)

# ---
# MODEL 5: NEURAL NETWORK (Multi-Layer Perceptron)
# How it works: Inspired by the human brain — consists of
# layers of "neurons" connected by weighted edges.
# Input layer → Hidden layers → Output layer
# Each neuron applies: output = activation(weights × inputs + bias)
# The network learns by adjusting weights using backpropagation
# (calculating how much each weight contributed to the error
# and nudging it in the right direction)
# Our architecture: 9 inputs → 64 neurons → 32 neurons → 3 outputs
# Strengths: Can learn extremely complex patterns,
#            foundation of deep learning and AI revolution,
#            flexible architecture
# Weaknesses: Needs more data than other models (510 records is small),
#             slow to train, hard to interpret (black box),
#             sensitive to scaling, many hyperparameters
# Best for: Large datasets, image recognition (Project 3!),
#           complex non-linear relationships
# Note: For Project 3 we'll use a much deeper neural network (U-Net)
# REQUIRES feature scaling!
# ---
models["Neural Network"] = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # Two hidden layers: first with 64 neurons, second with 32
                                   # Network shape: 9 inputs → 64 → 32 → 3 outputs
    activation="relu",             # ReLU activation function: output = max(0, input)
                                   # Most popular activation — fast and effective
    max_iter=500,                  # Maximum training iterations (epochs)
    random_state=42,
    early_stopping=True,           # Stop training if performance stops improving
                                   # Prevents overfitting on small datasets like ours
    validation_fraction=0.1        # Use 10% of training data to monitor for early stopping
)

# -------------------------------------------------------
# 5. TRAIN AND EVALUATE ALL MODELS
#
# We loop through each model, train it, make predictions,
# and collect the results for side-by-side comparison.
# This is called a "model comparison pipeline" and is
# standard practice in ML engineering.
# -------------------------------------------------------

print("\n>>> Step 5: Training and evaluating all models...\n")
print("=" * 65)

results = []  # Store results for final comparison table

for model_name, model in models.items():

    print(f"\n{'='*65}")
    print(f"  MODEL: {model_name}")
    print(f"{'='*65}")

    # Some models need scaled features, others don't
    # Tree-based models (Random Forest, XGBoost) work fine without scaling
    # Linear and distance-based models need scaling
    needs_scaling = model_name in ["Logistic Regression", "SVM", "Neural Network"]

    if needs_scaling:
        # Use scaled features for sensitive models
        X_tr, X_te = X_train_scaled, X_test_scaled
        print("  (Using scaled features)")
    else:
        # Use original features for tree-based models
        X_tr, X_te = X_train.values, X_test.values
        print("  (Using original features — scaling not required)")

    # --- TRAIN ---
    # .fit() is where the model learns from training data
    # Every model uses the same .fit() interface in scikit-learn
    print(f"  Training...")
    model.fit(X_tr, y_train)

    # --- PREDICT ---
    # .predict() applies what the model learned to new test data
    # Every model uses the same .predict() interface
    y_pred = model.predict(X_te)

    # --- EVALUATE ---
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  🎯 Accuracy: {accuracy:.2%}")

    # Detailed report per class
    print(f"\n  Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=le_yield.classes_,
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {c}" for c in le_yield.classes_],
        columns=[f"Pred {c}" for c in le_yield.classes_]
    )
    print(f"  Confusion Matrix:")
    print(cm_df.to_string(index=True))

    # Feature Importance — only available for tree-based models
    if model_name == "Random Forest":
        print(f"\n  Feature Importance (Random Forest only):")
        fi = pd.DataFrame({
            "feature": feature_columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)
        for _, row in fi.iterrows():
            bar = "█" * int(row["importance"] * 100)
            print(f"    {row['feature']:<25} {bar} {row['importance']:.3f}")

    elif model_name == "XGBoost" and XGBOOST_AVAILABLE:
        print(f"\n  Feature Importance (XGBoost):")
        fi = pd.DataFrame({
            "feature": feature_columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)
        for _, row in fi.iterrows():
            bar = "█" * int(row["importance"] * 100)
            print(f"    {row['feature']:<25} {bar} {row['importance']:.3f}")

    elif model_name == "Logistic Regression":
        # Logistic Regression has coefficients instead of feature importance
        # Coefficient = how much a 1-unit increase in the feature
        # pushes the prediction toward each class
        # Larger absolute value = stronger influence on prediction
        print(f"\n  Feature Coefficients (Logistic Regression):")
        print("  (Shows how strongly each feature pushes toward each class)")
        coef_df = pd.DataFrame(
            model.coef_,
            columns=feature_columns,
            index=le_yield.classes_
        ).T
        print(coef_df.round(3).to_string())

    # Store results for final comparison
    results.append({
        "Model": model_name,
        "Accuracy": f"{accuracy:.2%}"
    })

# -------------------------------------------------------
# 6. FINAL COMPARISON TABLE
#
# Side by side comparison of all models.
# This is what you'd present to a client or in an interview
# to justify your model choice.
# -------------------------------------------------------

print(f"\n\n{'='*65}")
print("  🏆 FINAL MODEL COMPARISON")
print(f"{'='*65}")
results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
results_df.index = range(1, len(results_df) + 1)
print(results_df.to_string())

print(f"\n{'='*65}")
print("  📊 MODEL SELECTION GUIDE")
print(f"{'='*65}")
print("""
  Random Forest   → Best balance of accuracy + interpretability
                    Great for explaining to farmers/insurers
                    Shows which features drive yield loss

  XGBoost         → Usually highest accuracy on tabular data
                    Industry standard for structured data
                    Use when accuracy is the top priority

  Logistic Reg.   → Fastest, most interpretable
                    Good baseline to beat
                    Use to quickly check if problem is linearly separable

  SVM             → Good with complex decision boundaries
                    Works well on smaller datasets
                    Hard to explain to non-technical stakeholders

  Neural Network  → Most powerful but needs more data
                    Our 510 records is too small to shine here
                    Will dominate in Project 3 with image data!
""")

print("✅ PROJECT 2B COMPLETE — All 5 models trained and compared!")
print("\n   >>> Ready for Project 3: Field Boundary Detection with Deep Learning!")