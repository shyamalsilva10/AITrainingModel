import pandas as pd
import pickle
import re
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

# -----------------------------
# Load cleaned dataset
# -----------------------------
df = pd.read_csv("DataSet/cereal_production_statistics_maha_season_2007.csv")

# -----------------------------
# Features
# -----------------------------
feature_cols = [col for col in df.columns if "AREA" in col] + ["DISTRICT_ENCODED"]

# -----------------------------
# Get all crops from *_PROD_MT columns
# -----------------------------
crops = [col.replace("_PROD_MT", "") for col in df.columns if "_PROD_MT" in col]

# -----------------------------
# Train model per crop
# -----------------------------
for crop in crops:
    prod_col = f"{crop}_PROD_MT"

    # Clean production column
    df[prod_col] = df[prod_col].astype(str).str.strip()
    df[prod_col] = pd.to_numeric(df[prod_col], errors='coerce').fillna(0)

    # Skip if all zeros
    if df[prod_col].sum() == 0:
        print(f"Skipping {crop}, all production values zero.")
        continue

    # Create binary target
    target_col = f"{crop}_TARGET"
    df[target_col] = (df[prod_col] >= df[prod_col].median()).astype(int)
    print(f"Created target: {target_col}")

    # Features & target
    X = df[feature_cols]
    y = df[target_col]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = ExtraTreesClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model safely
    safe_crop_name = re.sub(r"[^\w]", "_", crop.lower())
    filename = f"{safe_crop_name}_model.pkl"
    with open(filename, "wb") as f:
        pickle.dump(model, f)

    print(f"Model saved: {filename}")

# -----------------------------
# Save feature columns
# -----------------------------
with open("feature_columns.pkl", "wb") as f:
    pickle.dump(feature_cols, f)

print("All models trained and feature columns saved.")
