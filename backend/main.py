from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import pandas as pd
import os

# -----------------------------
# Load label encoder and feature columns
# -----------------------------
with open("labelencoder.pkl", "rb") as f:
    le = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_cols = pickle.load(f)

# -----------------------------
# Load all crop models dynamically
# -----------------------------
models = {}
for file in os.listdir("."):
    if file.endswith("_model.pkl") and file not in ["labelencoder.pkl", "feature_columns.pkl"]:
        crop_name = file.replace("_model.pkl", "").upper()
        with open(file, "rb") as f:
            models[crop_name] = pickle.load(f)

print(f"Loaded models for crops: {list(models.keys())}")

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Crop Recommendation API")

# -----------------------------
# Enable CORS for frontend
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for testing; in production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Input model
# -----------------------------
class CropInput(BaseModel):
    district: str
    area: float  # available area in hectares

# -----------------------------
# Helper to prepare model input
# -----------------------------
def prepare_input(district, crop_area_col, area_value):
    district_clean = district.strip().upper()  # clean district input
    X_input = pd.DataFrame([[0]*len(feature_cols)], columns=feature_cols)
    if crop_area_col in X_input.columns:
        X_input[crop_area_col] = area_value
    try:
        X_input['DISTRICT_ENCODED'] = le.transform([district_clean])[0]
    except ValueError:
        return None  # unknown district
    return X_input

# -----------------------------
# Recommendation endpoint
# -----------------------------
@app.post("/recommend")
def recommend_crop(data: CropInput):
    results = []

    for crop, model in models.items():
        crop_area_col = f"{crop}_AREA_HECT"

        # skip crop if feature column does not exist
        if crop_area_col not in feature_cols:
            continue

        X_input = prepare_input(data.district, crop_area_col, data.area)
        if X_input is None:
            return {"error": f"District '{data.district}' not recognized."}

        # predict probability for class 1 ("Good idea") safely
        proba = model.predict_proba(X_input)[0]
        if proba.shape[0] == 1:  # only one class present
            if model.classes_[0] == 1:
                prob = 1.0
            else:
                prob = 0.0
        else:
            # find the index of class 1
            class_1_index = list(model.classes_).index(1)
            prob = proba[class_1_index]

        results.append({"crop": crop, "probability": round(float(prob), 3)})

    if not results:
        return {"error": "No valid crops available for prediction."}

    # Sort results by probability descending
    results_sorted = sorted(results, key=lambda x: x['probability'], reverse=True)
    best_crop = results_sorted[0]
    top_3_crops = results_sorted[:3]

    return {
        "district": data.district.strip().upper(),
        "available_area": data.area,
        "recommended_crop": best_crop,
        "top_3_crops": top_3_crops
    }
