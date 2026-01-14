import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("DataSet/cereal_production_statistics_maha_season_2007.csv")
print("Original columns:", df.columns.tolist())

# -----------------------------
# Clean column names
# -----------------------------
df.columns = (
    df.columns
    .str.strip()
    .str.replace(r"\s+", "_", regex=True)
    .str.replace(r"\.", "", regex=True)
    .str.upper()
)
print("Cleaned columns:", df.columns.tolist())

# -----------------------------
# Clean DISTRICT names
# -----------------------------
df['DISTRICT'] = df['DISTRICT'].astype(str).str.strip().str.upper()

# -----------------------------
# Handle missing AREA values
# -----------------------------
area_cols = [col for col in df.columns if "AREA" in col]
df[area_cols] = df[area_cols].fillna(0)

# -----------------------------
# Encode District
# -----------------------------
le = LabelEncoder()
df['DISTRICT_ENCODED'] = le.fit_transform(df['DISTRICT'])

# Save label encoder
with open("labelencoder.pkl", "wb") as f:
    pickle.dump(le, f)

# -----------------------------
# Save cleaned dataset
# -----------------------------
df.to_csv("DataSet/cereal_production_statistics_maha_season_2007.csv", index=False)
print("Dataset preprocessing complete. Cleaned districts and encoded saved.")
