# src/train_and_forecast.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Paths
INPUT_CSV = "data/raw/crime_data.csv"
OUTPUT_FOLDER = "outputs"
MODEL_PATH = os.path.join(OUTPUT_FOLDER, "model.pkl")
PREDICTIONS_PATH = os.path.join(OUTPUT_FOLDER, "predictions.csv")
METRICS_PATH = os.path.join(OUTPUT_FOLDER, "metrics.csv")
FEATURE_IMPORTANCE_PATH = os.path.join(OUTPUT_FOLDER, "feature_importances.csv")

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load data
df = pd.read_csv(INPUT_CSV)

# Convert Date of Occurrence to datetime and extract Year and Month
df['Date'] = pd.to_datetime(df['Date of Occurrence'], errors='coerce')
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month

# Drop rows with missing critical data
df = df.dropna(subset=['Year', 'Month', 'City', 'Crime Description'])

# Aggregate to get total crimes per Year-Month-City-Crime
crime_counts = df.groupby(['Year', 'Month', 'City', 'Crime Description']).size().reset_index(name='Total_Crimes')

# One-hot encode categorical features
crime_encoded = pd.get_dummies(crime_counts, columns=['City', 'Crime Description'])

# Features and target
X = crime_encoded.drop(columns=['Total_Crimes', 'Year', 'Month'])
y = crime_encoded['Total_Crimes']

# Train RandomForest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Predict on training set
y_pred = model.predict(X)

# Save model
joblib.dump(model, MODEL_PATH)

# Save metrics
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)
metrics_df = pd.DataFrame({"MSE": [mse], "R2": [r2]})
metrics_df.to_csv(METRICS_PATH, index=False)

# Save feature importances
feature_importances = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)
feature_importances.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

# Prepare future years for forecasting
future_years = [2025, 2026, 2027, 2028, 2029, 2030]
all_cities = df['City'].unique()
all_crimes = df['Crime Description'].unique()

future_data = []
for year in future_years:
    for month in range(1, 13):
        for city in all_cities:
            for crime in all_crimes:
                row = {"Year": year, "Month": month}
                # one-hot encoding
                for c in all_cities:
                    row['City_' + c] = 1 if c == city else 0
                for cr in all_crimes:
                    row['Crime Description_' + cr] = 1 if cr == crime else 0
                future_data.append(row)

future_df = pd.DataFrame(future_data)

# Ensure all columns match training features
for col in X.columns:
    if col not in future_df.columns:
        future_df[col] = 0
future_df = future_df[X.columns]

# Predict future
future_df['Predicted_Crimes'] = model.predict(future_df)

# Save predictions
future_df.to_csv(PREDICTIONS_PATH, index=False)

print("Training complete. Outputs saved in 'outputs/' folder.")
