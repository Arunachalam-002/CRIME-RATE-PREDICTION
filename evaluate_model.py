import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/raw/crime_data.csv")

# Example: aggregate crime counts per City per Date
df['Date of Occurrence'] = pd.to_datetime(df['Date of Occurrence'])
agg_df = df.groupby(['City', 'Date of Occurrence']).size().reset_index(name='Crime_Count')

# Features: City encoding, day/month extraction
agg_df['Day'] = agg_df['Date of Occurrence'].dt.day
agg_df['Month'] = agg_df['Date of Occurrence'].dt.month
agg_df['Year'] = agg_df['Date of Occurrence'].dt.year

# Encode City
agg_df = pd.get_dummies(agg_df, columns=['City'], drop_first=True)

# Target
y_true = agg_df['Crime_Count']

# Features (drop Date columns and target)
X = agg_df.drop(columns=['Crime_Count', 'Date of Occurrence'])

# Load model
model = joblib.load("outputs/model.pkl")

# Predictions
y_pred = model.predict(X)

# Evaluation
mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred, squared=False)
r2 = r2_score(y_true, y_pred)

print("Model Evaluation:")
print(f"MAE: {mae}")
print(f"RMSE: {rmse}")
print(f"R² Score: {r2}")
