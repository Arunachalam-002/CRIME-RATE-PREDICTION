import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.title("📊 Crime Analytics Dashboard")

# Load model and data
model = joblib.load("outputs/model.pkl")
preds = pd.read_csv("outputs/predictions.csv")
metrics = pd.read_csv("outputs/metrics.csv")

st.subheader("Prediction Results")
st.dataframe(preds)

st.subheader("Performance Metrics")
st.write(metrics)

fig = px.line(preds, x="Year", y=["Predicted", "Actual"], title="Crime Trend Prediction")
st.plotly_chart(fig)
