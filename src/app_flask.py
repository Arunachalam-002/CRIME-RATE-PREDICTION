from flask import Flask, render_template, jsonify
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    preds = pd.read_csv("outputs/predictions.csv")
    return preds.to_html()

@app.route("/metrics")
def metrics():
    metrics = pd.read_csv("outputs/metrics.csv")
    return metrics.to_dict(orient="records")

if __name__ == "__main__":
    app.run(debug=True)
