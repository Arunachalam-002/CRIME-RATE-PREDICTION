import pandas as pd
import yaml
import os

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def prepare_data(input_path, output_path):
    # Load raw data
    df = pd.read_csv(input_path)

    # Example cleaning: drop missing rows
    df = df.dropna()

    # Save cleaned data
    df.to_csv(output_path, index=False)
    print(f"[INFO] Cleaned data saved to {output_path}")

if __name__ == "__main__":
    config = load_config()
    input_file = config["data"]["raw"]
    output_file = config["data"]["cleaned"]

    prepare_data(input_file, output_file)
