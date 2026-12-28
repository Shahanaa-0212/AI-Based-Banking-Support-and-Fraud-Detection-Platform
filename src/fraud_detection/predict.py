import os
import json
import joblib
import pandas as pd


BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "fraud_detection_model.pkl"
)

CONFIG_PATH = os.path.join(
    BASE_DIR, "models", "fraud_model_config.json"
)


def load_model():
    model = joblib.load(MODEL_PATH)

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    return model, config


def predict_fraud(transaction):
    model, config = load_model()

    input_data = pd.DataFrame(
        [transaction],
        columns=config["feature_columns"]
    )

    probability = model.predict_proba(input_data)[0][1]
    prediction = int(probability >= config["threshold"])

    return {
        "fraud_prediction": prediction,
        "fraud_probability": round(float(probability), 4),
        "risk_status": "High Risk" if prediction == 1 else "Low Risk"
    }