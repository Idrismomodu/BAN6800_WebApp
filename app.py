from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

# Try to load scaler (optional)
try:
    scaler = joblib.load("scaler.pkl")
except:
    scaler = None

app = FastAPI(title="RFM KMeans API")

# ✅ Adjust to 2 features
class RFMInput(BaseModel):
    recency: float
    frequency: float

@app.get("/")
def home():
    return {"message": "RFM KMeans API is running!"}

@app.post("/predict")
def predict(data: RFMInput):
    # ✅ Only 2 inputs now
    features = np.array([[data.recency, data.frequency]])
    if scaler is not None:
        features = scaler.transform(features)
    cluster = int(model.predict(features)[0])
    return {"cluster": cluster}

