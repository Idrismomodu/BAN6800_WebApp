from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

# If you used a scaler, try loading it (ignore if not found)
try:
    scaler = joblib.load("scaler.pkl")
except:
    scaler = None

app = FastAPI(title="RFM KMeans API")

class RFMInput(BaseModel):
    recency: float
    frequency: float
    monetary: float

@app.get("/")
def home():
    return {"message": "RFM KMeans API is running!"}

@app.post("/predict")
def predict(data: RFMInput):
    features = np.array([[data.recency, data.frequency, data.monetary]])
    if scaler:
        features = scaler.transform(features)
    cluster = int(model.predict(features)[0])
    return {"cluster": cluster}
