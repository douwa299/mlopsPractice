from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(title="House Price API")

# Load the model once, when the server starts
model = joblib.load("house_price_model.pkl")


class House(BaseModel):
    surface: int = Field(..., gt=0, description="Surface in m²")
    bedrooms: int = Field(..., ge=1, le=10)
    location_score: int = Field(..., ge=1, le=10)


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(house: House):
    X = pd.DataFrame([house.model_dump()])
    price = float(model.predict(X)[0])
    return {"predicted_price_mad": round(price, 2)}