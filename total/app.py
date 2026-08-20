from fastapi import FastAPI
from pydantic import BaseModel
import httpx

app = FastAPI(title="Backend API Gateway")

MODEL_SERVICE_URL = "http://model_service:8001/predict"

class CarFeatures(BaseModel):
    buying: str
    maint: str
    doors: str
    persons: str
    lug_boot: str
    safety: str

@app.post("/api/predict")
async def predict_car(features: CarFeatures):
    async with httpx.AsyncClient() as client:
        response = await client.post(MODEL_SERVICE_URL, json=features.dict())
        return response.json()
