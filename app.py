from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from src.utils import load_config

app = FastAPI(
    title="Car Evaluation API",
    description="API to predict car evaluation based on its features.",
    version="1.0.0"
)

config = load_config()
model = joblib.load(config['model']['save_path'])
preprocessor = joblib.load(config['model']['encoder_save_path'])

class CarFeatures(BaseModel):
    buying: str
    maint: str
    doors: str
    persons: str
    lug_boot: str
    safety: str

@app.get("/")
async def root():
    return {"message": "Welcome to Car Evaluation API. Go to /docs to test it."}

@app.post("/predict")
async def predict_car_evaluation(car_features: CarFeatures):
    try:
        input_data = pd.DataFrame([car_features.dict()])
        
        processed_data = preprocessor.transform(input_data)
        
        prediction = model.predict(processed_data)[0]
        
        return {
            "input_features": car_features.dict(),
            "prediction": prediction,
            "confidence": "High (Random Forest Model)"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

    