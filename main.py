from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model & encoder
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

app = FastAPI(title="Iris Flower Prediction API", description="Predict Iris species")

# Input schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    prediction: str

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: IrisInput):
    try:
        features = np.array([[input_data.sepal_length, input_data.sepal_width,
                              input_data.petal_length, input_data.petal_width]])
        pred = model.predict(features)[0]
        label = encoder.inverse_transform([pred])[0]
        return PredictionOutput(prediction=label)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "Logistic Regression",
        "problem_type": "Classification",
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "target_classes": list(encoder.classes_)
    }
