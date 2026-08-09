from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "retail_model.joblib"

app = FastAPI(
    title="Retail Demand Predictor API",
    description="API para predecir demanda de productos usando Machine Learning.",
    version="1.0.0",
)


class PredictionInput(BaseModel):
    store_nbr: int
    family: str
    onpromotion: int
    year: int
    month: int
    day: int
    day_of_week: int


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {
        "message": "Retail Demand Predictor API funcionando correctamente."
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
    }


@app.post("/predict")
def predict(data: PredictionInput):
    try:
        model = load_model()

        input_df = pd.DataFrame(
            [
                {
                    "store_nbr": data.store_nbr,
                    "family": data.family,
                    "onpromotion": data.onpromotion,
                    "year": data.year,
                    "month": data.month,
                    "day": data.day,
                    "day_of_week": data.day_of_week,
                }
            ]
        )

        prediction = model.predict(input_df)

        return {
            "predicted_sales": round(float(prediction[0]), 2)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )