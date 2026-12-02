"""API REST FastAPI exposant la fonction predict() du modèle de churn."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

from model_pipeline import load_model

MODEL_PATH = "classifier.joblib"

# Ordre exact des colonnes utilisé à l'entraînement
FEATURES = [
    "CreditScore", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]

app = FastAPI(title="Churn Prediction API")

# Chargement du modèle une seule fois, au démarrage
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Erreur de chargement du modèle : {e}")


class ChurnFeatures(BaseModel):
    CreditScore: int = Field(..., example=619)
    Gender: str = Field(..., example="Female", description="Female ou Male")
    Age: int = Field(..., example=42)
    Tenure: int = Field(..., example=2)
    Balance: float = Field(..., example=0.0)
    NumOfProducts: int = Field(..., example=1)
    HasCrCard: int = Field(..., example=1)
    IsActiveMember: int = Field(..., example=1)
    EstimatedSalary: float = Field(..., example=101348.88)


@app.get("/")
def root():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: ChurnFeatures):
    """Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features (ChurnFeatures): caractéristiques du client.

    Returns:
        dict: la prédiction du modèle (1 = churn, 0 = reste).

    Raises:
        HTTPException: si une erreur survient pendant la prédiction.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")

    data = features.model_dump() if hasattr(features, "model_dump") else features.dict()

    # Même encodage que prepare_data : Female=0, Male=1
    gender = data["Gender"].strip().capitalize()
    if gender not in ("Female", "Male"):
        raise HTTPException(status_code=400, detail="Gender doit être 'Female' ou 'Male'")
    data["Gender"] = 0 if gender == "Female" else 1

    try:
        df = pd.DataFrame([data])[FEATURES]
        prediction = model.predict(df)
        result = int(prediction[0])
        if result == 1:
            message = "Le client risque de quitter la banque (churn)"
        else:
            message = "Le client va rester dans la banque"
        return {"prediction": result, "message": message}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")
