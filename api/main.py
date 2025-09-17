from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

# Charger le modèle sauvegardé
artifact = joblib.load("models/model.pkl")

# Vérifie si tu as sauvegardé un dict { "model": ..., "scaler": ... }
if isinstance(artifact, dict):
    model = artifact["model"]
    scaler = artifact.get("scaler", None)
else:
    model = artifact
    scaler = None

# Définir la structure des données attendues
class Features(BaseModel):
    feature1: float
    feature2: float
    feature3: float
    feature4: float
    feature5: float
    feature6: float
    feature7: float
    feature8: float
    feature9: float
    feature10: float
    feature11: float
    feature12: float
    feature13: float
    feature14: float
    feature15: float
    feature16: float
    feature17: float
    feature18: float
    feature19: float
    feature20: float
    feature21: float
    feature22: float
    feature23: float
    feature24: float
    feature25: float
    feature26: float

# Créer l'app FastAPI
app = FastAPI(title="Fraud Detection API")

@app.get("/")
def home():
    return {"message": "Bienvenue sur l'API de détection de fraude !"}

@app.post("/predict")
def predict(data: Features):
    try:
        # Convertir en DataFrame
        df = pd.DataFrame([data.dict()])

        # Vérification du nombre de colonnes
        if df.shape[1] != 26:
            raise HTTPException(status_code=400, detail=f"Le modèle attend 26 features, reçu {df.shape[1]}")

        # Transformation si scaler existe
        df_scaled = scaler.transform(df) if scaler else df

        # Prédiction
        prediction = model.predict(df_scaled)[0]
        return {"prediction": int(prediction)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
