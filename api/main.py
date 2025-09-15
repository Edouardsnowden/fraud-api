from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd

# Charger le modèle sauvegardé
model = joblib.load("models/model.pkl")

# Créer l'app FastAPI
app = FastAPI(title="Fraud Detection API")

@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])

        # Vérification du nombre de colonnes
        if df.shape[1] != 26:
            raise HTTPException(status_code=400, detail=f"Le modèle attend 26 features, reçu {df.shape[1]}")

        # Transformation avec le scaler si nécessaire
        df_scaled = scaler.transform(df) if "scaler" in globals() else df

        prediction = model.predict(df_scaled)[0]
        return {"prediction": int(prediction)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



