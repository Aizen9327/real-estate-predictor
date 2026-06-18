"""
Backend FastAPI pour l'application de prédiction de prix immobilier.

Endpoints :
- GET  /health        -> vérification que l'API et le modèle sont chargés
- GET  /model-info    -> métriques du modèle, importance des variables, villes dispo
- POST /predict       -> prédiction du prix pour un bien donné
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "ml", "model.joblib")
METADATA_PATH = os.path.join(BASE_DIR, "ml", "metadata.json")

app = FastAPI(
    title="API de prédiction de prix immobilier",
    description="Projet end-to-end IA : sklearn + FastAPI + Streamlit",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_metadata = None


def load_artifacts():
    global _model, _metadata
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Modèle introuvable. Lancez d'abord `python ml/train_model.py`."
            )
        _model = joblib.load(MODEL_PATH)
    if _metadata is None:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)
    return _model, _metadata


class BienImmobilier(BaseModel):
    ville: str = Field(..., examples=["Paris"])
    surface_m2: float = Field(..., gt=8, lt=500, examples=[65])
    nb_pieces: int = Field(..., ge=1, le=15, examples=[3])
    nb_chambres: int = Field(..., ge=0, le=14, examples=[2])
    etage: int = Field(..., ge=0, le=40, examples=[4])
    ascenseur: bool = Field(..., examples=[True])
    balcon_terrasse: bool = Field(..., examples=[True])
    parking: bool = Field(..., examples=[False])
    annee_construction: int = Field(..., ge=1850, le=2026, examples=[1995])
    distance_centre_km: float = Field(..., ge=0, le=60, examples=[2.5])
    classe_energie: str = Field(..., examples=["C"])


class PredictionResponse(BaseModel):
    prix_estime_eur: float
    prix_m2_estime_eur: float
    intervalle_confiance_eur: dict
    prix_m2_moyen_ville_eur: float
    ecart_vs_marche_pct: float


@app.on_event("startup")
def startup_event():
    load_artifacts()


@app.get("/health")
def health():
    model_ok = os.path.exists(MODEL_PATH)
    return {"status": "ok" if model_ok else "model_missing", "model_loaded": model_ok}


@app.get("/model-info")
def model_info():
    _, metadata = load_artifacts()
    return metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(bien: BienImmobilier):
    model, metadata = load_artifacts()

    if bien.ville not in metadata["villes_disponibles"]:
        raise HTTPException(
            status_code=400,
            detail=f"Ville inconnue. Choisissez parmi : {metadata['villes_disponibles']}",
        )
    if bien.classe_energie not in metadata["classes_energie"]:
        raise HTTPException(status_code=400, detail="Classe énergie invalide (A à G).")

    input_df = pd.DataFrame([{
        "surface_m2": bien.surface_m2,
        "nb_pieces": bien.nb_pieces,
        "nb_chambres": bien.nb_chambres,
        "etage": bien.etage,
        "ascenseur": int(bien.ascenseur),
        "balcon_terrasse": int(bien.balcon_terrasse),
        "parking": int(bien.parking),
        "annee_construction": bien.annee_construction,
        "distance_centre_km": bien.distance_centre_km,
        "ville": bien.ville,
        "classe_energie": bien.classe_energie,
    }])

    prix_pred = float(model.predict(input_df)[0])

    # Intervalle de confiance approximatif basé sur la dispersion des arbres
    forest = model.named_steps["model"]
    preprocessor = model.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(input_df)
    arbres_preds = np.array([tree.predict(X_transformed)[0] for tree in forest.estimators_])
    borne_basse = float(np.percentile(arbres_preds, 10))
    borne_haute = float(np.percentile(arbres_preds, 90))

    prix_m2_estime = prix_pred / bien.surface_m2
    prix_m2_marche = metadata["prix_m2_moyen_par_ville"].get(bien.ville, prix_m2_estime)
    ecart_pct = ((prix_m2_estime - prix_m2_marche) / prix_m2_marche) * 100

    return PredictionResponse(
        prix_estime_eur=round(prix_pred, -2),
        prix_m2_estime_eur=round(prix_m2_estime, 0),
        intervalle_confiance_eur={"min": round(borne_basse, -2), "max": round(borne_haute, -2)},
        prix_m2_moyen_ville_eur=round(prix_m2_marche, 0),
        ecart_vs_marche_pct=round(ecart_pct, 1),
    )
