"""
Entraînement du modèle de prédiction de prix immobilier.

Pipeline : préprocessing (encodage des catégorielles, normalisation)
+ RandomForestRegressor, avec évaluation (R², MAE, RMSE) et sauvegarde
du modèle + des métadonnées utiles au backend (métriques, importance
des variables, statistiques par ville pour comparaison).
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "real_estate_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "ml")

NUMERIC_FEATURES = [
    "surface_m2", "nb_pieces", "nb_chambres", "etage",
    "ascenseur", "balcon_terrasse", "parking",
    "annee_construction", "distance_centre_km",
]
CATEGORICAL_FEATURES = ["ville", "classe_energie"]
TARGET = "prix_eur"


def build_pipeline():
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def get_feature_names(pipeline):
    preprocessor = pipeline.named_steps["preprocessor"]
    cat_names = list(preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    return NUMERIC_FEATURES + cat_names


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mape = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100)

    print(f"R²    : {r2:.4f}")
    print(f"MAE   : {mae:,.0f} €")
    print(f"RMSE  : {rmse:,.0f} €")
    print(f"MAPE  : {mape:.2f} %")

    # Importance des variables
    feature_names = get_feature_names(pipeline)
    importances = pipeline.named_steps["model"].feature_importances_
    feature_importance = sorted(
        [{"feature": f, "importance": float(i)} for f, i in zip(feature_names, importances)],
        key=lambda d: d["importance"], reverse=True,
    )

    # Statistiques par ville (pour comparaison marché côté frontend)
    stats_villes = (
        df.assign(prix_m2=df["prix_eur"] / df["surface_m2"])
        .groupby("ville")["prix_m2"].mean().round(0).to_dict()
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "model.joblib"))

    metadata = {
        "metrics": {"r2": round(r2, 4), "mae_eur": round(mae, 0), "rmse_eur": round(rmse, 0), "mape_pct": round(mape, 2)},
        "feature_importance": feature_importance,
        "prix_m2_moyen_par_ville": stats_villes,
        "villes_disponibles": sorted(df["ville"].unique().tolist()),
        "classes_energie": ["A", "B", "C", "D", "E", "F", "G"],
        "n_samples_train": len(X_train),
        "n_samples_test": len(X_test),
        "model_type": "RandomForestRegressor",
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nModèle sauvegardé dans {MODEL_DIR}/model.joblib")
    print(f"Métadonnées sauvegardées dans {MODEL_DIR}/metadata.json")


if __name__ == "__main__":
    main()
