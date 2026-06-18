---
title: Real Estate Predictor API
emoji: 🏠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# API de prédiction de prix immobilier

Backend FastAPI exposant un modèle scikit-learn (RandomForestRegressor)
entraîné pour estimer le prix d'un bien immobilier à partir de ses
caractéristiques (ville, surface, étage, DPE, etc.).

Cette API est conçue pour être consommée par une interface Streamlit
hébergée séparément (voir le frontend du projet).

## Endpoints

- `GET /health` — vérifie que le modèle est chargé
- `GET /model-info` — métriques du modèle et importance des variables
- `POST /predict` — prédit le prix d'un bien

Documentation interactive disponible sur `/docs`.

## Projet complet

Ce backend fait partie d'un projet end-to-end IA (ML + FastAPI + Streamlit).
Le code source complet, incluant les scripts d'entraînement et le frontend,
est disponible sur le dépôt GitHub du projet.
