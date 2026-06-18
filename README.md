# 🏠 Estimateur de Prix Immobilier — Projet IA end-to-end

Application complète de prédiction de prix immobilier, du traitement des
données jusqu'à une interface web interactive, en passant par une API
de production. Projet conçu pour démontrer une compréhension de bout en
bout du cycle de vie d'un produit de Machine Learning.

## 🎯 Objectif

Estimer le prix d'un bien immobilier à partir de ses caractéristiques
(ville, surface, étage, performance énergétique, etc.) grâce à un modèle
de régression entraîné avec scikit-learn, exposé via une API FastAPI et
consommé par une interface Streamlit.

## 🧱 Architecture

```
┌─────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│   Données        │      │   Modèle ML       │      │   Backend API     │
│  (CSV structuré) │ ───► │  (scikit-learn)    │ ───► │   (FastAPI)        │
│                  │      │  RandomForest      │      │  /predict          │
└─────────────────┘      └──────────────────┘      │  /model-info       │
                                                      └─────────┬────────┘
                                                                │ HTTP
                                                      ┌─────────▼────────┐
                                                      │    Frontend       │
                                                      │   (Streamlit)      │
                                                      │  Interface web      │
                                                      └──────────────────┘
```

## 🛠️ Stack technique

| Composant      | Technologie                              |
|----------------|-------------------------------------------|
| Données        | pandas, numpy                              |
| Machine Learning | scikit-learn (Pipeline, ColumnTransformer, RandomForestRegressor) |
| Backend        | FastAPI, Pydantic, Uvicorn                 |
| Frontend       | Streamlit, Plotly                          |
| Déploiement    | Docker, docker-compose                     |

## 📁 Structure du projet

```
real-estate-predictor/
├── data/
│   ├── generate_data.py       # génération du dataset
│   └── real_estate_data.csv   # dataset (4000 lignes)
├── ml/
│   ├── train_model.py         # entraînement + évaluation du modèle
│   ├── model.joblib           # modèle entraîné (pipeline complet)
│   └── metadata.json          # métriques, importance des variables
├── backend/
│   ├── main.py                # API FastAPI (usage local / Docker compose)
│   └── Dockerfile
├── frontend/
│   ├── app.py                 # interface Streamlit
│   └── Dockerfile
├── deploy/
│   └── huggingface-backend/   # package autonome prêt pour Hugging Face Spaces
├── docker-compose.yml
├── requirements.txt
├── DEPLOIEMENT.md             # guide de déploiement pas à pas
└── README.md
```

## 🚀 Lancer le projet en local

### Option A — sans Docker

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. (Re)générer les données et entraîner le modèle (déjà fait, optionnel)
python data/generate_data.py
python ml/train_model.py

# 3. Lancer le backend (terminal 1)
uvicorn backend.main:app --reload --port 8000

# 4. Lancer le frontend (terminal 2)
streamlit run frontend/app.py
```

L'interface est accessible sur `http://localhost:8501`, l'API sur
`http://localhost:8000` (documentation interactive sur `/docs`).

### Option B — avec Docker

```bash
docker-compose up --build
```

## 🤖 Le modèle de Machine Learning

- **Algorithme** : `RandomForestRegressor` (300 arbres), choisi pour sa
  robustesse sur des données tabulaires hétérogènes et sa capacité à
  fournir une importance des variables interprétable.
- **Preprocessing** : normalisation des variables numériques
  (`StandardScaler`), encodage one-hot des variables catégorielles
  (ville, classe énergétique), assemblés dans un `Pipeline` scikit-learn
  unique — garantissant qu'aucune fuite de données ne se produit entre
  l'entraînement et l'inférence.
- **Évaluation** (sur jeu de test, 20 % des données) :

  | Métrique | Valeur |
  |----------|--------|
  | R²       | 0.955  |
  | MAE      | ≈ 23 700 € |
  | RMSE     | ≈ 36 400 € |
  | MAPE     | ≈ 10.6 % |

> ⚠️ **Note sur les données** : le dataset utilisé ici est **synthétique**
> (généré par `data/generate_data.py`) mais construit pour reproduire des
> relations réalistes entre variables (prix au m² par ville, décote liée
> à la distance au centre, surcote pour les biens récents ou bien notés
> au DPE, etc.). Cela permet de démontrer la chaîne complète du projet
> sans dépendre d'un accès à un dataset externe propriétaire. Pour aller
> plus loin, ce pipeline est directement réutilisable avec un vrai jeu de
> données (ex. DVF — Demandes de Valeurs Foncières, en open data sur
> data.gouv.fr) en changeant simplement le fichier source.

## 🔌 Endpoints de l'API

| Méthode | Route          | Description                                  |
|---------|----------------|-----------------------------------------------|
| GET     | `/health`      | Vérifie que l'API et le modèle sont chargés   |
| GET     | `/model-info`  | Métriques, importance des variables, villes   |
| POST    | `/predict`     | Prédit le prix d'un bien à partir de ses caractéristiques |

## 🌐 Démo en ligne

Le projet peut être déployé gratuitement avec une architecture à deux
services : backend sur **Hugging Face Spaces** (Docker), frontend sur
**Streamlit Community Cloud**. Voir le guide détaillé : [`DEPLOIEMENT.md`](./DEPLOIEMENT.md).

Le dossier `deploy/huggingface-backend/` contient une version autonome
et prête à déployer du backend (modèle inclus).

## 🔭 Pistes d'amélioration

- Remplacer le dataset synthétique par des données réelles (DVF, API Notaires)
- Comparer plusieurs modèles (Gradient Boosting, XGBoost) avec une recherche d'hyperparamètres (`GridSearchCV`)
- Ajouter un suivi d'expérimentation (MLflow) et un pipeline de réentraînement automatisé
- Déployer l'API et le frontend sur un service cloud (Render, Railway, AWS)
- Ajouter des tests unitaires (pytest) sur le backend

## 👤 Auteur

Projet réalisé dans le cadre d'un portfolio personnel en data science / IA.
