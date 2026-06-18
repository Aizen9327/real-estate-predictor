# 🚀 Guide de déploiement — démo en ligne gratuite

Ce guide explique comment publier une démo accessible publiquement,
en utilisant deux plateformes gratuites :

- **Hugging Face Spaces** pour le backend FastAPI (Docker)
- **Streamlit Community Cloud** pour le frontend

Pourquoi deux plateformes séparées ? Streamlit Community Cloud ne sait
déployer qu'une seule application Streamlit — pas de second processus
API à côté. On héberge donc le backend ailleurs, et le frontend appelle
cette API via son URL publique.

## Prérequis

- Un compte GitHub
- Un compte Hugging Face (huggingface.co)
- Un compte Streamlit Community Cloud (share.streamlit.io, connecté via GitHub)
- `git` installé en local

## Étape 1 — Pousser le projet complet sur GitHub

```bash
cd real-estate-predictor
git init
git add .
git commit -m "Projet end-to-end IA : prédiction prix immobilier"
git branch -M main
git remote add origin https://github.com/<ton-pseudo>/real-estate-predictor.git
git push -u origin main
```

> Ce repo GitHub sera utilisé par Streamlit Community Cloud, et c'est
> aussi celui que tu mettras dans ton CV / portfolio.

## Étape 2 — Déployer le backend sur Hugging Face Spaces

1. Va sur https://huggingface.co/new-space
2. Choisis un nom (ex. `real-estate-predictor-api`)
3. **SDK : Docker**
4. Visibilité : Public
5. Une fois le Space créé, tu obtiens une URL git de type
   `https://huggingface.co/spaces/<ton-pseudo>/real-estate-predictor-api`

Pousse uniquement le contenu du dossier `deploy/huggingface-backend/`
(qui contient déjà le Dockerfile, le modèle entraîné et le code adapté) :

```bash
cd deploy/huggingface-backend
git init
git add .
git commit -m "Backend API"
git remote add space https://huggingface.co/spaces/<ton-pseudo>/real-estate-predictor-api
git push --force space main
```

> Hugging Face peut demander un token d'accès (Settings > Access Tokens)
> à utiliser comme mot de passe lors du push.

Le build prend 1 à 3 minutes. Une fois prêt, ton API est accessible sur :
`https://<ton-pseudo>-real-estate-predictor-api.hf.space`

Teste-la avec :
```bash
curl https://<ton-pseudo>-real-estate-predictor-api.hf.space/health
```

## Étape 3 — Déployer le frontend sur Streamlit Community Cloud

1. Va sur https://share.streamlit.io et connecte-toi avec GitHub
2. Clique sur **"Create app"** → **"Yup, I have an app"**
3. Sélectionne ton repo `real-estate-predictor`, branche `main`,
   fichier d'entrée : `frontend/app.py`
4. Avant de déployer, clique sur **"Advanced settings"** et ajoute ce secret :

```toml
API_URL = "https://<ton-pseudo>-real-estate-predictor-api.hf.space"
```

5. Clique sur **Deploy**

Ton application est en ligne sur une URL du type
`https://<ton-pseudo>-real-estate-predictor.streamlit.app`

## Étape 4 — Vérification

Ouvre l'URL Streamlit, renseigne les caractéristiques d'un bien, clique
sur "Estimer le prix". Si tout fonctionne, l'app interroge ton API
Hugging Face en temps réel.

## ⚠️ Points d'attention

- Les deux plateformes gratuites **mettent l'app en veille après une
  période d'inactivité**. Le premier visiteur après une pause peut
  attendre 20-60 secondes (cold start) — c'est normal, mentionne-le si
  besoin lors d'une démo live.
- Si tu modifies le code et veux republier : `git push` sur le bon
  remote (`origin` pour GitHub/Streamlit, `space` pour Hugging Face).
  Les deux plateformes redéploient automatiquement après un push.
- Le dossier `deploy/huggingface-backend/` est une copie autonome du
  backend (chemins de fichiers adaptés). Si tu modifies `backend/main.py`,
  reporte les changements équivalents dans `deploy/huggingface-backend/main.py`.
