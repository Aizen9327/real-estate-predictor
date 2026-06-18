"""
Frontend Streamlit — Estimateur de prix immobilier.

Interface utilisateur connectée à l'API FastAPI (backend/main.py).
Design personnalisé via CSS injecté (cartes, dégradés, typographie).
"""

import os

import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Estimateur Immobilier IA",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# STYLE
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

#MainMenu, footer, header {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #134e4a 100%);
    border-radius: 20px;
    padding: 2.5rem 2.5rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
}
.hero h1 {
    color: #ffffff;
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
}
.hero p {
    color: #cbd5e1;
    font-size: 1.02rem;
    margin: 0;
}
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    color: #e2e8f0;
    border-radius: 999px;
    padding: 0.25rem 0.85rem;
    font-size: 0.78rem;
    margin-right: 0.4rem;
    margin-top: 0.9rem;
    font-weight: 600;
    border: 1px solid rgba(255,255,255,0.18);
}

.card {
    background: #ffffff;
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    box-shadow: 0 2px 16px rgba(15, 23, 42, 0.06);
    border: 1px solid #eef1f5;
    margin-bottom: 1.2rem;
}

.price-card {
    background: linear-gradient(135deg, #134e4a 0%, #0f766e 100%);
    border-radius: 18px;
    padding: 2rem 2.2rem;
    color: white;
    box-shadow: 0 8px 24px rgba(15, 118, 110, 0.28);
}
.price-card .label {
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.85;
    font-weight: 600;
}
.price-card .value {
    font-size: 2.6rem;
    font-weight: 800;
    margin: 0.2rem 0 0.3rem 0;
}
.price-card .sub {
    font-size: 0.92rem;
    opacity: 0.9;
}

.metric-box {
    background: #f8fafc;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    border: 1px solid #eef1f5;
    text-align: center;
}
.metric-box .num {
    font-size: 1.4rem;
    font-weight: 800;
    color: #0f172a;
}
.metric-box .lab {
    font-size: 0.78rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.6rem;
}

[data-testid="stSidebar"] {
    background: #0f172a;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0;
}
[data-testid="stSidebar"] .stButton button {
    background: linear-gradient(135deg, #0ea5a3, #14b8a6);
    color: white;
    border: none;
    font-weight: 700;
    border-radius: 10px;
    padding: 0.6rem 0;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🏠 Estimateur de Prix Immobilier</h1>
    <p>Estimation basée sur un modèle de Machine Learning (Random Forest) entraîné sur des données du marché français.</p>
    <span class="badge">scikit-learn</span>
    <span class="badge">FastAPI</span>
    <span class="badge">Streamlit</span>
</div>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def get_model_info():
    try:
        r = requests.get(f"{API_URL}/model-info", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return None


model_info = get_model_info()

if model_info is None:
    st.error(
        "⚠️ Impossible de contacter l'API backend. Vérifiez qu'elle est lancée "
        f"({API_URL}) avec : `uvicorn backend.main:app --reload`."
    )
    st.stop()

villes_disponibles = model_info["villes_disponibles"]
classes_energie = model_info["classes_energie"]

# ----------------------------------------------------------------------------
# SIDEBAR — FORMULAIRE
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📋 Caractéristiques du bien")

    ville = st.selectbox("Ville", villes_disponibles)
    surface = st.slider("Surface (m²)", 15, 250, 65)
    nb_pieces = st.number_input("Nombre de pièces", 1, 12, 3)
    nb_chambres = st.number_input("Nombre de chambres", 0, 10, 2)
    etage = st.slider("Étage", 0, 20, 3)
    ascenseur = st.checkbox("Ascenseur", value=True)
    balcon = st.checkbox("Balcon / Terrasse", value=True)
    parking = st.checkbox("Parking / Garage", value=False)
    annee_construction = st.slider("Année de construction", 1850, 2026, 1995)
    distance_centre = st.slider("Distance au centre-ville (km)", 0.0, 25.0, 2.5, step=0.1)
    classe_energie = st.select_slider("Classe énergie (DPE)", classes_energie, value="C")

    st.markdown("<br>", unsafe_allow_html=True)
    submit = st.button("💰 Estimer le prix")

# ----------------------------------------------------------------------------
# CORPS PRINCIPAL
# ----------------------------------------------------------------------------
tab_estimation, tab_modele = st.tabs(["📊 Estimation", "🧠 À propos du modèle"])

with tab_estimation:
    if submit:
        payload = {
            "ville": ville,
            "surface_m2": surface,
            "nb_pieces": int(nb_pieces),
            "nb_chambres": int(nb_chambres),
            "etage": etage,
            "ascenseur": ascenseur,
            "balcon_terrasse": balcon,
            "parking": parking,
            "annee_construction": annee_construction,
            "distance_centre_km": distance_centre,
            "classe_energie": classe_energie,
        }
        try:
            with st.spinner("Calcul de l'estimation..."):
                r = requests.post(f"{API_URL}/predict", json=payload, timeout=8)
                r.raise_for_status()
                result = r.json()
        except requests.exceptions.RequestException as e:
            st.error(f"Erreur lors de l'appel à l'API : {e}")
            st.stop()

        col1, col2 = st.columns([1.1, 1])

        with col1:
            st.markdown(f"""
            <div class="price-card">
                <div class="label">Prix estimé</div>
                <div class="value">{result['prix_estime_eur']:,.0f} €</div>
                <div class="sub">soit {result['prix_m2_estime_eur']:,.0f} € / m²</div>
            </div>
            """.replace(",", " "), unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="num">{result['intervalle_confiance_eur']['min']:,.0f} €</div>
                    <div class="lab">Borne basse</div>
                </div>
                """.replace(",", " "), unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="num">{result['intervalle_confiance_eur']['max']:,.0f} €</div>
                    <div class="lab">Borne haute</div>
                </div>
                """.replace(",", " "), unsafe_allow_html=True)
            with c3:
                ecart = result["ecart_vs_marche_pct"]
                signe = "+" if ecart >= 0 else ""
                st.markdown(f"""
                <div class="metric-box">
                    <div class="num">{signe}{ecart:.1f}%</div>
                    <div class="lab">Vs marché local</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["prix_m2_estime_eur"],
                number={"suffix": " €/m²", "font": {"size": 28}},
                gauge={
                    "axis": {"range": [0, max(12000, result["prix_m2_estime_eur"] * 1.3)]},
                    "bar": {"color": "#0f766e"},
                    "steps": [
                        {"range": [0, result["prix_m2_moyen_ville_eur"]], "color": "#d1fae5"},
                        {"range": [result["prix_m2_moyen_ville_eur"], max(12000, result["prix_m2_estime_eur"] * 1.3)], "color": "#f1f5f9"},
                    ],
                    "threshold": {
                        "line": {"color": "#0f172a", "width": 3},
                        "value": result["prix_m2_moyen_ville_eur"],
                    },
                },
                title={"text": f"Prix/m² estimé vs moyenne {ville}", "font": {"size": 14}},
            ))
            fig.update_layout(height=260, margin=dict(t=50, b=10, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("<div class='section-title'>📈 Importance des variables dans la prédiction</div>", unsafe_allow_html=True)
        fi = model_info["feature_importance"][:8]
        fig_fi = go.Figure(go.Bar(
            x=[f["importance"] for f in fi][::-1],
            y=[f["feature"] for f in fi][::-1],
            orientation="h",
            marker_color="#14b8a6",
        ))
        fig_fi.update_layout(height=320, margin=dict(t=10, b=10, l=10, r=10), xaxis_title="Importance relative")
        st.plotly_chart(fig_fi, use_container_width=True)

    else:
        st.info("👈 Renseignez les caractéristiques du bien dans le panneau latéral, puis cliquez sur **Estimer le prix**.")

with tab_modele:
    st.markdown("<div class='section-title'>Performance du modèle (jeu de test)</div>", unsafe_allow_html=True)
    metrics = model_info["metrics"]
    cols = st.columns(4)
    labels = [("r2", "Score R²"), ("mae_eur", "Erreur moy. (MAE)"), ("rmse_eur", "RMSE"), ("mape_pct", "Erreur % (MAPE)")]
    for col, (key, label) in zip(cols, labels):
        val = metrics[key]
        display = f"{val:.3f}" if key == "r2" else (f"{val:,.0f} €".replace(",", " ") if "eur" in key else f"{val:.1f} %")
        col.markdown(f"""
        <div class="metric-box">
            <div class="num">{display}</div>
            <div class="lab">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Architecture du projet</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
    <b>1. Données</b> — Dataset structuré (ville, surface, étage, DPE, etc.) généré pour refléter
    des dynamiques réalistes du marché immobilier français.<br><br>
    <b>2. Machine Learning</b> — Pipeline scikit-learn (encodage + normalisation + RandomForestRegressor),
    entraîné et évalué avec une séparation train/test.<br><br>
    <b>3. Backend</b> — API REST FastAPI exposant le modèle (<code>/predict</code>, <code>/model-info</code>),
    validation des entrées avec Pydantic.<br><br>
    <b>4. Frontend</b> — Interface Streamlit consommant l'API, avec visualisations interactives (Plotly).
    </div>
    """, unsafe_allow_html=True)

    st.caption(f"Modèle : {model_info['model_type']} · Entraîné sur {model_info['n_samples_train']} exemples · Testé sur {model_info['n_samples_test']} exemples")

st.markdown("<br><hr style='border-color:#eef1f5'>", unsafe_allow_html=True)
st.caption("Projet réalisé dans le cadre d'un portfolio data science / IA — stack : Python · scikit-learn · FastAPI · Streamlit · Plotly")
