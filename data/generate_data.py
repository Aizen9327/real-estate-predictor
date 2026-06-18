"""
Génération d'un jeu de données immobilier synthétique mais réaliste,
basé sur des prix moyens au m² observés sur le marché français.

But pédagogique/portfolio : permet de disposer d'un dataset propre,
avec des relations non triviales entre variables (idéal pour démontrer
un pipeline ML complet), sans dépendre d'un téléchargement externe.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_SAMPLES = 4000
ANNEE_REFERENCE = 2026

# Prix moyen au m² par ville (ordre de grandeur réaliste 2025-2026)
VILLES = {
    "Paris": 10200,
    "Lyon": 5100,
    "Bordeaux": 4700,
    "Nantes": 4000,
    "Toulouse": 3650,
    "Lille": 3200,
    "Strasbourg": 3400,
    "Marseille": 3300,
}
POIDS_VILLES = [0.16, 0.14, 0.12, 0.12, 0.12, 0.11, 0.11, 0.12]

CLASSES_ENERGIE = ["A", "B", "C", "D", "E", "F", "G"]
PROBA_ENERGIE = [0.04, 0.10, 0.20, 0.26, 0.20, 0.13, 0.07]
MALUS_ENERGIE = {"A": 1.06, "B": 1.03, "C": 1.00, "D": 0.97, "E": 0.92, "F": 0.87, "G": 0.81}


def generer_dataset(n=N_SAMPLES):
    rows = []
    villes = list(VILLES.keys())

    for _ in range(n):
        ville = np.random.choice(villes, p=POIDS_VILLES)
        prix_m2_base = VILLES[ville]

        surface = float(np.clip(np.random.normal(62, 28), 16, 240))
        nb_pieces = max(1, round(surface / 23 + np.random.normal(0, 0.6)))
        nb_chambres = max(0, nb_pieces - 1) if nb_pieces > 1 else 0
        etage = int(np.random.randint(0, 13))
        ascenseur = int(np.random.rand() < (0.85 if etage >= 3 else 0.25))
        balcon_terrasse = int(np.random.rand() < 0.52)
        parking = int(np.random.rand() < 0.45)
        annee_construction = int(np.random.randint(1900, ANNEE_REFERENCE))
        distance_centre_km = float(np.clip(np.random.exponential(3.3), 0.1, 22))
        classe_energie = np.random.choice(CLASSES_ENERGIE, p=PROBA_ENERGIE)

        age_bien = ANNEE_REFERENCE - annee_construction
        facteur_age = 1.18 if age_bien < 5 else (1.06 if age_bien < 20 else (0.97 if age_bien < 50 else 0.90))
        facteur_distance = float(np.exp(-distance_centre_km / 14))
        facteur_etage = 1 + (0.012 * etage if ascenseur else -0.006 * etage)
        facteur_energie = MALUS_ENERGIE[classe_energie]
        facteur_confort = 1 + 0.035 * balcon_terrasse + 0.05 * parking

        prix_m2_final = prix_m2_base * facteur_age * facteur_distance * facteur_etage * facteur_energie * facteur_confort
        bruit = np.random.normal(1.0, 0.06)
        prix_total = surface * prix_m2_final * bruit

        rows.append({
            "ville": ville,
            "surface_m2": round(surface, 1),
            "nb_pieces": int(nb_pieces),
            "nb_chambres": int(nb_chambres),
            "etage": etage,
            "ascenseur": ascenseur,
            "balcon_terrasse": balcon_terrasse,
            "parking": parking,
            "annee_construction": annee_construction,
            "distance_centre_km": round(distance_centre_km, 2),
            "classe_energie": classe_energie,
            "prix_eur": round(prix_total, -2),  # arrondi à la centaine
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generer_dataset()
    out_dir = os.path.dirname(__file__)
    out_path = os.path.join(out_dir, "real_estate_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Dataset généré : {len(df)} lignes -> {out_path}")
    print(df.describe(include="all").T)
