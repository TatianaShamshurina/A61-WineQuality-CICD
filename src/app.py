from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import os

from flask import Flask, request, jsonify

# Initialisation de l'application Flask
app = Flask(__name__)

# Configuration du chemin vers le modèle
base_dir = Path(__file__).resolve().parent.parent
model_path = base_dir / "models" / "elasticnet_model.joblib"

# Chargement du modèle entraîné
model = joblib.load(model_path)

# Liste des caractéristiques utilisées par le modèle
features = list(model.feature_names_in_)


# Page d'accueil de l'API
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "application": "A61 Wine Quality Prediction",
        "model": "ElasticNet",
        "status": "active",
        "features": features
    })


# Vérification de l'état de l'application
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": True
    })


# Prédiction de la qualité du vin
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    # Vérification du format des données
    if not isinstance(data, dict):
        return jsonify({
            "error": "Format JSON invalide"
        }), 400

    # Vérification des caractéristiques obligatoires
    missing = [
        feature for feature in features
        if feature not in data
    ]

    if missing:
        return jsonify({
            "error": "Caracteristiques manquantes",
            "missing_features": missing
        }), 400

    try:
        # Préparation des données dans le bon ordre
        values = [
            float(data[feature])
            for feature in features
        ]

        if not np.isfinite(values).all():
            raise ValueError("Valeurs non finies")

        input_data = pd.DataFrame(
            [values],
            columns=features
        )

    except (ValueError, TypeError, OverflowError):
        return jsonify({
            "error": "Valeurs numeriques invalides"
        }), 400

    # Prédiction avec le modèle ElasticNet
    prediction = model.predict(input_data)[0]

    # Collecte des données reçues en production
    if os.getenv("ENABLE_PRODUCTION_LOGGING") == "1":

        production_dir = base_dir / "production_logs"
        production_dir.mkdir(parents=True, exist_ok=True)

        production_file = production_dir / "production_live.csv"

        input_data.to_csv(
            production_file,
            mode="a",
            header=not production_file.exists(),
            index=False
        )

    # Retour du résultat au format JSON
    return jsonify({
        "model": "ElasticNet",
        "predicted_quality": round(float(prediction), 4)
    })


# Démarrage de l'application
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )