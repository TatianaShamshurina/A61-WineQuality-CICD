from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Configuration des répertoires
base_dir = Path(__file__).resolve().parent.parent
data_path = base_dir / "data" / "winequality-red.csv"
models_dir = base_dir / "models"

models_dir.mkdir(parents=True, exist_ok=True)

# Configuration de MLflow
tracking_uri = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5055"
)

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("A61_WineQuality_CICD")

# Chargement des données versionnées avec DVC
data = pd.read_csv(data_path)

# Séparation des données
np.random.seed(40)
train, test = train_test_split(data, test_size=0.25)

X_train = train.drop(columns=["quality"])
y_train = train["quality"]

X_test = test.drop(columns=["quality"])
y_test = test["quality"]

# Configuration des hyperparamètres
alpha = 0.48
l1_ratio = 0.45

# Entraînement et suivi de l'expérience
with mlflow.start_run(run_name="ElasticNet_CICD") as run:

    model = ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prédictions
    predictions = model.predict(X_test)

    # Évaluation du modèle
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    # Enregistrement des paramètres
    mlflow.log_param("alpha", alpha)
    mlflow.log_param("l1_ratio", l1_ratio)
    mlflow.log_param("train_size", len(X_train))
    mlflow.log_param("test_size", len(X_test))

    # Enregistrement des métriques
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # Enregistrement de la version des données
    mlflow.log_artifact(str(base_dir / "data.dvc"))

    # Signature et enregistrement du modèle dans MLflow
    #signature = infer_signature(X_train, predictions=model.predict(X_train))
    signature = infer_signature(X_train, model.predict(X_train))

    mlflow.sklearn.log_model(
        sk_model=model,
        name="elasticnet_model",
        signature=signature,
        input_example=X_train.head(5)
    )

    # Sauvegarde du modèle pour Flask
    model_path = models_dir / "elasticnet_model.joblib"
    joblib.dump(model, model_path)

    # Affichage des résultats
    print("Entrainement termine avec succes")
    print(f"Alpha : {alpha}")
    print(f"L1 ratio : {l1_ratio}")
    print(f"RMSE : {rmse:.6f}")
    print(f"MAE : {mae:.6f}")
    print(f"R2 : {r2:.6f}")
    print(f"MLflow Run ID : {run.info.run_id}")
    print(f"Modele sauvegarde : {model_path}")