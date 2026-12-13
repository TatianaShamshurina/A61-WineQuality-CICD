
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Reproductibilité
np.random.seed(40)

# 2. Configuration des répertoires
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"

data_dir.mkdir(parents=True, exist_ok=True)

# 3. Chargement du jeu de données Wine Quality
csv_url = (
    "https://archive.ics.uci.edu/"
    "ml/machine-learning-databases/"
    "wine-quality/winequality-red.csv"
)

data = pd.read_csv(csv_url, sep=";")

# 4. Enregistrement du jeu de données complet
data.to_csv(
    data_dir / "winequality-red.csv",
    index=False
)

# 5. Séparation des données : 75 % / 25 %
train, test = train_test_split(data)

# 6. Préparation des données de référence
reference_data = train.drop(columns=["quality"]).copy()

# 7. Simulation des données de production
production_data = test.drop(columns=["quality"]).copy()

# Simulation du Data Drift
production_data["alcohol"] *= 1.15
production_data["volatile acidity"] *= 1.20

# 8. Enregistrement des données de monitoring
reference_data.to_csv(
    data_dir / "training.csv",
    index=False
)

production_data.to_csv(
    data_dir / "production.csv",
    index=False
)

# 9. Vérification des résultats
print("Nombre total d'observations :", len(data))
print("Jeu de données complet :", data.shape)
print("Données de référence :", reference_data.shape)
print("Données de production :", production_data.shape)
print("Répertoire des données :", data_dir)
print("Les trois fichiers CSV ont été créés avec succès.")
