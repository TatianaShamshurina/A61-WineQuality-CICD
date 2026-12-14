from pathlib import Path
import json
import urllib.request

import pandas as pd


# Configuration des chemins
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"

# Adresse de l'API Production
api_url = "http://127.0.0.1:5002/predict"

# Chargement des données de production simulées
data = pd.read_csv(data_dir / "production.csv")

success = 0
errors = 0

# Envoi des observations vers l'API Production
for index, row in data.iterrows():

    payload = json.dumps(row.to_dict()).encode("utf-8")

    request = urllib.request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
            success += 1

    except Exception as error:
        errors += 1
        print(f"Erreur observation {index}: {error}")

# Résumé de la simulation
print("--------------------------------")
print("Nombre total de requetes :", len(data))
print("Requetes reussies :", success)
print("Erreurs :", errors)