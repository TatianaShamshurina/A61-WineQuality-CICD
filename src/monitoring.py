from pathlib import Path

import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset


# Configuration des répertoires
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"
reports_dir = base_dir / "reports"

# Création du répertoire des rapports
reports_dir.mkdir(parents=True, exist_ok=True)

# Chargement des données de référence
df_reference_data = pd.read_csv(
    data_dir / "training.csv"
)

# Chargement des données de production simulées
df_current_data = pd.read_csv(
    data_dir / "production.csv"
)

# Affichage des informations sur les données
print("Donnees de reference :", df_reference_data.shape)
print("Donnees de production :", df_current_data.shape)

# Création du rapport de Data Drift
report = Report(
    metrics=[DataDriftPreset()]
)

# Comparaison des distributions
result = report.run(
    reference_data=df_reference_data,
    current_data=df_current_data
)

# Sauvegarde du rapport HTML
report_path = reports_dir / "data_drift_report.html"

result.save_html(str(report_path))

print("Rapport Evidently genere avec succes")
print("Rapport sauvegarde :", report_path)