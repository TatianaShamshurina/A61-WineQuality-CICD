from pathlib import Path
import argparse

import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset


# Configuration des répertoires
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "data"
reports_dir = base_dir / "reports"
production_dir = base_dir / "production_logs"

reports_dir.mkdir(parents=True, exist_ok=True)

# Sélection du mode de monitoring
parser = argparse.ArgumentParser(
    description="Monitoring des données avec Evidently"
)

parser.add_argument(
    "--mode",
    choices=["simulation", "live"],
    default="simulation"
)

args = parser.parse_args()

# Sélection des données de production
if args.mode == "live":
    current_file = production_dir / "production_live.csv"
    report_path = reports_dir / "data_drift_live_report.html"
else:
    current_file = data_dir / "production.csv"
    report_path = reports_dir / "data_drift_report.html"

# Vérification de la disponibilité des données
if not current_file.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {current_file}"
    )

# Chargement des données
df_reference_data = pd.read_csv(
    data_dir / "training.csv"
)

df_current_data = pd.read_csv(current_file)

# Affichage des informations
print("Mode de monitoring :", args.mode)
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
result.save_html(str(report_path))

print("Rapport Evidently genere avec succes")
print("Rapport sauvegarde :", report_path)