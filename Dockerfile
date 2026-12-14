# Image de base Python
FROM python:3.12-slim

# Configuration de l'environnement Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Répertoire de travail dans le conteneur
WORKDIR /app

# Installation des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie de l'application Flask
COPY src/app.py ./src/app.py

# Copie du modèle entraîné
COPY models/elasticnet_model.joblib ./models/elasticnet_model.joblib

# Port de l'application
EXPOSE 5000

# Démarrage de Flask
CMD ["python", "-m", "flask", "--app", "src/app.py", "run", "--host=0.0.0.0", "--port=5000"]