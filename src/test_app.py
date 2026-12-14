from app import app
import math


# Initialisation du client de test Flask
client = app.test_client()


# Test 1 : vérification de la page d'accueil
response = client.get("/")

assert response.status_code == 200
assert response.get_json()["model"] == "ElasticNet"
assert len(response.get_json()["features"]) == 11

print("TEST 1 OK - Page d'accueil")


# Test 2 : vérification de l'état de l'application
response = client.get("/health")

assert response.status_code == 200
assert response.get_json()["status"] == "healthy"
assert response.get_json()["model_loaded"] is True

print("TEST 2 OK - Etat de l'application")


# Données valides pour le test de prédiction
valid_data = {
    "fixed acidity": 7.4,
    "volatile acidity": 0.7,
    "citric acid": 0,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11,
    "total sulfur dioxide": 34,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4
}


# Test 3 : prédiction avec des données valides
response = client.post("/predict", json=valid_data)

assert response.status_code == 200

result = response.get_json()

assert result["model"] == "ElasticNet"
assert isinstance(result["predicted_quality"], (int, float))
assert math.isfinite(result["predicted_quality"])

print("TEST 3 OK - Prediction valide")
print("Qualite predite :", result["predicted_quality"])


# Test 4 : données incomplètes
response = client.post(
    "/predict",
    json={"alcohol": 9.4}
)

assert response.status_code == 400
assert len(response.get_json()["missing_features"]) == 10

print("TEST 4 OK - Caracteristiques manquantes")


# Test 5 : valeur numérique invalide
invalid_data = valid_data.copy()
invalid_data["alcohol"] = "incorrect"

response = client.post("/predict", json=invalid_data)

assert response.status_code == 400

print("TEST 5 OK - Valeur numerique invalide")


# Test 6 : format JSON invalide
response = client.post(
    "/predict",
    data="incorrect",
    content_type="application/json"
)

assert response.status_code == 400

print("TEST 6 OK - Format JSON invalide")


# Résultat final des tests
print("--------------------------------")
print("Tous les tests sont reussis : 6/6")