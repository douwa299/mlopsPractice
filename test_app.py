from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health():
    r = client.get("/")
    assert r.status_code == 200


def test_predict_valid():
    r = client.post("/predict", json={"surface": 100, "bedrooms": 3, "location_score": 7})
    assert r.status_code == 200
    price = r.json()["predicted_price_mad"]
    assert 900_000 < price < 1_400_000   # sanity check around the expected ~1.16M


def test_predict_invalid():
    r = client.post("/predict", json={"surface": 100, "bedrooms": 50, "location_score": 7})
    assert r.status_code == 422