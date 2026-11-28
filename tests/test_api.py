from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def valid_payload():
    return {
        "pm25_today": 120,
        "wind_kmph": 12,
        "humidity_pct": 65,
        "temp_c": 28,
        "traffic_index": 70,
        "stubble_fires": 2,
        "day_type": "weekday",
        "station_zone": "Residential",
    }


def test_health_returns_ok():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_pm25_today_above_550_returns_422():
    payload = valid_payload()
    payload["pm25_today"] = 551

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_temp_c_below_2_5_returns_422():
    payload = valid_payload()
    payload["temp_c"] = 2

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_valid_prediction_returns_prediction():
    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert "prediction" in response.json()
    assert isinstance(response.json()["prediction"], (int, float))


def test_unexpected_field_returns_422():
    payload = valid_payload()
    payload["extra_field"] = "not_allowed"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
