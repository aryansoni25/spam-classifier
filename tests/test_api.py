import pytest

from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


def test_root(client):

    response = client.get("/")

    assert response.status_code == 200


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["model_loaded"] is True


def test_spam_prediction(client):

    response = client.post(
        "/predict",
        json={
            "text": "Congratulations! Claim your free reward now!"
        }
    )

    assert response.status_code == 200

    assert response.json()["prediction"] in [
        "spam",
        "not_spam"
    ]


def test_empty_message(client):

    response = client.post(
        "/predict",
        json={
            "text": ""
        }
    )

    assert response.status_code == 422


def test_batch_prediction(client):

    response = client.post(
        "/predict/batch",
        json={
            "texts": [
                "Hello, how are you?",
                "Claim your free reward!"
            ]
        }
    )

    assert response.status_code == 200

    assert len(
        response.json()["predictions"]
    ) == 2
