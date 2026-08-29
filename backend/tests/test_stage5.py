import pytest
import io
import os
import json
import numpy as np
import cv2
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db.database import init_db

@pytest.fixture(scope="module", autouse=True)
def setup_test_environment():
    init_db()

@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True
    assert "classical_model" in data["details"]
    assert "cnn_defect_model" in data["details"]

def test_analyze_valid_image(client):
    # Create simple in-memory valid JPEG
    img = np.random.randint(50, 200, (100, 100, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", img)
    
    files = {"file": ("test_upload.jpg", encoded.tobytes(), "image/jpeg")}
    response = client.post("/api/analyze", files=files)
    
    assert response.status_code == 201
    data = response.json()
    assert "id" in data
    assert data["filename"] == "test_upload.jpg"
    assert 0 <= data["quality_score"] <= 100
    assert data["quality_label"] in ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
    assert isinstance(data["issues"], list)
    assert "sharpness" in data["image_stats"]
    assert "top_contributing_features" in data["explanation"]
    assert "created_at" in data

    # Test retrieval of this specific analysis by ID
    analysis_id = data["id"]
    get_res = client.get(f"/api/analyses/{analysis_id}")
    assert get_res.status_code == 200
    get_data = get_res.json()
    assert get_data["id"] == analysis_id
    assert get_data["filename"] == "test_upload.jpg"

def test_list_analyses_pagination(client):
    response = client.get("/api/analyses?page=1&page_size=5")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "page" in data
    assert "items" in data
    assert len(data["items"]) >= 1

def test_analyze_invalid_content_type(client):
    files = {"file": ("test.txt", b"plain text content", "text/plain")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 415

def test_analyze_corrupted_empty_file(client):
    files = {"file": ("corrupt.jpg", b"", "image/jpeg")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 422

def test_get_nonexistent_analysis(client):
    response = client.get("/api/analyses/nonexistent-uuid-12345")
    assert response.status_code == 404
