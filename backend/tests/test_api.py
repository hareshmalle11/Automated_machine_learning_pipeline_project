import os
import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

# Helper variables
project_id = None
dataset_id = None
preprocessed_dataset_id = None

def test_create_project():
    global project_id
    response = client.post(
        "/api/projects/",
        json={"name": "Integration Test Project", "description": "Auto-generated test workspace"}
    )
    assert response.status_code == 201
    data = response.json()
    assert data["name"] == "Integration Test Project"
    project_id = data["id"]

def test_dataset_upload():
    global dataset_id
    test_dir = os.path.dirname(__file__)
    csv_filepath = os.path.join(test_dir, "sample.csv")
    
    with open(csv_filepath, "rb") as f:
        response = client.post(
            "/api/datasets/upload",
            data={"project_id": project_id},
            files={"file": ("sample.csv", f, "text/csv")}
        )
    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "sample.csv"
    assert data["health_score"] is not None
    dataset_id = data["id"]

def test_dataset_preview():
    response = client.get(
        f"/api/datasets/{dataset_id}/preview"
    )
    assert response.status_code == 200
    data = response.json()
    assert "columns" in data
    assert "data" in data
    assert len(data["data"]) > 0

def test_run_preprocessing():
    global preprocessed_dataset_id
    response = client.post(
        "/api/preprocess/run",
        json={
            "dataset_id": dataset_id,
            "null_method": "Fill with Mean",
            "encoding_method": "One-Hot Encoding",
            "scaling_method": "Standard",
            "target_column": "label"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "preprocessed_" in data["filename"]
    preprocessed_dataset_id = data["id"]
