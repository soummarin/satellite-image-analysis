"""The classifier that ships with the repository, on real EuroSAT test patches.

Kept apart from test_api.py, whose fixtures redirect the model folder. Nothing here may skip: a
fresh clone has to be able to predict.
"""

import pytest
from app.main import app
from fastapi.testclient import TestClient


def test_real_classifier_on_real_patches(tmp_path, monkeypatch):
    monkeypatch.setenv("TERRASCOPE_PREDICTIONS", str(tmp_path))
    client = TestClient(app)
    status = next(s for s in client.get("/api/models").json() if s["task"] == "classification")
    assert status["status"] == "ready"
    model = next(m for m in status["models"] if m["arch"] == "small_cnn" and m["members"] == 1)
    examples = client.get("/api/examples").json()
    assert len(examples) == 10
    right = 0
    for example in examples:
        image = client.post(f"/api/examples/{example['name']}").json()
        assert image["origin"] == "example"
        out = client.post(
            "/api/analyses/classification",
            json={"image_id": image["id"], "model_id": model["id"]},
        ).json()
        assert sum(p["value"] for p in out["result"]["probabilities"]) == pytest.approx(1, abs=1e-3)
        assert {"gradcam.png", "patches.geojson", "report.html"} <= set(out["files"])
        assert out["result"]["area_km2"] == pytest.approx(0.41, abs=0.02)
        right += out["result"]["label"] == example["reference_label"]
    print(f"{right} of 10 right")
    assert right >= 5  # chance would give one
