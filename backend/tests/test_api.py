"""API tests. Every prediction comes from a checkpoint trained by the real engine."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import rasterio
from app.core.settings import settings
from app.main import app
from fastapi.testclient import TestClient
from PIL import Image
from synthetic import change_pair, paint, scene_grid, write_change, write_segmentation

from terrascope.geospatial.raster import write_geotiff
from terrascope.preprocessing.bands import CANONICAL
from terrascope.preprocessing.clouds import fractal_noise
from terrascope.training import engine
from terrascope.utils.config import load_config
from terrascope.utils.paths import project_root

QUICK = [
    "train.epochs=6",
    "train.batch_size=4",
    "train.num_workers=0",
    "device=cpu",
    "train.crop=64",
    "train.crops_per_image=4",
    "train.lr=0.003",
]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """A server whose segmentation and change models were trained here on generated scenes."""
    base = tmp_path_factory.mktemp("api")
    with pytest.MonkeyPatch.context() as patch:
        for name in ("DATA", "RESULTS", "MODELS", "PREDICTIONS"):
            patch.setenv(f"TERRASCOPE_{name}", str(base / name.lower()))
        write_segmentation()
        write_change()
        configs = project_root() / "configs"
        for config in ("segmentation.yaml", "change_detection.yaml"):
            engine.test(engine.train(load_config(configs / config, QUICK), log=lambda _: None))
        yield TestClient(app, raise_server_exceptions=False)


def tiff(tmp_path, data, grid, named=True) -> bytes:
    path = write_geotiff(
        tmp_path / "x.tif", data, grid, descriptions=list(CANONICAL) if named else None
    )
    return path.read_bytes()


def send(client, data: bytes, name="scene.tif", **form):
    return client.post("/api/images", files={"file": (name, data)}, data=form)


def model_of(client, task):
    return next(s for s in client.get("/api/models").json() if s["task"] == task)


def test_health_and_datasets(client):
    assert client.get("/api/health").json()["tasks"]["segmentation"] == "ready"
    data = client.get("/api/datasets").json()
    assert {"eurosat_ms", "oscd"} <= {d["key"] for d in data} and all(d["licence"] for d in data)


def test_untrained_task_says_so(client, tmp_path):
    rng = np.random.default_rng(0)
    status = model_of(client, "classification")
    assert status["status"] == "not_trained" and status["models"] == []
    image = send(client, tiff(tmp_path, paint(np.zeros((64, 64), int), rng), scene_grid(64))).json()
    reply = client.post(
        "/api/analyses/classification", json={"image_id": image["id"], "model_id": "anything"}
    )
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "model_not_trained"


@pytest.mark.parametrize(
    ("name", "body", "status", "code"),
    [
        ("notes.txt", b"hello", 415, "format"),
        ("broken.tif", b"not a tiff", 422, "unreadable"),
        ("../../etc/passwd", b"x", 415, "format"),
    ],
)
def test_bad_files_are_refused(client, name, body, status, code):
    reply = send(client, body, name)
    assert reply.status_code == status and reply.json()["error"]["code"] == code


def test_size_limit(client, monkeypatch):
    monkeypatch.setattr(settings(), "max_upload_mb", 1)
    assert send(client, b"0" * 1_100_000).json()["error"]["code"] == "too_large"


def test_unnamed_bands_need_an_order(client, tmp_path):
    data = tiff(
        tmp_path,
        paint(np.zeros((64, 64), int), np.random.default_rng(0)),
        scene_grid(64),
        named=False,
    )
    assert send(client, data).json()["error"]["code"] == "band_order_unknown"
    assert send(client, data, band_order="rgb").json()["error"]["code"] == "band_count"
    assert send(client, data, band_order="eurosat").json()["bands"][-1] == "B8A"


def test_unknown_and_malformed_ids(client):
    assert client.get(f"/api/images/{'0' * 32}").status_code == 404
    assert client.get("/api/images/..%2f..%2fsecret").status_code in (404, 422)
    assert client.get("/api/experiments/..").status_code == 404


def test_segmentation_end_to_end(client, tmp_path):
    rng = np.random.default_rng(5)
    truth = (fractal_noise(300, 280, rng, 3) > 0.95).astype(np.uint8) * 4
    grid = scene_grid(300)
    grid = type(grid)(grid.crs, grid.transform, 300, 280)
    image = send(client, tiff(tmp_path, paint(truth, rng), grid)).json()
    assert image["crs"] == "EPSG:32630" and image["resolution_m"] == pytest.approx(10, abs=0.02)
    assert (
        client.get(f"/api/images/{image['id']}/preview.png").headers["content-type"] == "image/png"
    )
    model = model_of(client, "segmentation")["models"][0]
    out = client.post(
        "/api/analyses/segmentation", json={"image_id": image["id"], "model_id": model["id"]}
    ).json()
    assert out["origin"] == "upload"
    files = f"/api/analyses/{out['id']}/files"
    with rasterio.open(io.BytesIO(client.get(f"{files}/land_cover.tif").content)) as src:
        assert (src.read(1) == truth).mean() > 0.9
        assert src.crs.to_epsg() == 32630 and src.transform == grid.transform
    areas = {r["label"]: r["area_km2"] for r in out["result"]["shares"]}
    assert sum(areas.values()) == pytest.approx(300 * 280 * 1e-4, rel=0.005)
    geo = json.loads(client.get(f"{files}/land_cover.geojson").content)
    assert geo["features"] and "area_m2" in geo["features"][0]["properties"]
    assert b"TerraScope" in client.get(f"{files}/report.html").content
    assert client.get(f"{files}/other.txt").status_code == 404
    assert any(a["id"] == out["id"] for a in client.get("/api/analyses").json())
    assert client.delete(f"/api/analyses/{out['id']}").status_code == 204
    assert client.get(f"/api/analyses/{out['id']}").status_code == 404


def test_change_detection_end_to_end(client, tmp_path):
    before, after, truth = change_pair(96, np.random.default_rng(9))
    grid = scene_grid(96)
    first = send(client, tiff(tmp_path, before, grid)).json()["id"]
    second = send(client, tiff(tmp_path, after, grid)).json()["id"]
    moved = send(client, tiff(tmp_path, after, scene_grid(96, 1))).json()["id"]
    assert client.post("/api/compatibility", json={"before_id": first, "after_id": second}).json()[
        "compatible"
    ]
    model = model_of(client, "change_detection")["models"][0]["id"]
    refused = client.post(
        "/api/analyses/change", json={"before_id": first, "after_id": moved, "model_id": model}
    )
    assert refused.status_code == 422 and refused.json()["error"]["code"] == "not_aligned"
    out = client.post(
        "/api/analyses/change", json={"before_id": first, "after_id": second, "model_id": model}
    ).json()
    files = f"/api/analyses/{out['id']}/files"
    with rasterio.open(io.BytesIO(client.get(f"{files}/change_mask.tif").content)) as src:
        found = src.read(1)
    assert (found & truth).sum() / (found | truth).sum() > 0.5
    regions = json.loads(client.get(f"{files}/change_regions.geojson").content)["features"]
    assert len(regions) == out["result"]["regions"] >= 1


def test_picture_without_reflectance_is_refused(client):
    buffer = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 90, np.uint8)).save(buffer, "PNG")
    image = send(client, buffer.getvalue(), "photo.png").json()
    assert image["crs"] is None and not image["reflectance"]
    model = model_of(client, "segmentation")["models"][0]["id"]
    reply = client.post(
        "/api/analyses/segmentation", json={"image_id": image["id"], "model_id": model}
    )
    assert reply.json()["error"]["code"] == "not_reflectance"


def test_wrong_resolution_is_refused(client, tmp_path):
    grid = scene_grid(64)
    coarse = type(grid)(grid.crs, grid.transform @ rasterio.Affine.scale(3), 64, 64)
    data = tiff(tmp_path, paint(np.zeros((64, 64), int), np.random.default_rng(0)), coarse)
    image = send(client, data).json()["id"]
    model = model_of(client, "segmentation")["models"][0]["id"]
    reply = client.post("/api/analyses/segmentation", json={"image_id": image, "model_id": model})
    assert "30.0" in reply.json()["error"]["message"]
