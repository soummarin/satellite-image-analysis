"""HTTP routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Path, UploadFile
from fastapi.responses import FileResponse

from app.schemas.models import (
    Analysis,
    ChangeRequest,
    Compatibility,
    ImageInfo,
    PairRequest,
    PatchRequest,
    TaskStatus,
)
from app.services import analysis, experiments, imagery, models
from terrascope import __version__
from terrascope.data.catalog import CATALOG
from terrascope.utils.runtime import pick_device

router = APIRouter(prefix="/api")
Id = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "device": pick_device().type,
        "tasks": {s.task: s.status for s in models.status()},
    }


@router.get("/datasets")
def datasets() -> list[dict]:
    keep = ("key", "title", "task", "source", "licence", "label_origin", "limits")
    return [{k: getattr(d, k) for k in keep} for d in CATALOG.values()]


@router.get("/models")
def list_models() -> list[TaskStatus]:
    return models.status()


@router.get("/examples")
def list_examples() -> list[dict]:
    return imagery.list_examples()


@router.post("/examples/{name}", status_code=201)
def use_example(name: str) -> ImageInfo:
    return imagery.load_example(name)


@router.post("/images", status_code=201)
def upload(
    file: Annotated[UploadFile, File()],
    band_order: Annotated[str, Form()] = "auto",
    processing_baseline: Annotated[float | None, Form()] = None,
) -> ImageInfo:
    return imagery.save(file.file, file.filename or "", band_order, processing_baseline)


@router.get("/images/{image_id}")
def image(image_id: Id) -> ImageInfo:
    return imagery.get(image_id)


@router.get("/images/{image_id}/preview.png")
def image_preview(image_id: Id) -> FileResponse:
    return FileResponse(imagery.preview(image_id), media_type="image/png")


@router.post("/compatibility")
def compatibility(body: PairRequest) -> Compatibility:
    return analysis.compatibility(body.before_id, body.after_id)


@router.post("/analyses/classification", status_code=201)
def classify(body: PatchRequest) -> Analysis:
    return analysis.classify(body.image_id, body.model_id)


@router.post("/analyses/segmentation", status_code=201)
def segment(body: PatchRequest) -> Analysis:
    return analysis.segment(body.image_id, body.model_id)


@router.post("/analyses/change", status_code=201)
def change(body: ChangeRequest) -> Analysis:
    return analysis.detect_change(
        body.before_id, body.after_id, body.model_id, body.threshold, body.min_area_m2
    )


@router.get("/analyses")
def list_analyses() -> list[Analysis]:
    return analysis.recent()


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: Id) -> Analysis:
    return analysis.get(analysis_id)


@router.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: Id) -> None:
    analysis.delete(analysis_id)


@router.get("/analyses/{analysis_id}/files/{name}")
def analysis_file(analysis_id: Id, name: str) -> FileResponse:
    return FileResponse(
        analysis.file(analysis_id, name),
        filename=name,
        content_disposition_type="inline" if name.endswith(".png") else "attachment",
    )


@router.get("/experiments")
def list_experiments() -> dict:
    return {"runs": experiments.runs(), "summaries": experiments.summaries()}


@router.get("/experiments/{run_id}")
def get_experiment(run_id: str) -> dict:
    return experiments.run(run_id)
