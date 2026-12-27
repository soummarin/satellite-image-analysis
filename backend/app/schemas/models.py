"""Request and response bodies."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Task = Literal["classification", "segmentation", "change_detection"]
ID = Field(pattern=r"^[0-9a-f]{32}$")


class ImageInfo(BaseModel):
    id: str
    name: str
    origin: Literal["upload", "example"]
    width: int
    height: int
    bands: list[str]
    dtype: str
    reflectance: bool
    crs: str | None
    resolution_m: float | None
    bounds: list[float] | None
    corners: list[list[float]] | None
    warnings: list[str]


class ModelInfo(BaseModel):
    id: str
    task: Task
    arch: str
    bands: list[str]
    classes: list[str]
    members: int
    gsd_m: float
    level: str
    dataset: str
    test: dict[str, float] | None
    run_ids: list[str]


class TaskStatus(BaseModel):
    task: Task
    status: Literal["ready", "not_trained"]
    message: str
    models: list[ModelInfo]


class PatchRequest(BaseModel):
    image_id: str = ID
    model_id: str


class PairRequest(BaseModel):
    before_id: str = ID
    after_id: str = ID


class ChangeRequest(PairRequest):
    model_id: str
    threshold: float = Field(0.5, gt=0, lt=1)
    min_area_m2: float = Field(400, ge=0)


class Compatibility(BaseModel):
    compatible: bool
    problems: list[str]


class Analysis(BaseModel):
    id: str
    task: Task
    created: str
    origin: Literal["upload", "example"]
    images: list[ImageInfo]
    model: ModelInfo
    uncertainty_method: str
    result: dict[str, Any]
    warnings: list[str]
    files: list[str]
