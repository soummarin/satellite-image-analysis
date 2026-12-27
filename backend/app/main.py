"""TerraScope API. Start with: uvicorn app.main:app --app-dir backend"""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.errors import ApiError
from app.core.settings import settings
from terrascope import __version__

logging.basicConfig(level=settings().log_level, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("terrascope.api")

app = FastAPI(
    title="TerraScope API",
    version=__version__,
    description="Land-cover classification. Segmentation and change detection need training first.",
)
app.add_middleware(
    CORSMiddleware, allow_origins=settings().cors_origins, allow_methods=["*"], allow_headers=["*"]
)
app.include_router(router)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status)


@app.exception_handler(ApiError)
async def known(_: Request, err: ApiError) -> JSONResponse:
    return _error(err.status, err.code, err.message)


@app.exception_handler(RequestValidationError)
async def invalid(_: Request, err: RequestValidationError) -> JSONResponse:
    first = err.errors()[0]
    where = ".".join(str(p) for p in first["loc"][1:])
    return _error(422, "invalid_request", f"{where}: {first['msg']}" if where else first["msg"])


@app.exception_handler(Exception)
async def unexpected(request: Request, err: Exception) -> JSONResponse:
    log.exception("%s %s failed", request.method, request.url.path, exc_info=err)
    return _error(500, "internal", "The server failed on this request. The details are in its log.")


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info(
        "%s %s %s %.0f ms",
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response
