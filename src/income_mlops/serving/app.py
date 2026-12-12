"""FastAPI inference service.

The model is loaded **once**, in the lifespan handler, from the directory given by
`$MODEL_PATH` (default: the configured `serving.model_path`). The service never talks to
MLflow: it reads the self-contained artifact produced by `make export`.

Every request carries an `X-Request-ID` (generated when the caller does not supply one) and is
logged as structured JSON. Every prediction is additionally appended to
`logs/predictions.jsonl`, which is what the Phase 10 drift report consumes.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from income_mlops import __version__
from income_mlops.config import Config, load_config, resolve_path
from income_mlops.logging_setup import get_logger, setup_logging
from income_mlops.serving.predictor import ModelNotLoadedError, Predictor
from income_mlops.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
MODEL_PATH_ENV = "MODEL_PATH"


def resolve_model_path(config: Config) -> Path:
    """Decide where to load the model from.

    `$MODEL_PATH` wins, so the container can mount the artifact anywhere without a rebuild.

    Args:
        config: Validated project configuration.

    Returns:
        The artifact directory.
    """
    override = os.environ.get(MODEL_PATH_ENV)
    return Path(override) if override else resolve_path(config.serving.model_path)


def prediction_log_path(config: Config) -> Path:
    """Path of the JSONL file every prediction is appended to."""
    return resolve_path(config.paths.logs_dir) / config.serving.prediction_log_filename


def log_predictions(
    path: Path,
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
    request_id: str,
) -> None:
    """Append one JSON line per prediction.

    Failures are logged but never propagated: an unwritable log must not turn a successful
    prediction into a 500.

    Args:
        path: Target JSONL file.
        records: The validated inputs.
        results: The corresponding predictions.
        request_id: Correlation id for the request.
    """
    timestamp = datetime.now(UTC).isoformat(timespec="milliseconds")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for record, result in zip(records, results, strict=True):
                handle.write(
                    json.dumps(
                        {
                            "timestamp": timestamp,
                            "request_id": request_id,
                            "model_version": result["model_version"],
                            "probability": result["probability"],
                            "prediction": result["prediction"],
                            "threshold": result["threshold"],
                            "features": record,
                        },
                        default=str,
                    )
                    + "\n"
                )
    except OSError:
        logger.exception("Could not write prediction log to %s", path)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load configuration and the model once, at startup.

    A missing artifact does not abort startup: `/health` then reports `degraded`, which is more
    useful in a container than a crash loop, and `/predict` returns 503.
    """
    setup_logging(json_format=True)
    config = load_config()
    app.state.config = config
    app.state.prediction_log = prediction_log_path(config)
    app.state.predictor = None

    model_path = resolve_model_path(config)
    try:
        app.state.predictor = Predictor.load(model_path)
    except FileNotFoundError:
        logger.exception("Model not available at %s; serving in degraded mode", model_path)
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="income-mlops inference API",
    description=(
        "Predicts whether a person's annual income exceeds 50K USD from census attributes. "
        "`sex` and `race` are deliberately not part of this API: they are not model inputs."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach a request id, time the call and log it as structured JSON."""
    request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
    request.state.request_id = request_id

    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000

    response.headers[REQUEST_ID_HEADER] = request_id
    logger.info(
        "%s %s -> %d",
        request.method,
        request.url.path,
        response.status_code,
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(elapsed_ms, 2),
        },
    )
    return response


def get_predictor(request: Request) -> Predictor:
    """Return the loaded predictor or fail with 503.

    Args:
        request: The active request.

    Returns:
        The predictor.

    Raises:
        HTTPException: 503 when the model never loaded.
    """
    predictor: Predictor | None = request.app.state.predictor
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Run `make export` and restart the service.",
        )
    return predictor


@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(request: Request, exc: ModelNotLoadedError) -> JSONResponse:
    """Translate a missing model into a 503 with the request id."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(
            detail=str(exc), request_id=getattr(request.state, "request_id", None)
        ).model_dump(),
    )


@app.get("/health", response_model=HealthResponse, tags=["operations"])
async def health(request: Request) -> HealthResponse:
    """Report liveness and readiness.

    Returns 200 even when the model is missing, reporting `degraded`, so an orchestrator can
    tell "process alive" apart from "ready to serve".
    """
    predictor: Predictor | None = request.app.state.predictor
    return HealthResponse(
        status="ok" if predictor else "degraded",
        model_loaded=predictor is not None,
        model_version=predictor.model_version if predictor else None,
        package_version=__version__,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["operations"])
async def model_info(request: Request) -> ModelInfoResponse:
    """Describe the model currently being served, including its test metrics."""
    predictor = get_predictor(request)
    metadata = predictor.metadata
    return ModelInfoResponse(
        model_name=str(metadata.get("model_name", "unknown")),
        model_version=predictor.model_version,
        alias=str(metadata.get("alias", "unknown")),
        threshold=predictor.threshold,
        threshold_strategy=metadata.get("threshold_strategy"),
        exported_at=str(metadata.get("exported_at", "unknown")),
        seed=int(metadata.get("seed", 0)),
        features=metadata.get("features", {}),
        test_metrics=metadata.get("test_metrics", {}),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Score a single person."""
    predictor = get_predictor(request)
    record = payload.model_dump()
    result = predictor.predict([record])[0]
    log_predictions(request.app.state.prediction_log, [record], [result], request.state.request_id)
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
async def predict_batch(
    payload: BatchPredictionRequest, request: Request
) -> BatchPredictionResponse:
    """Score up to `serving.max_batch_size` people in one call.

    Raises:
        HTTPException: 422 when the batch exceeds the configured limit.
    """
    predictor = get_predictor(request)
    limit: int = request.app.state.config.serving.max_batch_size
    if len(payload.records) > limit:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"batch of {len(payload.records)} exceeds the limit of {limit} records",
        )

    records = [record.model_dump() for record in payload.records]
    results = predictor.predict(records)
    log_predictions(request.app.state.prediction_log, records, results, request.state.request_id)
    return BatchPredictionResponse(
        predictions=[PredictionResponse(**result) for result in results],
        count=len(results),
        model_version=predictor.model_version,
    )
