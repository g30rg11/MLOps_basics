import hmac
import os
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

FeatureRow = Annotated[
    list[FiniteFloat],
    Field(min_length=13, max_length=13),
]


class PredictionRequest(BaseModel):
    features: Annotated[
        list[FeatureRow],
        Field(min_length=1, max_length=1024),
    ]


class PredictionResponse(BaseModel):
    predictions: list[int]
    logits: list[list[float]]
    version: str
    hostname: str


def create_app(model_path: Path | None = None) -> FastAPI:
    path = (
        model_path
        if model_path is not None
        else Path(os.getenv("MODEL_PATH", "outputs/onnx/wine.onnx"))
    )
    version = os.getenv("APP_VERSION", "0.1.0")
    api_key = os.getenv("API_KEY", "")
    hostname = socket.gethostname()
    session: ort.InferenceSession | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        nonlocal session

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        session = ort.InferenceSession(
            path.read_bytes(),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        try:
            yield
        finally:
            session = None

    app = FastAPI(title="Wine prediction API", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        if session is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        return {
            "status": "ok",
            "version": version,
            "hostname": hostname,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> PredictionResponse:
        if api_key and (
            x_api_key is None
            or not hmac.compare_digest(
                x_api_key.encode("utf-8"),
                api_key.encode("utf-8"),
            )
        ):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API key",
            )

        if session is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        features = np.asarray(payload.features, dtype=np.float64)
        logits = np.asarray(
            session.run(["logits"], {"features": features})[0],
            dtype=np.float32,
        )

        if logits.shape != (len(payload.features), 3):
            raise HTTPException(status_code=500, detail="Invalid model output")
        if not np.isfinite(logits).all():
            raise HTTPException(status_code=500, detail="Non-finite model output")

        return PredictionResponse(
            predictions=logits.argmax(axis=1).tolist(),
            logits=logits.tolist(),
            version=version,
            hostname=hostname,
        )

    return app
