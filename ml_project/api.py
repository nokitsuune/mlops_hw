import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from ml_project.config import Settings
from ml_project.features import FEATURES
from ml_project.pipeline import load_pipeline

EXAMPLE = {"records": [{
    "latitude": 52.37, "longitude": 4.89, "accommodates": 2,
    "bathrooms": 1, "bedrooms": 1, "beds": 1, "minimum_nights": 2,
    "neighbourhood_cleansed": "Centrum-West", "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}]}


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=0)
    neighbourhood_cleansed: str = Field(min_length=1, max_length=200)
    property_type: str = Field(min_length=1, max_length=200)
    room_type: str = Field(min_length=1, max_length=200)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE})
    records: list[Listing] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    predictions: list[float]


def create_app(model_dir: Path | None = None):
    @asynccontextmanager
    async def lifespan(app):
        directory = Path(model_dir) if model_dir is not None else Settings.from_env().model_dir
        path = directory / "model.pkl"
        if not path.is_file():
            raise RuntimeError(f"Модель не найдена: {path}. Сначала выполните обучение.")
        app.state.model = load_pipeline(path)
        example_path = directory / "example_request.json"
        app.state.example = json.loads(example_path.read_text(encoding="utf-8")) if example_path.exists() else EXAMPLE
        yield
        del app.state.model

    app = FastAPI(title="Listing Price Prediction", version="1.0.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse(url="/docs")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": True}

    @app.get("/example", response_model=PredictRequest)
    def example(request: Request):
        return request.app.state.example

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request):
        rows = [item.model_dump() for item in payload.records]
        frame = pd.DataFrame(rows, columns=FEATURES)
        predictions = request.app.state.model.predict(frame)
        if not np.isfinite(predictions).all():
            raise HTTPException(status_code=500, detail="Модель вернула некорректное предсказание")
        return PredictResponse(predictions=predictions.tolist())

    return app


app = create_app()
