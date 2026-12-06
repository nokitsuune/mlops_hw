import json
import os
import pickle
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from ml_project.features import FEATURES, build_preprocessor, build_regressor


def build_pipeline(random_state=42):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", build_regressor(random_state)),
    ])


def save_artifacts(model, split, settings, metrics, source_metadata=None):
    directory = settings.model_dir
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "model.pkl"
    # Атомарная замена модели
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, model_path)
    finally:
        temporary.unlink(missing_ok=True)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": f"s3://{settings.bucket}/{settings.key}",
        "source_object": source_metadata or {},
        "target": "price", "features": FEATURES,
        "random_state": settings.random_state, "test_size_by_listing": settings.test_size,
        "data": split.summary,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    example = {"records": json.loads(split.X_test.head(1).to_json(orient="records"))}
    for name, value in [("metrics.json", metrics), ("metadata.json", metadata),
                        ("example_request.json", example)]:
        (directory / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return model_path


def load_pipeline(path):
    # Загружайте только доверенный pickle
    with Path(path).open("rb") as handle:
        model = pickle.load(handle)
    if not isinstance(model, Pipeline):
        raise ValueError("model.pkl должен содержать sklearn Pipeline")
    check_is_fitted(model)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Признаки model.pkl не соответствуют контракту приложения")
    return model
