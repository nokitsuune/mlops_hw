import json
import sys

import numpy as np

from ml_project.config import Settings
from ml_project.data import read_s3_csv, split_data
from ml_project.evaluation import baseline_metrics, regression_metrics
from ml_project.pipeline import build_pipeline, load_pipeline, save_artifacts


def train(settings=None):
    settings = settings or Settings.from_env()
    frame = read_s3_csv(settings)
    split = split_data(frame, settings)
    print(json.dumps(split.summary, ensure_ascii=False, indent=2), flush=True)
    model = build_pipeline(settings.random_state)
    model.fit(split.X_train, split.y_train)
    predictions = model.predict(split.X_test)
    metrics = {"model": regression_metrics(split.y_test, predictions),
               "baseline": baseline_metrics(split)}
    path = save_artifacts(model, split, settings, metrics, source_metadata=frame.attrs)
    restored = load_pipeline(path)
    np.testing.assert_allclose(predictions[:10], restored.predict(split.X_test.head(10)), rtol=1e-12)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Pipeline сохранён: {path}", flush=True)
    return metrics


def main():
    try:
        train()
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Обучение не завершено: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
