import json

import numpy as np
from fastapi.testclient import TestClient

from ml_project.api import create_app
from ml_project.pipeline import save_artifacts


def test_predict(model, split, settings):
    save_artifacts(model, split, settings, {})
    sample = split.X_test.head(2)
    records = json.loads(sample.to_json(orient="records"))
    with TestClient(create_app(settings.model_dir)) as client:
        response = client.post("/predict", json={"records": records})
        assert response.status_code == 200
        np.testing.assert_allclose(response.json()["predictions"], model.predict(sample))
        del records[0]["latitude"]
        assert client.post("/predict", json={"records": records}).status_code == 422
