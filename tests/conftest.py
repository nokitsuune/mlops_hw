import pandas as pd
import pytest

from ml_project.config import Settings
from ml_project.data import split_data
from ml_project.pipeline import build_pipeline


@pytest.fixture
def settings(tmp_path):
    return Settings(model_dir=tmp_path)


@pytest.fixture
def listings():
    rows = []
    for i in range(12):
        for day in (1, 2):
            rows.append({
                "listing_id": i, "snapshot_date": f"2025-01-0{day}",
                "latitude": 52.3 + i / 100, "longitude": 4.9,
                "accommodates": i % 4 + 1, "bathrooms": 1,
                "bedrooms": None if i % 3 == 0 else i % 2 + 1,
                "beds": i % 4 + 1, "minimum_nights": day,
                "neighbourhood_cleansed": "North" if i % 2 else "South",
                "property_type": "Apartment", "room_type": "Private room",
                "price": 70 + 12 * i + day,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def split(listings, settings):
    return split_data(listings, settings)


@pytest.fixture
def model(split):
    pipeline = build_pipeline().set_params(regressor__n_estimators=4, regressor__n_jobs=1)
    return pipeline.fit(split.X_train, split.y_train)
