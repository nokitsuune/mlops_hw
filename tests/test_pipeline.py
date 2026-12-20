import numpy as np
from scipy.sparse import issparse

from ml_project.pipeline import load_pipeline, save_artifacts


def test_transform_and_predict(model, split):
    sample = split.X_test.copy()
    sample["bedrooms"] = np.nan
    sample["room_type"] = "Unseen room"
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(sample)
    values = transformed.toarray() if issparse(transformed) else transformed
    assert np.isfinite(values).all()
    names = list(preprocessor.get_feature_names_out())
    bedroom = names.index("numeric__bedrooms")
    np.testing.assert_allclose(values[:, bedroom], split.X_train.bedrooms.median())
    rooms = [i for i, name in enumerate(names) if name.startswith("categorical__room_type_")]
    assert rooms and not values[:, rooms].any()
    predictions = model.predict(sample)
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()


def test_save_and_load(model, split, settings):
    expected = model.predict(split.X_test)
    save_artifacts(model, split, settings, {})
    restored = load_pipeline(settings.model_dir / "model.pkl")
    np.testing.assert_allclose(restored.predict(split.X_test), expected)
