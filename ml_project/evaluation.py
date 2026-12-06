from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true, predictions):
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(root_mean_squared_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


def baseline_metrics(split):
    baseline = DummyRegressor(strategy="median")
    baseline.fit(split.X_train, split.y_train)
    return regression_metrics(split.y_test, baseline.predict(split.X_test))
