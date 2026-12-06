import json
from dataclasses import dataclass

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.model_selection import GroupShuffleSplit

from ml_project.config import Settings
from ml_project.features import FEATURES, GROUP, NUMERIC_FEATURES, TARGET


def read_s3_csv(settings: Settings, client=None) -> pd.DataFrame:
    if client is None:
        client = boto3.client(
            "s3", endpoint_url=settings.endpoint_url, region_name=settings.region,
            config=Config(connect_timeout=10, read_timeout=120,
                          retries={"max_attempts": 3, "mode": "standard"}),
        )
    try:
        response = client.get_object(Bucket=settings.bucket, Key=settings.key)
        with response["Body"] as body:
            frame = pd.read_csv(body)
        frame.attrs["s3_etag"] = response.get("ETag")
        frame.attrs["s3_version_id"] = response.get("VersionId")
        return frame
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "Unknown")
        raise RuntimeError(f"Ошибка чтения S3 ({code}); проверьте bucket/key и права GetObject") from None
    except BotoCoreError as error:
        raise RuntimeError(
            f"Не удалось прочитать S3 ({type(error).__name__}); проверьте сеть и настройки .env"
        ) from None


@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_groups: pd.Series
    test_groups: pd.Series
    summary: dict


def split_data(raw: pd.DataFrame, settings: Settings) -> DataSplit:
    required = FEATURES + [TARGET, GROUP, "snapshot_date"]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные столбцы: {missing}")
    data = raw[required].drop_duplicates().copy()
    duplicates = len(raw) - len(data)
    target = pd.to_numeric(data[TARGET], errors="coerce")
    valid_target = np.isfinite(target) & (target > 0)
    invalid_targets = int((~valid_target).sum())
    data = data.loc[valid_target].copy()
    data[TARGET] = target.loc[valid_target]
    if len(data) < 10 or data[GROUP].nunique() < 5:
        raise ValueError("После очистки нужно хотя бы 10 строк и 5 разных listing_id")
    if data[GROUP].isna().any():
        raise ValueError("listing_id не должен содержать пропуски")
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="raise").replace([np.inf, -np.inf], np.nan)
    splitter = GroupShuffleSplit(n_splits=1, test_size=settings.test_size,
                                 random_state=settings.random_state)
    train_idx, test_idx = next(splitter.split(data, groups=data[GROUP]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    if len(test) < 2:
        raise ValueError("Для вычисления R² нужно как минимум 2 строки в test")
    assert set(train[GROUP]).isdisjoint(test[GROUP])
    return DataSplit(
        X_train=train[FEATURES], X_test=test[FEATURES],
        y_train=train[TARGET], y_test=test[TARGET],
        train_groups=train[GROUP], test_groups=test[GROUP],
        summary={
            "source_rows": len(raw), "duplicate_rows_removed": duplicates,
            "invalid_target_rows_removed": invalid_targets,
            "train_rows": len(train), "test_rows": len(test),
            "train_listings": int(train[GROUP].nunique()),
            "test_listings": int(test[GROUP].nunique()),
            "split": "GroupShuffleSplit by listing_id",
        },
    )


def main():
    settings = Settings.from_env()
    frame = read_s3_csv(settings)
    print(f"S3 OK: {len(frame)} строк, {len(frame.columns)} столбцов")
    print(frame.dtypes.to_string())
    print("Пропуски:", frame.isna().sum().to_dict())
    split = split_data(frame, settings)
    print(json.dumps(split.summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
