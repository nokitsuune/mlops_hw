from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest

from ml_project.data import read_s3_csv, split_data


def test_read_s3(settings):
    client = Mock()
    stream = BytesIO(b"listing_id,price\n12,100\n15,200\n")
    client.get_object.return_value = {"Body": stream}
    result = read_s3_csv(settings, client=client)
    client.get_object.assert_called_once_with(Bucket=settings.bucket, Key=settings.key)
    assert result.to_dict("list") == {"listing_id": [12, 15], "price": [100, 200]}
    assert stream.closed


def test_cleanup_and_group_split(listings, settings):
    raw = pd.concat([listings, listings.iloc[:1], listings.iloc[:1].assign(price=-1)])
    split = split_data(raw, settings)
    assert len(split.X_train) + len(split.X_test) == len(listings)
    assert min(split.y_train.min(), split.y_test.min()) > 0
    assert set(split.train_groups).isdisjoint(split.test_groups)
    assert set(split.train_groups) | set(split.test_groups) == set(listings.listing_id)
    assert {"price", "listing_id", "snapshot_date"}.isdisjoint(split.X_train.columns)


def test_missing_column(listings, settings):
    with pytest.raises(ValueError, match="price"):
        split_data(listings.drop(columns="price"), settings)
