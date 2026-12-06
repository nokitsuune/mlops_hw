import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    bucket: str = "mlops26-course-bucket"
    key: str = "prepared/listings.csv"
    endpoint_url: str = "https://storage.yandexcloud.net"
    region: str = "ru-central1"
    test_size: float = 0.2
    random_state: int = 42
    model_dir: Path = PROJECT_ROOT / "artifacts"

    @classmethod
    def from_env(cls):
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        bucket = os.getenv("S3_BUCKET", cls.bucket)
        key = os.getenv("S3_KEY", cls.key)
        uri = os.getenv("S3_URI", "").strip()
        if uri:
            parsed = urlparse(uri)
            if (parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/")
                    or parsed.query or parsed.fragment or parsed.username):
                raise ValueError("S3_URI должен иметь вид s3://bucket/path/to/file.csv")
            bucket, key = parsed.netloc, unquote(parsed.path.lstrip("/"))
        if not bucket or not key:
            raise ValueError("Укажите S3_BUCKET и S3_KEY или S3_URI")
        test_size = float(os.getenv("TEST_SIZE", "0.2"))
        if not 0 < test_size < 1:
            raise ValueError("TEST_SIZE должен находиться между 0 и 1")
        model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
        if not model_dir.is_absolute():
            model_dir = PROJECT_ROOT / model_dir
        return cls(
            bucket=bucket,
            key=key,
            endpoint_url=os.getenv("S3_ENDPOINT_URL", cls.endpoint_url),
            region=os.getenv("AWS_DEFAULT_REGION", cls.region),
            test_size=test_size,
            random_state=int(os.getenv("RANDOM_STATE", "42")),
            model_dir=model_dir,
        )
