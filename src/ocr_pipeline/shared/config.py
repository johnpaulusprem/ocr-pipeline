"""Base configuration loading for all services."""
import os
from pathlib import Path

import yaml


def load_service_config(service_name: str) -> dict:
    config_path = os.environ.get(
        "SERVICES_CONFIG_PATH",
        str(Path(__file__).parents[3] / "config" / "services.yaml"),
    )
    if Path(config_path).exists():
        with open(config_path) as f:
            full = yaml.safe_load(f) or {}
    else:
        full = {}

    base = full.get("defaults", {})
    service = full.get("services", {}).get(service_name, {})
    merged = {**base, **service}

    # Env var overrides
    merged["redis_url"] = os.environ.get(
        "REDIS_URL", merged.get("redis_url", "redis://localhost:6379")
    )
    merged["s3_bucket"] = os.environ.get(
        "S3_BUCKET", merged.get("s3_bucket", "ocr-pipeline")
    )
    merged["s3_endpoint"] = os.environ.get(
        "S3_ENDPOINT", merged.get("s3_endpoint", None)
    )
    merged["db_url"] = os.environ.get(
        "DATABASE_URL", merged.get("db_url", "postgresql://localhost/ocr_pipeline")
    )

    return merged
