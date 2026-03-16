"""S3 client for image and file storage between services."""

import io
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class S3Client:
    def __init__(self, s3_client, bucket: str):
        self._s3 = s3_client
        self._bucket = bucket

    def upload_bytes(self, data: bytes, key: str) -> None:
        self._s3.upload_fileobj(io.BytesIO(data), Bucket=self._bucket, Key=key)

    def download_bytes(self, key: str) -> bytes:
        buf = io.BytesIO()
        self._s3.download_fileobj(Fileobj=buf, Bucket=self._bucket, Key=key)
        return buf.getvalue()

    def upload_image(self, image: np.ndarray, key: str) -> None:
        _, encoded = cv2.imencode(".png", image)
        self.upload_bytes(encoded.tobytes(), key)

    def download_image(self, key: str) -> np.ndarray:
        data = self.download_bytes(key)
        arr = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to decode image from S3 key: {key}")
        return image

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as e:
            if "404" in str(e) or "Not Found" in str(e):
                return False
            raise
