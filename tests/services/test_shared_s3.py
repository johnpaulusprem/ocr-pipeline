"""Tests for S3Client — image and file storage between services."""

import io
from unittest.mock import MagicMock, call

import cv2
import numpy as np
import pytest

from ocr_pipeline.shared.s3_client import S3Client


@pytest.fixture
def mock_s3():
    return MagicMock()


@pytest.fixture
def client(mock_s3):
    return S3Client(s3_client=mock_s3, bucket="test-bucket")


def test_upload_bytes(client, mock_s3):
    """Verify upload_fileobj is called with correct bucket and key."""
    data = b"hello world"
    client.upload_bytes(data, "some/key.bin")

    mock_s3.upload_fileobj.assert_called_once()
    args, kwargs = mock_s3.upload_fileobj.call_args
    # First positional arg should be a BytesIO wrapping the data
    assert args[0].read() == data
    assert kwargs["Bucket"] == "test-bucket"
    assert kwargs["Key"] == "some/key.bin"


def test_download_bytes(client, mock_s3):
    """Mock download_fileobj to write data into the buffer, verify returned bytes."""
    expected = b"downloaded content"

    def fake_download(Fileobj, Bucket, Key):
        Fileobj.write(expected)

    mock_s3.download_fileobj.side_effect = fake_download

    result = client.download_bytes("some/key.bin")
    assert result == expected
    mock_s3.download_fileobj.assert_called_once()


def test_upload_image(client, mock_s3):
    """Create a numpy array image, verify upload_fileobj is called."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    client.upload_image(image, "images/test.png")

    mock_s3.upload_fileobj.assert_called_once()
    args, kwargs = mock_s3.upload_fileobj.call_args
    # The uploaded bytes should be valid PNG data
    uploaded_bytes = args[0].read()
    assert len(uploaded_bytes) > 0
    assert kwargs["Bucket"] == "test-bucket"
    assert kwargs["Key"] == "images/test.png"


def test_download_image(client, mock_s3):
    """Mock download with PNG bytes, verify returns correct shape numpy array."""
    # Create a real PNG in memory to use as the mock download content
    original = np.full((50, 80, 3), 128, dtype=np.uint8)
    _, encoded = cv2.imencode(".png", original)
    png_bytes = encoded.tobytes()

    def fake_download(Fileobj, Bucket, Key):
        Fileobj.write(png_bytes)

    mock_s3.download_fileobj.side_effect = fake_download

    result = client.download_image("images/test.png")
    assert isinstance(result, np.ndarray)
    assert result.shape == (50, 80, 3)


def test_exists(client, mock_s3):
    """head_object succeeds -> True."""
    mock_s3.head_object.return_value = {"ContentLength": 100}

    assert client.exists("some/key.bin") is True
    mock_s3.head_object.assert_called_once_with(Bucket="test-bucket", Key="some/key.bin")


def test_exists_not_found(client, mock_s3):
    """head_object raises Exception with '404' -> False."""
    mock_s3.head_object.side_effect = Exception("An error occurred (404)")

    assert client.exists("missing/key.bin") is False
