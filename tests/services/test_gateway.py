"""Tests for Gateway API service."""

import hashlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestDocumentHash:
    def test_document_hash(self):
        from ocr_pipeline.gateway.db import document_hash

        data = b"test pdf content"
        assert document_hash(data) == hashlib.sha256(data).hexdigest()

    def test_same_content_same_hash(self):
        from ocr_pipeline.gateway.db import document_hash

        assert document_hash(b"abc") == document_hash(b"abc")

    def test_different_content_different_hash(self):
        from ocr_pipeline.gateway.db import document_hash

        assert document_hash(b"abc") != document_hash(b"def")


class TestGatewayHealth:
    def test_health_endpoint(self):
        # Patch dependencies before importing app
        with patch("ocr_pipeline.gateway.app._redis_client", new=None), \
             patch("ocr_pipeline.gateway.app._s3_client", new=None), \
             patch("ocr_pipeline.gateway.app._db", new=None):
            from ocr_pipeline.gateway.app import create_app
            from fastapi.testclient import TestClient

            app = create_app()
            client = TestClient(app)
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["service"] == "gateway"


class TestGatewayUpload:
    def test_upload_returns_job_id(self):
        mock_redis = AsyncMock()
        mock_redis.publish = AsyncMock()
        mock_s3 = MagicMock()
        mock_s3.upload_bytes = MagicMock()
        mock_db = MagicMock()
        mock_db.check_dedup = MagicMock(return_value=None)
        mock_db.create_job = MagicMock()

        with patch("ocr_pipeline.gateway.app._redis_client", new=mock_redis), \
             patch("ocr_pipeline.gateway.app._s3_client", new=mock_s3), \
             patch("ocr_pipeline.gateway.app._db", new=mock_db), \
             patch("ocr_pipeline.gateway.app._config", new={"s3_key_prefix": "jobs"}):
            from ocr_pipeline.gateway.app import create_app
            from fastapi.testclient import TestClient

            app = create_app()
            client = TestClient(app)
            resp = client.post(
                "/api/v1/documents",
                files={"file": ("test.pdf", b"fake pdf content", "application/pdf")},
            )
            assert resp.status_code == 202
            data = resp.json()
            assert "job_id" in data
            assert data["status"] == "processing"
            mock_s3.upload_bytes.assert_called_once()
            mock_db.create_job.assert_called_once()

    def test_upload_dedup_returns_existing_job(self):
        mock_redis = AsyncMock()
        mock_s3 = MagicMock()
        mock_db = MagicMock()
        mock_db.check_dedup = MagicMock(return_value={"job_id": "existing-job-123", "result_s3_key": "jobs/existing-job-123/output/result.json"})

        with patch("ocr_pipeline.gateway.app._redis_client", new=mock_redis), \
             patch("ocr_pipeline.gateway.app._s3_client", new=mock_s3), \
             patch("ocr_pipeline.gateway.app._db", new=mock_db), \
             patch("ocr_pipeline.gateway.app._config", new={"s3_key_prefix": "jobs"}):
            from ocr_pipeline.gateway.app import create_app
            from fastapi.testclient import TestClient

            app = create_app()
            client = TestClient(app)
            resp = client.post(
                "/api/v1/documents",
                files={"file": ("dup.pdf", b"duplicate content", "application/pdf")},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["job_id"] == "existing-job-123"
            assert data["status"] == "completed"
            assert "result_s3_key" in data
            assert "message" in data
            mock_s3.upload_bytes.assert_not_called()


class TestJobStatus:
    def test_get_job_not_found(self):
        mock_db = MagicMock()
        mock_db.get_job = MagicMock(return_value=None)

        with patch("ocr_pipeline.gateway.app._redis_client", new=None), \
             patch("ocr_pipeline.gateway.app._s3_client", new=None), \
             patch("ocr_pipeline.gateway.app._db", new=mock_db), \
             patch("ocr_pipeline.gateway.app._config", new={}):
            from ocr_pipeline.gateway.app import create_app
            from fastapi.testclient import TestClient

            app = create_app()
            client = TestClient(app)
            resp = client.get("/api/v1/jobs/nonexistent-job")
            assert resp.status_code == 404

    def test_get_job_found(self):
        mock_db = MagicMock()
        mock_db.get_job = MagicMock(return_value={
            "job_id": "job-abc",
            "status": "completed",
            "result_s3_key": "results/job-abc/output.json",
        })

        with patch("ocr_pipeline.gateway.app._redis_client", new=None), \
             patch("ocr_pipeline.gateway.app._s3_client", new=None), \
             patch("ocr_pipeline.gateway.app._db", new=mock_db), \
             patch("ocr_pipeline.gateway.app._config", new={}):
            from ocr_pipeline.gateway.app import create_app
            from fastapi.testclient import TestClient

            app = create_app()
            client = TestClient(app)
            resp = client.get("/api/v1/jobs/job-abc")
            assert resp.status_code == 200
            data = resp.json()
            assert data["job_id"] == "job-abc"
            assert data["status"] == "completed"
