import pytest
import json
from unittest.mock import AsyncMock, MagicMock


class TestFHIRConsumer:
    @pytest.fixture
    def mock_deps(self):
        redis = AsyncMock()
        s3 = MagicMock()
        classifier = MagicMock()
        classifier.classify.return_value = {
            "hi_type": "Prescription",
            "confidence": 0.92,
            "needs_fallback": False,
        }
        config = {
            "streams": {"consume": ["jobs:merge:complete"], "publish": ["jobs:done"]},
            "consumer_group": "fhir-group",
            "s3_key_prefix": "jobs",
            "templates_dir": "src/fhir_service/templates",
            "extraction": {"vllm_url": "http://localhost:8000/v1", "max_retries": 3, "max_tokens": 4096},
            "classification": {"confidence_threshold": 0.85, "fallback_to_llm": True},
        }
        return redis, s3, classifier, config

    def test_normalize_merged_document(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        doc = {
            "job_id": "test-1",
            "doc_type": "unknown",
            "pages": [{"page_num": 0, "regions": [{"text": "Patient: John", "format": "plain", "source": "surya"}]}],
        }
        text = consumer._normalize(doc)
        assert "Patient: John" in text

    def test_load_template_prescription(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        template = consumer._load_template("Prescription")
        assert template["hiType"] == "Prescription"

    def test_load_template_unknown(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        template = consumer._load_template("UNKNOWN")
        assert template["hiType"] == "UNKNOWN"

    def test_load_template_invalid_falls_back(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        template = consumer._load_template("NonexistentType")
        assert template["hiType"] == "UNKNOWN"
