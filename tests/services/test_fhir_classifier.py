import pytest
from unittest.mock import MagicMock
import numpy as np


class TestHITypeClassifier:
    def test_known_hi_types(self):
        from fhir_service.classifier import HITypeClassifier
        assert len(HITypeClassifier.HI_TYPES) == 7

    def _make_cosine_classifier(self, query_vec=None, ref_vecs=None, config=None):
        """Create a classifier in cosine similarity mode (not SetFit)."""
        from fhir_service.classifier import HITypeClassifier
        mock_model = MagicMock()
        if query_vec is None:
            query_vec = np.random.rand(384).astype(np.float32)
            query_vec = query_vec / np.linalg.norm(query_vec)
        mock_model.encode.return_value = query_vec

        classifier = HITypeClassifier.__new__(HITypeClassifier)
        classifier._model = mock_model
        classifier._setfit_model = None
        classifier._use_setfit = False
        classifier._label_mapping = {}
        classifier._config = config or {"confidence_threshold": 0.85, "margin_threshold": 0.05}

        if ref_vecs is None:
            classifier._reference_embeddings = {}
            for t in HITypeClassifier.HI_TYPES:
                vec = np.random.rand(384).astype(np.float32)
                classifier._reference_embeddings[t] = vec / np.linalg.norm(vec)
        else:
            classifier._reference_embeddings = ref_vecs

        return classifier

    def test_classify_returns_type_and_confidence(self):
        classifier = self._make_cosine_classifier()
        result = classifier.classify("Patient Name: John. Rx: Paracetamol 500mg")
        assert "hi_type" in result
        assert "confidence" in result
        assert result["hi_type"] in classifier.HI_TYPES
        assert -1.0 <= result["confidence"] <= 1.0

    def test_needs_fallback_when_low_confidence(self):
        from fhir_service.classifier import HITypeClassifier
        same_vec = np.ones(384, dtype=np.float32)
        same_vec = same_vec / np.linalg.norm(same_vec)
        ref_vecs = {t: same_vec.copy() for t in HITypeClassifier.HI_TYPES}
        classifier = self._make_cosine_classifier(
            query_vec=same_vec,
            ref_vecs=ref_vecs,
            config={"confidence_threshold": 0.99, "margin_threshold": 0.05},
        )
        result = classifier.classify("some text")
        assert result["needs_fallback"] is True

    def test_all_scores_returned(self):
        classifier = self._make_cosine_classifier()
        result = classifier.classify("test")
        assert len(result["all_scores"]) == 7

    def test_is_loaded_false_initially(self):
        from fhir_service.classifier import HITypeClassifier
        c = HITypeClassifier(config={"model": "test"})
        assert c.is_loaded() is False

    def test_reference_texts_cover_all_types(self):
        from fhir_service.classifier import HITypeClassifier
        for t in HITypeClassifier.HI_TYPES:
            assert t in HITypeClassifier._REFERENCE_TEXTS

    def test_setfit_mode_classify(self):
        """Test classification in SetFit mode."""
        from fhir_service.classifier import HITypeClassifier
        classifier = HITypeClassifier.__new__(HITypeClassifier)
        classifier._model = MagicMock()
        classifier._setfit_model = MagicMock()
        classifier._setfit_model.predict.return_value = [0]
        classifier._setfit_model.predict_proba.return_value = [np.array([0.95, 0.02, 0.01, 0.005, 0.005, 0.005, 0.005])]
        classifier._use_setfit = True
        classifier._config = {"confidence_threshold": 0.85, "margin_threshold": 0.05}
        classifier._label_mapping = {"id2label": {str(i): t for i, t in enumerate(HITypeClassifier.HI_TYPES)}}
        classifier._reference_embeddings = {}

        result = classifier.classify("some medical text")
        assert result["hi_type"] in HITypeClassifier.HI_TYPES
        assert result["confidence"] == pytest.approx(0.95)
        assert result["needs_fallback"] == False
