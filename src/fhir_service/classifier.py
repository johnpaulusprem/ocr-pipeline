"""HI Type classifier using fine-tuned BioLORD-2023 or SetFit model."""
import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class HITypeClassifier:
    """Classifies OCR text into one of 7 ABDM HI Types.

    Supports two modes:
    1. Fine-tuned SetFit model (if model path points to local fine-tuned model)
    2. Cosine similarity with reference embeddings (fallback)
    """

    HI_TYPES = [
        "Prescription",
        "Diagnostic Report",
        "Discharge Summary",
        "OP Consultation",
        "Immunization Record",
        "Wellness Record",
        "Health Document Record",
    ]

    _REFERENCE_TEXTS = {
        "Prescription": "prescription medication drug tablet capsule dosage frequency route oral Rx prescribed medicines",
        "Diagnostic Report": "laboratory investigation report test result reference range specimen method hemoglobin WBC platelet CBC",
        "Discharge Summary": "discharge summary admitted discharged hospital admission procedure surgery clinical course",
        "OP Consultation": "outpatient consultation chief complaint examination diagnosis clinical findings symptoms",
        "Immunization Record": "immunization vaccination vaccine dose administered BCG DPT polio measles",
        "Wellness Record": "wellness health checkup screening routine preventive BMI blood pressure vitals",
        "Health Document Record": "health document medical record clinical document patient health information",
    }

    def __init__(self, config: dict):
        self._config = config
        model_name = config.get("model", "src/fhir_service/models/biolord-hitype")
        self._model = None
        self._setfit_model = None
        self._reference_embeddings = {}
        self._model_name = model_name
        self._label_mapping = {}
        self._use_setfit = False

    def load(self):
        """Load model — prefers fine-tuned SetFit if available, falls back to base embeddings."""
        model_path = Path(self._model_name)

        # Check if it's a local fine-tuned SetFit model
        if model_path.exists() and (model_path / "model_head.pkl").exists():
            self._load_setfit(str(model_path))
        elif model_path.exists() and (model_path / "config.json").exists():
            self._load_setfit(str(model_path))
        else:
            self._load_embedding_model(self._model_name)

    def _load_setfit(self, model_path: str):
        """Load fine-tuned SetFit model for direct classification."""
        from setfit import SetFitModel
        self._setfit_model = SetFitModel.from_pretrained(model_path)
        self._use_setfit = True

        # Load label mapping
        mapping_path = os.path.join(model_path, "label_mapping.json")
        if os.path.exists(mapping_path):
            with open(mapping_path) as f:
                self._label_mapping = json.load(f)
        logger.info(f"Loaded fine-tuned SetFit model from {model_path}")
        self._model = self._setfit_model  # For is_loaded() check

    def _load_embedding_model(self, model_name: str):
        """Load base sentence-transformer for cosine similarity classification."""
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)
        self._use_setfit = False
        for hi_type in self.HI_TYPES:
            text = self._REFERENCE_TEXTS[hi_type]
            self._reference_embeddings[hi_type] = self._model.encode(text, normalize_embeddings=True)
        logger.info(f"Loaded base embedding model: {model_name}")

    def is_loaded(self) -> bool:
        return self._model is not None

    def classify(self, text: str) -> dict:
        """Classify text into an HI Type. Returns {hi_type, confidence, needs_fallback}."""
        if self._use_setfit:
            return self._classify_setfit(text)
        return self._classify_cosine(text)

    def _classify_setfit(self, text: str) -> dict:
        """Classify using fine-tuned SetFit model (direct prediction)."""
        threshold = self._config.get("confidence_threshold", 0.85)
        prediction = self._setfit_model.predict([text])[0]
        probabilities = self._setfit_model.predict_proba([text])[0]

        id2label = self._label_mapping.get("id2label", {})
        if isinstance(prediction, int):
            hi_type = id2label.get(str(prediction), self.HI_TYPES[prediction])
        else:
            hi_type = str(prediction)

        confidence = float(max(probabilities)) if hasattr(probabilities, '__len__') else 0.9
        sorted_probs = sorted(probabilities, reverse=True) if hasattr(probabilities, '__len__') else [confidence]
        margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
        margin_threshold = self._config.get("margin_threshold", 0.05)

        needs_fallback = confidence < threshold or margin < margin_threshold

        all_scores = {}
        if hasattr(probabilities, '__len__') and id2label:
            for i, prob in enumerate(probabilities):
                label = id2label.get(str(i), f"type_{i}")
                all_scores[label] = float(prob)

        return {
            "hi_type": hi_type,
            "confidence": confidence,
            "needs_fallback": needs_fallback,
            "all_scores": all_scores,
        }

    def _classify_cosine(self, text: str) -> dict:
        """Classify using cosine similarity against reference embeddings."""
        threshold = self._config.get("confidence_threshold", 0.85)
        margin_threshold = self._config.get("margin_threshold", 0.05)
        query_embedding = self._model.encode(text, normalize_embeddings=True)
        scores = {}
        for hi_type, ref_emb in self._reference_embeddings.items():
            similarity = float(np.dot(query_embedding, ref_emb))
            scores[hi_type] = similarity
        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]
        sorted_scores = sorted(scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 1.0
        needs_fallback = best_score < threshold or margin < margin_threshold
        return {
            "hi_type": best_type,
            "confidence": best_score,
            "needs_fallback": needs_fallback,
            "all_scores": scores,
        }
