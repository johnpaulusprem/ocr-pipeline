"""Tests for YAML pipeline configuration loading and validation."""
import sys
import pytest
import tempfile
import os
from pathlib import Path

# Ensure src/ is on the path (mirrors conftest.py behaviour)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def valid_config_path():
    """Path to the actual engine_config.yaml."""
    return str(Path(__file__).parent.parent / "config" / "engine_config.yaml")


@pytest.fixture
def minimal_config_file(tmp_path):
    """Create a minimal valid config file."""
    config_content = """
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: ["Handwriting"]

engines:
  pymupdf:
    enabled: true
    digital_text_min_length: 50
    image_coverage_max: 0.30
    render_dpi: 300
  surya:
    enabled: true
    device: auto
    det_batch_size: null
    rec_batch_size: null
  paddle:
    enabled: false
    version: "v5"
  vlm:
    enabled: false
  tesseract:
    enabled: false
  easyocr:
    enabled: false
"""
    config_file = tmp_path / "engine_config.yaml"
    config_file.write_text(config_content)
    return str(config_file)


def test_load_config_from_file(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    assert config.pipeline.confidence_threshold == 0.85
    assert config.pipeline.handwriting_threshold == 0.10


def test_engine_enabled_flags(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    assert config.engines.pymupdf.enabled is True
    assert config.engines.surya.enabled is True
    assert config.engines.paddle.enabled is False
    assert config.engines.vlm.enabled is True
    assert config.engines.tesseract.enabled is False
    assert config.engines.easyocr.enabled is False
    assert config.engines.local_vlm.enabled is True


def test_vlm_providers_loaded(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    providers = config.engines.vlm.providers
    assert "gpt-4o" in providers
    assert "claude" in providers
    assert "gemini" in providers
    assert providers["claude"].model == "claude-sonnet-4-20250514"


def test_vlm_routing_rules_with_fallback(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    rules = config.engines.vlm.routing_rules
    assert rules["medical_handwriting"].primary == "claude"
    assert "gpt-4o" in rules["medical_handwriting"].fallback
    assert rules["default"].primary == "gpt-4o"


def test_invalid_threshold_raises(tmp_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("""
pipeline:
  confidence_threshold: 1.5
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: []
engines:
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto, det_batch_size: null, rec_batch_size: null }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
""")
    with pytest.raises(ValueError, match="confidence_threshold"):
        PipelineConfig.from_yaml(str(bad_config))


def test_no_engines_enabled_raises(tmp_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    bad_config = tmp_path / "none.yaml"
    bad_config.write_text("""
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: []
engines:
  pymupdf: { enabled: false, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: false, device: auto, det_batch_size: null, rec_batch_size: null }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
""")
    with pytest.raises(ValueError, match="At least one engine"):
        PipelineConfig.from_yaml(str(bad_config))


def test_config_from_env_var(minimal_config_file):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    os.environ["ENGINE_CONFIG_PATH"] = minimal_config_file
    try:
        config = PipelineConfig.from_env()
        assert config.pipeline.confidence_threshold == 0.85
    finally:
        del os.environ["ENGINE_CONFIG_PATH"]


def test_get_enabled_engines(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    enabled = config.get_enabled_engines()
    assert "pymupdf" in enabled
    assert "surya" in enabled
    assert "vlm" in enabled
    assert "paddle" not in enabled
    assert "tesseract" not in enabled
    assert "local_vlm" in enabled
