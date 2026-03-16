"""Tests for the local VLM adapter infrastructure."""
import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestLocalOCRAdapterABC:
    """Test the abstract base class contract."""

    def test_cannot_instantiate_abc(self):
        """LocalOCRAdapter is abstract — cannot be instantiated directly."""
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter
        with pytest.raises(TypeError, match="abstract"):
            LocalOCRAdapter()

    def test_concrete_subclass_must_implement_all_methods(self):
        """A subclass that misses any method cannot be instantiated."""
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter

        class PartialAdapter(LocalOCRAdapter):
            def load_model(self, device, dtype):
                pass
            # Missing: recognize_page, unload, is_loaded

        with pytest.raises(TypeError, match="abstract"):
            PartialAdapter()

    def test_concrete_subclass_can_be_instantiated(self):
        """A complete subclass can be instantiated."""
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter
        import torch

        class FakeAdapter(LocalOCRAdapter):
            def load_model(self, device: str, dtype: torch.dtype) -> None:
                self._loaded = True

            def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
                return "hello", 85.0

            def unload(self) -> None:
                self._loaded = False

            def is_loaded(self) -> bool:
                return getattr(self, "_loaded", False)

        adapter = FakeAdapter()
        assert not adapter.is_loaded()
        adapter.load_model("cpu", torch.float32)
        assert adapter.is_loaded()
        text, conf = adapter.recognize_page(np.zeros((100, 100, 3), dtype=np.uint8))
        assert text == "hello"
        assert conf == 85.0
        adapter.unload()
        assert not adapter.is_loaded()


class TestAdapterRegistry:
    """Test the adapter registry (name → class mapping)."""

    def test_register_and_retrieve_adapter(self):
        """Register an adapter class and retrieve it by name."""
        from ocr_service.core.engines.local_vlm.registry import register_adapter, get_adapter, _ADAPTER_REGISTRY
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter
        import torch

        class DummyAdapter(LocalOCRAdapter):
            def load_model(self, device: str, dtype: torch.dtype) -> None: pass
            def recognize_page(self, image: np.ndarray) -> tuple[str, float]: return "", 0.0
            def unload(self) -> None: pass
            def is_loaded(self) -> bool: return False

        register_adapter("dummy_test", DummyAdapter)
        try:
            retrieved = get_adapter("dummy_test")
            assert retrieved is DummyAdapter
        finally:
            _ADAPTER_REGISTRY.pop("dummy_test", None)

    def test_get_unknown_adapter_raises(self):
        """Requesting an unknown adapter raises KeyError."""
        from ocr_service.core.engines.local_vlm.registry import get_adapter
        with pytest.raises(KeyError, match="Unknown local VLM adapter"):
            get_adapter("nonexistent_adapter_xyz")

    def test_registry_lists_available(self):
        """KeyError message includes list of available adapters."""
        from ocr_service.core.engines.local_vlm.registry import get_adapter
        with pytest.raises(KeyError) as exc_info:
            get_adapter("nonexistent_adapter_xyz")
        assert "Available:" in str(exc_info.value)


class TestLocalVLMConfig:
    """Test LocalVLMConfig dataclass and pipeline integration."""

    def test_local_vlm_config_defaults(self):
        """LocalVLMConfig has sensible defaults."""
        from ocr_service.core.config.pipeline_config import LocalVLMConfig
        cfg = LocalVLMConfig()
        assert cfg.enabled is False
        assert cfg.adapter == "lightonocr"
        assert cfg.model == "lightonai/LightOnOCR-2-1B"
        assert cfg.max_tokens == 1024
        assert cfg.device == "auto"

    def test_engines_config_has_local_vlm(self):
        """EnginesConfig includes local_vlm field."""
        from ocr_service.core.config.pipeline_config import EnginesConfig
        ec = EnginesConfig()
        assert hasattr(ec, "local_vlm")
        assert ec.local_vlm.enabled is False

    def test_parse_local_vlm_from_yaml(self, tmp_path):
        """_parse() reads local_vlm section from YAML."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text("""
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
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
  local_vlm:
    enabled: true
    adapter: "lightonocr"
    model: "lightonai/LightOnOCR-2-1B"
    max_tokens: 2048
    device: mps
""")
        config = PipelineConfig.from_yaml(str(config_file))
        assert config.engines.local_vlm.enabled is True
        assert config.engines.local_vlm.adapter == "lightonocr"
        assert config.engines.local_vlm.max_tokens == 2048
        assert config.engines.local_vlm.device == "mps"

    def test_validate_includes_local_vlm_in_any_enabled(self, tmp_path):
        """If only local_vlm is enabled, validation passes."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "only_local_vlm.yaml"
        config_file.write_text("""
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
  surya: { enabled: false, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
  local_vlm:
    enabled: true
    adapter: lightonocr
    model: lightonai/LightOnOCR-2-1B
    max_tokens: 1024
    device: auto
""")
        config = PipelineConfig.from_yaml(str(config_file))
        assert config.engines.local_vlm.enabled is True

    def test_get_enabled_engines_includes_local_vlm(self, tmp_path):
        """get_enabled_engines() returns 'local_vlm' when enabled."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "with_local_vlm.yaml"
        config_file.write_text("""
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
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
  local_vlm:
    enabled: true
    adapter: lightonocr
    model: lightonai/LightOnOCR-2-1B
    max_tokens: 1024
    device: auto
""")
        config = PipelineConfig.from_yaml(str(config_file))
        enabled = config.get_enabled_engines()
        assert "local_vlm" in enabled
        assert "pymupdf" in enabled
        assert "surya" in enabled

    def test_missing_local_vlm_section_uses_defaults(self, tmp_path):
        """If local_vlm section is missing from YAML, defaults are used."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "no_local_vlm.yaml"
        config_file.write_text("""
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
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
""")
        config = PipelineConfig.from_yaml(str(config_file))
        assert config.engines.local_vlm.enabled is False
        assert config.engines.local_vlm.adapter == "lightonocr"


from unittest.mock import patch, MagicMock


class TestLightOnOCRAdapter:
    """Test LightOnOCRAdapter with mocked transformers."""

    def test_init_sets_attributes(self):
        """Constructor stores model name and max_tokens."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B", max_tokens=512)
        assert adapter._model_name == "lightonai/LightOnOCR-2-1B"
        assert adapter._max_tokens == 512
        assert not adapter.is_loaded()

    def test_load_model_initializes(self):
        """load_model() creates model and processor."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        mock_model_cls = MagicMock()
        mock_model_instance = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model_instance
        mock_model_instance.to.return_value = mock_model_instance

        mock_proc_cls = MagicMock()
        mock_proc_instance = MagicMock()
        mock_proc_cls.from_pretrained.return_value = mock_proc_instance

        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B")

        with patch.dict("sys.modules", {"transformers": MagicMock()}):
            with patch(
                "ocr_service.core.engines.local_vlm.lightonocr_adapter._import_transformers",
                return_value=(mock_model_cls, mock_proc_cls),
            ):
                adapter.load_model("cpu", torch.float32)

        assert adapter.is_loaded()
        mock_model_cls.from_pretrained.assert_called_once_with(
            "lightonai/LightOnOCR-2-1B", torch_dtype=torch.float32
        )
        mock_model_instance.to.assert_called_once_with("cpu")
        mock_proc_cls.from_pretrained.assert_called_once_with("lightonai/LightOnOCR-2-1B")

    def test_recognize_page_without_load_raises(self):
        """recognize_page() before load_model() raises RuntimeError."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B")
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.recognize_page(image)

    def test_recognize_page_returns_text_and_confidence(self):
        """recognize_page() returns (text, confidence) tuple."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B", max_tokens=100)

        # Set up mocked internal state
        mock_processor = MagicMock()
        mock_model = MagicMock()

        # Simulate apply_chat_template returning dict with input_ids
        fake_input_ids = torch.zeros((1, 10), dtype=torch.long)
        mock_processor.apply_chat_template.return_value = {
            "input_ids": fake_input_ids,
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        }

        # Simulate model.generate returning output tensor
        mock_model.generate.return_value = torch.zeros((1, 30), dtype=torch.long)

        # Simulate processor.decode returning text
        mock_processor.decode.return_value = "Patient Name: John Doe Age: 45 Diagnosis: Hypertension Treatment: Amlodipine 5mg daily"

        adapter._model = mock_model
        adapter._processor = mock_processor
        adapter._device = "cpu"
        adapter._dtype = torch.float32

        image = np.zeros((200, 300, 3), dtype=np.uint8)
        text, confidence = adapter.recognize_page(image)

        assert "Patient Name" in text
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 100.0

        # Verify the chat template uses "url" key (not "image") per HF convention
        call_args = mock_processor.apply_chat_template.call_args
        conversation = call_args[0][0]  # first positional arg
        content = conversation[0]["content"][0]
        assert content["type"] == "image"
        assert "url" in content, "Chat template must use 'url' key for PIL images, not 'image'"

    def test_unload_releases_resources(self):
        """unload() sets model and processor to None."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B")

        adapter._model = MagicMock()
        adapter._processor = MagicMock()

        assert adapter.is_loaded()
        adapter.unload()
        assert not adapter.is_loaded()
        assert adapter._model is None
        assert adapter._processor is None

    def test_confidence_heuristic_low_word_count(self):
        """Short text gets low confidence score."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        adapter = LightOnOCRAdapter("test-model")
        mock_processor = MagicMock()
        mock_model = MagicMock()

        fake_input_ids = torch.zeros((1, 5), dtype=torch.long)
        mock_processor.apply_chat_template.return_value = {
            "input_ids": fake_input_ids,
        }
        mock_model.generate.return_value = torch.zeros((1, 15), dtype=torch.long)
        mock_processor.decode.return_value = "hello world"  # 2 words — below threshold

        adapter._model = mock_model
        adapter._processor = mock_processor
        adapter._device = "cpu"
        adapter._dtype = torch.float32

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        _, confidence = adapter.recognize_page(image)
        assert confidence == 30.0  # Below 5 words → 30.0

    def test_confidence_heuristic_high_word_count(self):
        """Long text gets confidence capped at 85."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        adapter = LightOnOCRAdapter("test-model")
        mock_processor = MagicMock()
        mock_model = MagicMock()

        fake_input_ids = torch.zeros((1, 5), dtype=torch.long)
        mock_processor.apply_chat_template.return_value = {
            "input_ids": fake_input_ids,
        }
        mock_model.generate.return_value = torch.zeros((1, 100), dtype=torch.long)
        # 50 words
        mock_processor.decode.return_value = " ".join(["word"] * 50)

        adapter._model = mock_model
        adapter._processor = mock_processor
        adapter._device = "cpu"
        adapter._dtype = torch.float32

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        _, confidence = adapter.recognize_page(image)
        assert confidence == 85.0  # Capped at 85.0

    def test_lightonocr_registered_in_registry(self):
        """LightOnOCR adapter is auto-registered as 'lightonocr'."""
        from ocr_service.core.engines.local_vlm.registry import get_adapter
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        cls = get_adapter("lightonocr")
        assert cls is LightOnOCRAdapter
