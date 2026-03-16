"""YAML-based pipeline configuration for OCR routing."""
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

# pipeline_config.py → config/ → core/ → ocr_service/ → src/ → project root
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent.parent.parent / "config" / "engine_config.yaml"


@dataclass
class PipelineSettings:
    confidence_threshold: float = 0.85
    handwriting_threshold: float = 0.10
    line_confidence_floor: float = 0.60
    max_vlm_regions: int = 10
    min_region_area: int = 500
    vlm_dry_run: bool = False
    vlm_retry_count: int = 2
    handwriting_labels: list[str] = field(default_factory=lambda: ["Handwriting", "Handwritten"])


@dataclass
class PyMuPDFConfig:
    enabled: bool = True
    digital_text_min_length: int = 50
    image_coverage_max: float = 0.30
    render_dpi: int = 300


@dataclass
class SuryaConfig:
    enabled: bool = True
    device: str = "auto"
    det_batch_size: Optional[int] = None
    rec_batch_size: Optional[int] = None


@dataclass
class PaddleConfig:
    enabled: bool = False
    version: str = "v5"


@dataclass
class VLMProviderConfig:
    api_key_env: str = ""
    model: str = ""
    max_tokens: int = 4096
    timeout: int = 30


@dataclass
class VLMRoutingRule:
    primary: str = ""
    fallback: list[str] = field(default_factory=list)


@dataclass
class VLMConfig:
    enabled: bool = True
    providers: dict[str, VLMProviderConfig] = field(default_factory=dict)
    routing_rules: dict[str, VLMRoutingRule] = field(default_factory=dict)


@dataclass
class SimpleEngineConfig:
    enabled: bool = False


@dataclass
class LocalVLMConfig:
    enabled: bool = False
    adapter: str = "lightonocr"
    model: str = "lightonai/LightOnOCR-2-1B"
    max_tokens: int = 1024
    device: str = "auto"


@dataclass
class EnginesConfig:
    pymupdf: PyMuPDFConfig = field(default_factory=PyMuPDFConfig)
    surya: SuryaConfig = field(default_factory=SuryaConfig)
    paddle: PaddleConfig = field(default_factory=PaddleConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    tesseract: SimpleEngineConfig = field(default_factory=SimpleEngineConfig)
    easyocr: SimpleEngineConfig = field(default_factory=SimpleEngineConfig)
    local_vlm: LocalVLMConfig = field(default_factory=LocalVLMConfig)


@dataclass
class PipelineConfig:
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    engines: EnginesConfig = field(default_factory=EnginesConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        """Load config from YAML file and validate."""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        config = cls._parse(raw)
        config._validate()
        return config

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Load config from ENGINE_CONFIG_PATH env var or default location."""
        path = os.environ.get("ENGINE_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
        return cls.from_yaml(path)

    @classmethod
    def _parse(cls, raw: dict[str, Any]) -> "PipelineConfig":
        """Parse raw YAML dict into typed config."""
        pipeline_raw = raw.get("pipeline", {})
        engines_raw = raw.get("engines", {})

        pipeline = PipelineSettings(**{
            k: v for k, v in pipeline_raw.items()
            if k in PipelineSettings.__dataclass_fields__
        })

        pymupdf = PyMuPDFConfig(**engines_raw.get("pymupdf", {}))
        surya_raw = engines_raw.get("surya", {})
        surya = SuryaConfig(**{k: v for k, v in surya_raw.items() if k in SuryaConfig.__dataclass_fields__})
        paddle = PaddleConfig(**engines_raw.get("paddle", {}))

        # Parse VLM config with nested providers and routing rules
        vlm_raw = engines_raw.get("vlm", {})
        vlm_providers = {}
        for name, prov_raw in vlm_raw.get("providers", {}).items():
            vlm_providers[name] = VLMProviderConfig(**prov_raw)

        vlm_routing = {}
        for name, rule_raw in vlm_raw.get("routing_rules", {}).items():
            if isinstance(rule_raw, dict):
                vlm_routing[name] = VLMRoutingRule(**rule_raw)
            else:
                vlm_routing[name] = VLMRoutingRule(primary=str(rule_raw))

        vlm = VLMConfig(
            enabled=vlm_raw.get("enabled", True),
            providers=vlm_providers,
            routing_rules=vlm_routing,
        )

        tesseract = SimpleEngineConfig(**engines_raw.get("tesseract", {}))
        easyocr = SimpleEngineConfig(**engines_raw.get("easyocr", {}))
        local_vlm = LocalVLMConfig(**engines_raw.get("local_vlm", {}))

        return cls(
            pipeline=pipeline,
            engines=EnginesConfig(
                pymupdf=pymupdf,
                surya=surya,
                paddle=paddle,
                vlm=vlm,
                tesseract=tesseract,
                easyocr=easyocr,
                local_vlm=local_vlm,
            ),
        )

    def _validate(self) -> None:
        """Validate config values."""
        p = self.pipeline
        for name in ("confidence_threshold", "handwriting_threshold", "line_confidence_floor"):
            val = getattr(p, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {val}")

        if p.max_vlm_regions < 0:
            raise ValueError(f"max_vlm_regions must be >= 0, got {p.max_vlm_regions}")

        if p.min_region_area < 0:
            raise ValueError(f"min_region_area must be >= 0, got {p.min_region_area}")

        # Check at least one engine is enabled
        e = self.engines
        any_enabled = any([
            e.pymupdf.enabled, e.surya.enabled, e.paddle.enabled,
            e.vlm.enabled, e.tesseract.enabled, e.easyocr.enabled,
            e.local_vlm.enabled,
        ])
        if not any_enabled:
            raise ValueError("At least one engine must be enabled")

        # Warn about VLM providers missing API keys
        if e.vlm.enabled:
            for prov_name, prov in e.vlm.providers.items():
                if prov.api_key_env and not os.environ.get(prov.api_key_env):
                    logger.warning(f"VLM provider '{prov_name}' API key env '{prov.api_key_env}' not set")

            # Validate routing rule providers exist
            for rule_name, rule in e.vlm.routing_rules.items():
                if rule.primary and rule.primary not in e.vlm.providers:
                    logger.warning(f"Routing rule '{rule_name}' references unknown provider '{rule.primary}'")
                for fb in rule.fallback:
                    if fb not in e.vlm.providers:
                        logger.warning(f"Routing rule '{rule_name}' fallback references unknown provider '{fb}'")

    def get_enabled_engines(self) -> list[str]:
        """Return list of enabled engine names."""
        enabled = []
        e = self.engines
        if e.pymupdf.enabled:
            enabled.append("pymupdf")
        if e.surya.enabled:
            enabled.append("surya")
        if e.paddle.enabled:
            enabled.append("paddle")
        if e.vlm.enabled:
            enabled.append("vlm")
        if e.tesseract.enabled:
            enabled.append("tesseract")
        if e.easyocr.enabled:
            enabled.append("easyocr")
        if e.local_vlm.enabled:
            enabled.append("local_vlm")
        return enabled
