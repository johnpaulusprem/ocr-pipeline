"""
Configuration management for the healthcare OCR/NLP system
"""

from dataclasses import dataclass
from typing import Optional, Any, Dict
import os
import yaml
from pathlib import Path
try:
    from dotenv import load_dotenv
    # Load environment variables
    load_dotenv()
except ImportError:
    # dotenv is optional for basic functionality
    pass

from .security import validate_path

@dataclass
class OCRConfig:
    """OCR configuration settings"""
    tesseract_config: str
    languages: list
    target_dpi: int
    denoise: bool
    deskew: bool
    threshold_method: str
    max_workers: int
    use_cpu_percent: float

@dataclass
class NLPConfig:
    """NLP configuration settings"""
    ner_model: str
    classifier_model: str
    embeddings_model: str
    spacy_model: str
    max_text_length: int
    batch_size: int
    use_gpu: bool

@dataclass
class MemoryConfig:
    """Memory management configuration"""
    max_usage_gb: float
    warning_threshold: float
    gc_interval: int

@dataclass
class APIConfig:
    """API configuration settings"""
    host: str
    port: int
    cors_origins: list
    max_upload_size_mb: int

class ConfigManager:
    """Manages application configuration"""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self.load_config()
    
    def load_config(self, config_path: Optional[str] = None):
        """Load configuration from YAML file"""
        if config_path is None:
            config_path = os.getenv('CONFIG_PATH', 'config.yaml')
        
        config_file = Path(config_path)
        
        # Validate path for security
        try:
            config_file = validate_path(config_file, operation="read")
        except (ValueError, PermissionError, FileNotFoundError) as e:
            # If validation fails, ensure it's in a safe location
            logger.warning(f"Config path validation failed: {e}")
            safe_dir = Path(__file__).parent.parent
            config_file = safe_dir / Path(config_path).name
        
        if not config_file.exists():
            import logging
            logging.getLogger(__name__).warning(f"Configuration file not found: {config_path}. Using defaults.")
            self._config = {}
            return
        
        with open(config_file, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
        
        # Override with environment variables if present
        self._override_with_env()
        
        # Create required directories
        self._create_directories()
        
        # Initialize configuration objects
        self._init_configs()
    
    def _override_with_env(self):
        """Override configuration with environment variables"""
        # Example: OCR_MAX_WORKERS environment variable overrides ocr.parallel.max_workers
        env_mappings = {
            'OCR_MAX_WORKERS': ('ocr', 'parallel', 'max_workers'),
            'NLP_BATCH_SIZE': ('nlp', 'processing', 'batch_size'),
            'API_PORT': ('api', 'port'),
            'MEMORY_MAX_GB': ('memory', 'max_usage_gb')
        }
        
        for env_key, config_path in env_mappings.items():
            env_value = os.getenv(env_key)
            if env_value:
                self._set_nested_config(config_path, env_value)
    
    def _set_nested_config(self, path: tuple, value: Any):
        """Set nested configuration value"""
        config = self._config
        for key in path[:-1]:
            config = config[key]
        
        # Type conversion
        if isinstance(config[path[-1]], int):
            value = int(value)
        elif isinstance(config[path[-1]], float):
            value = float(value)
        elif isinstance(config[path[-1]], bool):
            value = value.lower() in ('true', '1', 'yes')
        
        config[path[-1]] = value
    
    def _create_directories(self):
        """Create required directories"""
        paths = self._config.get('paths', {})
        for key, path in paths.items():
            Path(path).mkdir(parents=True, exist_ok=True)
    
    def _init_configs(self):
        """Initialize configuration dataclasses"""
        ocr_cfg = self._config['ocr']
        self.ocr = OCRConfig(
            tesseract_config=ocr_cfg['tesseract']['config'],
            languages=ocr_cfg['tesseract']['languages'],
            target_dpi=ocr_cfg['preprocessing']['target_dpi'],
            denoise=ocr_cfg['preprocessing']['denoise'],
            deskew=ocr_cfg['preprocessing']['deskew'],
            threshold_method=ocr_cfg['preprocessing']['threshold_method'],
            max_workers=ocr_cfg['parallel']['max_workers'],
            use_cpu_percent=ocr_cfg['parallel']['use_cpu_percent']
        )
        
        nlp_cfg = self._config['nlp']
        self.nlp = NLPConfig(
            ner_model=nlp_cfg['models']['ner_model'],
            classifier_model=nlp_cfg['models']['classifier_model'],
            embeddings_model=nlp_cfg['models']['embeddings_model'],
            spacy_model=nlp_cfg['models']['spacy_model'],
            max_text_length=nlp_cfg['processing']['max_text_length'],
            batch_size=nlp_cfg['processing']['batch_size'],
            use_gpu=nlp_cfg['processing']['use_gpu']
        )
        
        mem_cfg = self._config['memory']
        self.memory = MemoryConfig(
            max_usage_gb=mem_cfg['max_usage_gb'],
            warning_threshold=mem_cfg['warning_threshold'],
            gc_interval=mem_cfg['gc_interval']
        )
        
        api_cfg = self._config['api']
        self.api = APIConfig(
            host=api_cfg['host'],
            port=api_cfg['port'],
            cors_origins=api_cfg['cors_origins'],
            max_upload_size_mb=api_cfg['max_upload_size_mb']
        )
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot notation key"""
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    @property
    def paths(self) -> Dict[str, str]:
        """Get all configured paths"""
        return self._config.get('paths', {})

# Global configuration instance
config = ConfigManager()