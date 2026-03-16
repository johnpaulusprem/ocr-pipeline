"""
Configuration System for OCR Orchestrator
Manages engine selection rules, thresholds, and system settings
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import yaml
from enum import Enum


class LogLevel(Enum):
    """Logging levels"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass
class EngineRuleCondition:
    """Condition for engine selection rule"""
    attribute: str  # e.g., 'quality.overall_score', 'content.detected_scripts'
    operator: str  # 'eq', 'ne', 'gt', 'ge', 'lt', 'le', 'in', 'not_in', 'contains', 'regex'
    value: Union[str, int, float, List[Any]]
    weight: float = 1.0  # Weight of this condition in rule evaluation


@dataclass
class EngineSelectionRule:
    """Rule for engine selection"""
    name: str
    description: str
    priority: int  # Lower number = higher priority
    conditions: List[EngineRuleCondition]
    primary_engines: List[str]
    secondary_engines: List[str] = field(default_factory=list)
    fallback_engines: List[str] = field(default_factory=list)
    confidence_bonus: float = 0.0  # Bonus added to confidence prediction
    enabled: bool = True


@dataclass
class ThresholdConfig:
    """Configuration for confidence thresholds"""
    primary_confidence_threshold: float = 0.85
    secondary_confidence_threshold: float = 0.70
    tertiary_confidence_threshold: float = 0.50
    validation_threshold: float = 0.60
    auto_retry_threshold: float = 0.30
    human_review_threshold: float = 0.40


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing options"""
    enable_auto_preprocessing: bool = True
    enable_skew_correction: bool = True
    enable_noise_reduction: bool = True
    enable_contrast_enhancement: bool = True
    enable_sharpening: bool = True
    skew_angle_threshold: float = 1.0  # degrees
    noise_level_threshold: float = 0.3
    contrast_threshold: float = 0.6
    sharpness_threshold: float = 0.6
    max_preprocessing_time: float = 30.0  # seconds


@dataclass
class EngineConfig:
    """Configuration for individual OCR engines"""
    enabled: bool = True
    timeout: float = 120.0  # seconds
    max_memory_mb: int = 1024
    max_retries: int = 2
    parameters: Dict[str, Any] = field(default_factory=dict)
    quality_weight: float = 1.0  # Weight in quality scoring


@dataclass
class LearningConfig:
    """Configuration for adaptive learning system"""
    enabled: bool = True
    min_samples_for_learning: int = 10
    learning_rate: float = 0.1
    confidence_prediction_window: int = 100
    performance_decay_factor: float = 0.95
    auto_cleanup_days: int = 90
    export_learning_data: bool = False
    learning_data_export_interval_hours: int = 24


@dataclass
class ValidationConfig:
    """Configuration for medical validation"""
    enabled: bool = True
    min_confidence_threshold: float = 0.6
    critical_error_threshold: float = 0.3
    major_error_threshold: float = 0.5
    enable_spell_checking: bool = True
    enable_medical_entity_validation: bool = True
    enable_format_validation: bool = True
    custom_medical_dictionaries: List[str] = field(default_factory=list)


@dataclass
class MonitoringConfig:
    """Configuration for performance monitoring"""
    enabled: bool = True
    metrics_collection_interval: float = 60.0  # seconds
    max_metrics_history: int = 10000
    enable_alerts: bool = True
    alert_thresholds: Dict[str, float] = field(default_factory=dict)
    dashboard_refresh_interval: float = 5.0  # seconds


@dataclass
class ParallelProcessingConfig:
    """Configuration for parallel processing"""
    max_parallel_workers: int = 4
    enable_multiprocessing: bool = False
    task_timeout: float = 300.0  # seconds
    queue_timeout: float = 30.0  # seconds
    resource_monitoring_interval: float = 1.0  # seconds
    memory_limit_mb: Optional[int] = None
    cpu_limit_percent: Optional[int] = None


class OrchestratorConfig:
    """
    Comprehensive configuration manager for OCR Orchestrator
    Handles loading, validation, and management of all configuration settings
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager"""
        
        # Core settings
        self.config_path = Path(config_path) if config_path else None
        self.config_version = "1.0.0"
        
        # Initialize default configurations
        self._init_default_config()
        
        # Load configuration from file if provided
        if self.config_path and self.config_path.exists():
            self.load_config()
        
        # Setup logging
        self.logger = logging.getLogger("OrchestratorConfig")
        self.logger.setLevel(getattr(logging, self.log_level.value))

    def _init_default_config(self):
        """Initialize default configuration values"""
        
        # System settings
        self.log_level = LogLevel.INFO
        self.debug_mode = False
        self.enable_performance_profiling = False
        
        # Core thresholds
        self.thresholds = ThresholdConfig()
        
        # Preprocessing settings
        self.preprocessing = PreprocessingConfig()
        
        # Engine configurations
        self.engines = {
            'tesseract': EngineConfig(
                enabled=True,
                timeout=120.0,
                parameters={
                    'oem': 1,
                    'psm': 6,
                    'config': '--oem 1 --psm 6'
                },
                quality_weight=1.0
            ),
            'easyocr': EngineConfig(
                enabled=True,
                timeout=180.0,
                parameters={
                    'detail': 1,
                    'batch_size': 1
                },
                quality_weight=0.9
            ),
            'surya': EngineConfig(
                enabled=True,
                timeout=240.0,
                parameters={
                    'detect_layout': True,
                    'reading_order': True
                },
                quality_weight=0.8
            )
        }
        
        # Engine selection rules
        self.selection_rules = [
            # High quality English documents
            EngineSelectionRule(
                name="high_quality_english",
                description="High quality English prescription documents",
                priority=1,
                conditions=[
                    EngineRuleCondition('quality.overall_score', 'ge', 0.8),
                    EngineRuleCondition('content.detected_scripts', 'contains', 'english')
                ],
                primary_engines=['tesseract'],
                secondary_engines=['easyocr'],
                fallback_engines=['surya']
            ),

            # Low quality or blurry documents
            EngineSelectionRule(
                name="low_quality_documents",
                description="Low quality or blurry documents",
                priority=2,
                conditions=[
                    EngineRuleCondition('quality.overall_score', 'lt', 0.6)
                ],
                primary_engines=['easyocr', 'surya'],
                secondary_engines=['tesseract'],
                confidence_bonus=-0.1
            ),

            # Multilingual documents
            EngineSelectionRule(
                name="multilingual_documents",
                description="Documents with multiple languages/scripts",
                priority=3,
                conditions=[
                    EngineRuleCondition('content.detected_scripts', 'gt', 1)
                ],
                primary_engines=['easyocr'],
                secondary_engines=['tesseract', 'surya']
            ),

            # Handwritten or cursive text
            EngineSelectionRule(
                name="handwritten_text",
                description="Documents containing handwritten text",
                priority=4,
                conditions=[
                    EngineRuleCondition('content.text_complexity', 'ge', 7.0)
                ],
                primary_engines=['surya'],
                secondary_engines=['easyocr'],
                fallback_engines=['tesseract']
            ),

            # Small text or high DPI
            EngineSelectionRule(
                name="small_text_high_dpi",
                description="Documents with small text or high DPI",
                priority=5,
                conditions=[
                    EngineRuleCondition('geometry.dimensions.0', 'gt', 2000),  # width > 2000px
                    EngineRuleCondition('content.estimated_text_amount', 'gt', 0.8)
                ],
                primary_engines=['tesseract'],
                secondary_engines=['easyocr', 'surya']
            ),

            # Default fallback rule
            EngineSelectionRule(
                name="default_fallback",
                description="Default rule for unmatched documents",
                priority=999,
                conditions=[],  # No conditions - always matches
                primary_engines=['tesseract'],
                secondary_engines=['easyocr'],
                fallback_engines=['surya']
            )
        ]
        
        # Learning system configuration
        self.learning = LearningConfig()
        
        # Validation configuration
        self.validation = ValidationConfig()
        
        # Monitoring configuration
        self.monitoring = MonitoringConfig(
            alert_thresholds={
                'success_rate': 0.8,
                'average_confidence': 0.7,
                'processing_time': 300.0,
                'memory_usage_mb': 2048,
                'error_rate': 0.1
            }
        )
        
        # Parallel processing configuration
        self.parallel_processing = ParallelProcessingConfig()

    def load_config(self, config_path: Optional[str] = None) -> bool:
        """
        Load configuration from file
        
        Args:
            config_path: Path to configuration file (overrides instance path)
            
        Returns:
            True if loaded successfully, False otherwise
        """
        
        path = Path(config_path) if config_path else self.config_path
        if not path or not path.exists():
            self.logger.warning(f"Configuration file not found: {path}")
            return False
        
        try:
            # Determine file format
            if path.suffix.lower() in ['.yml', '.yaml']:
                with open(path, 'r', encoding='utf-8') as f:
                    config_data = yaml.safe_load(f)
            elif path.suffix.lower() == '.json':
                with open(path, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)
            else:
                self.logger.error(f"Unsupported configuration file format: {path.suffix}")
                return False
            
            # Apply configuration
            self._apply_config_data(config_data)
            
            self.logger.info(f"Configuration loaded from: {path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load configuration from {path}: {e}")
            return False

    def save_config(self, config_path: Optional[str] = None, format: str = 'yaml') -> bool:
        """
        Save current configuration to file
        
        Args:
            config_path: Path to save configuration (overrides instance path)
            format: File format ('yaml' or 'json')
            
        Returns:
            True if saved successfully, False otherwise
        """
        
        path = Path(config_path) if config_path else self.config_path
        if not path:
            self.logger.error("No configuration file path specified")
            return False
        
        try:
            # Ensure directory exists
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # Prepare configuration data
            config_data = self._export_config_data()
            
            # Save in specified format
            if format.lower() == 'yaml':
                if not path.suffix:
                    path = path.with_suffix('.yaml')
                with open(path, 'w', encoding='utf-8') as f:
                    yaml.dump(config_data, f, default_flow_style=False, indent=2)
            elif format.lower() == 'json':
                if not path.suffix:
                    path = path.with_suffix('.json')
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(config_data, f, indent=2, ensure_ascii=False)
            else:
                self.logger.error(f"Unsupported configuration format: {format}")
                return False
            
            self.logger.info(f"Configuration saved to: {path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save configuration to {path}: {e}")
            return False

    def _apply_config_data(self, config_data: Dict[str, Any]):
        """Apply configuration data to instance"""
        
        # System settings
        if 'system' in config_data:
            system_config = config_data['system']
            self.log_level = LogLevel(system_config.get('log_level', self.log_level.value))
            self.debug_mode = system_config.get('debug_mode', self.debug_mode)
            self.enable_performance_profiling = system_config.get('enable_performance_profiling', self.enable_performance_profiling)
        
        # Thresholds
        if 'thresholds' in config_data:
            threshold_data = config_data['thresholds']
            for key, value in threshold_data.items():
                if hasattr(self.thresholds, key):
                    setattr(self.thresholds, key, value)
        
        # Preprocessing
        if 'preprocessing' in config_data:
            preprocess_data = config_data['preprocessing']
            for key, value in preprocess_data.items():
                if hasattr(self.preprocessing, key):
                    setattr(self.preprocessing, key, value)
        
        # Engines
        if 'engines' in config_data:
            engines_data = config_data['engines']
            for engine_name, engine_config in engines_data.items():
                if engine_name in self.engines:
                    # Update existing engine config
                    for key, value in engine_config.items():
                        if hasattr(self.engines[engine_name], key):
                            setattr(self.engines[engine_name], key, value)
                else:
                    # Create new engine config
                    self.engines[engine_name] = EngineConfig(**engine_config)
        
        # Selection rules
        if 'selection_rules' in config_data:
            rules_data = config_data['selection_rules']
            self.selection_rules = []
            for rule_data in rules_data:
                conditions = []
                for cond_data in rule_data.get('conditions', []):
                    conditions.append(EngineRuleCondition(**cond_data))
                
                rule = EngineSelectionRule(
                    name=rule_data['name'],
                    description=rule_data['description'],
                    priority=rule_data['priority'],
                    conditions=conditions,
                    primary_engines=rule_data['primary_engines'],
                    secondary_engines=rule_data.get('secondary_engines', []),
                    fallback_engines=rule_data.get('fallback_engines', []),
                    confidence_bonus=rule_data.get('confidence_bonus', 0.0),
                    enabled=rule_data.get('enabled', True)
                )
                self.selection_rules.append(rule)
            
            # Sort rules by priority
            self.selection_rules.sort(key=lambda r: r.priority)
        
        # Learning system
        if 'learning' in config_data:
            learning_data = config_data['learning']
            for key, value in learning_data.items():
                if hasattr(self.learning, key):
                    setattr(self.learning, key, value)
        
        # Validation
        if 'validation' in config_data:
            validation_data = config_data['validation']
            for key, value in validation_data.items():
                if hasattr(self.validation, key):
                    setattr(self.validation, key, value)
        
        # Monitoring
        if 'monitoring' in config_data:
            monitoring_data = config_data['monitoring']
            for key, value in monitoring_data.items():
                if hasattr(self.monitoring, key):
                    setattr(self.monitoring, key, value)
        
        # Parallel processing
        if 'parallel_processing' in config_data:
            parallel_data = config_data['parallel_processing']
            for key, value in parallel_data.items():
                if hasattr(self.parallel_processing, key):
                    setattr(self.parallel_processing, key, value)

    def _export_config_data(self) -> Dict[str, Any]:
        """Export current configuration as dictionary"""
        
        return {
            'config_version': self.config_version,
            'system': {
                'log_level': self.log_level.value,
                'debug_mode': self.debug_mode,
                'enable_performance_profiling': self.enable_performance_profiling
            },
            'thresholds': asdict(self.thresholds),
            'preprocessing': asdict(self.preprocessing),
            'engines': {
                name: asdict(config) for name, config in self.engines.items()
            },
            'selection_rules': [
                {
                    'name': rule.name,
                    'description': rule.description,
                    'priority': rule.priority,
                    'conditions': [asdict(cond) for cond in rule.conditions],
                    'primary_engines': rule.primary_engines,
                    'secondary_engines': rule.secondary_engines,
                    'fallback_engines': rule.fallback_engines,
                    'confidence_bonus': rule.confidence_bonus,
                    'enabled': rule.enabled
                }
                for rule in self.selection_rules
            ],
            'learning': asdict(self.learning),
            'validation': asdict(self.validation),
            'monitoring': asdict(self.monitoring),
            'parallel_processing': asdict(self.parallel_processing)
        }

    def get_engine_config(self, engine_name: str) -> Optional[EngineConfig]:
        """Get configuration for specific engine"""
        return self.engines.get(engine_name)

    def update_engine_config(self, engine_name: str, config: EngineConfig):
        """Update configuration for specific engine"""
        self.engines[engine_name] = config

    def add_selection_rule(self, rule: EngineSelectionRule):
        """Add a new engine selection rule"""
        self.selection_rules.append(rule)
        self.selection_rules.sort(key=lambda r: r.priority)

    def remove_selection_rule(self, rule_name: str) -> bool:
        """Remove an engine selection rule"""
        for i, rule in enumerate(self.selection_rules):
            if rule.name == rule_name:
                del self.selection_rules[i]
                return True
        return False

    def get_selection_rule(self, rule_name: str) -> Optional[EngineSelectionRule]:
        """Get a specific selection rule"""
        for rule in self.selection_rules:
            if rule.name == rule_name:
                return rule
        return None

    def update_threshold(self, threshold_name: str, value: float) -> bool:
        """Update a confidence threshold"""
        if hasattr(self.thresholds, threshold_name):
            setattr(self.thresholds, threshold_name, value)
            return True
        return False

    def validate_config(self) -> List[str]:
        """
        Validate current configuration
        
        Returns:
            List of validation errors (empty if valid)
        """
        
        errors = []
        
        # Validate thresholds
        if self.thresholds.primary_confidence_threshold < self.thresholds.secondary_confidence_threshold:
            errors.append("Primary threshold must be >= secondary threshold")
        
        if self.thresholds.secondary_confidence_threshold < self.thresholds.tertiary_confidence_threshold:
            errors.append("Secondary threshold must be >= tertiary threshold")
        
        # Validate engine configurations
        for engine_name, engine_config in self.engines.items():
            if engine_config.timeout <= 0:
                errors.append(f"Engine {engine_name} timeout must be positive")
            
            if engine_config.max_memory_mb <= 0:
                errors.append(f"Engine {engine_name} max_memory_mb must be positive")
        
        # Validate selection rules
        rule_names = set()
        for rule in self.selection_rules:
            if rule.name in rule_names:
                errors.append(f"Duplicate rule name: {rule.name}")
            rule_names.add(rule.name)
            
            if not rule.primary_engines:
                errors.append(f"Rule {rule.name} must have at least one primary engine")
            
            # Check that referenced engines exist
            all_engines = rule.primary_engines + rule.secondary_engines + rule.fallback_engines
            for engine_name in all_engines:
                if engine_name not in self.engines:
                    errors.append(f"Rule {rule.name} references unknown engine: {engine_name}")
        
        # Validate parallel processing config
        if self.parallel_processing.max_parallel_workers <= 0:
            errors.append("max_parallel_workers must be positive")
        
        return errors

    def get_active_engines(self) -> List[str]:
        """Get list of enabled engines"""
        return [name for name, config in self.engines.items() if config.enabled]

    def get_config_summary(self) -> Dict[str, Any]:
        """Get a summary of current configuration"""
        
        active_engines = self.get_active_engines()
        validation_errors = self.validate_config()
        
        return {
            'config_version': self.config_version,
            'active_engines': active_engines,
            'total_selection_rules': len(self.selection_rules),
            'enabled_selection_rules': len([r for r in self.selection_rules if r.enabled]),
            'primary_threshold': self.thresholds.primary_confidence_threshold,
            'secondary_threshold': self.thresholds.secondary_confidence_threshold,
            'tertiary_threshold': self.thresholds.tertiary_confidence_threshold,
            'max_parallel_workers': self.parallel_processing.max_parallel_workers,
            'learning_enabled': self.learning.enabled,
            'validation_enabled': self.validation.enabled,
            'monitoring_enabled': self.monitoring.enabled,
            'validation_errors': validation_errors,
            'is_valid': len(validation_errors) == 0
        }

    def create_default_config_file(self, file_path: str = "orchestrator_config.yaml") -> bool:
        """Create a default configuration file"""
        
        try:
            config_path = Path(file_path)
            self.config_path = config_path
            return self.save_config(format='yaml')
        except Exception as e:
            self.logger.error(f"Failed to create default config file: {e}")
            return False

    # Convenience properties
    @property
    def primary_confidence_threshold(self) -> float:
        return self.thresholds.primary_confidence_threshold

    @property
    def secondary_confidence_threshold(self) -> float:
        return self.thresholds.secondary_confidence_threshold

    @property
    def tertiary_confidence_threshold(self) -> float:
        return self.thresholds.tertiary_confidence_threshold

    @property
    def max_parallel_workers(self) -> int:
        return self.parallel_processing.max_parallel_workers

    def __str__(self) -> str:
        summary = self.get_config_summary()
        return f"OrchestratorConfig(engines={summary['active_engines']}, rules={summary['total_selection_rules']}, valid={summary['is_valid']})"