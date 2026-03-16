"""
Document Profile Data Models and Enums
Shared data structures for the document profiler component system
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import time

# ============================================================================
# ENUMS
# ============================================================================

class DocumentType(Enum):
    """Types of medical documents."""
    PRESCRIPTION = "prescription"
    LAB_REPORT = "lab_report"
    DISCHARGE_SUMMARY = "discharge_summary"
    FORM = "medical_form"
    UNKNOWN = "unknown"

class LayoutType(Enum):
    """Document layout classifications."""
    STRUCTURED_FORM = "structured_form"
    TABLE_DOMINANT = "table_dominant"
    FREE_TEXT = "free_text"
    MIXED_LAYOUT = "mixed_layout"
    HANDWRITTEN_NOTES = "handwritten_notes"

class QualityLevel(Enum):
    """Image quality levels."""
    EXCELLENT = "excellent"  # >90%
    GOOD = "good"           # 70-90%
    FAIR = "fair"           # 50-70%
    POOR = "poor"           # <50%

class AnalysisDepth(Enum):
    """Depth of analysis performed."""
    BASIC = "basic"         # Fast, essential analysis only
    STANDARD = "standard"   # Balanced analysis
    DETAILED = "detailed"   # Comprehensive analysis
    COMPREHENSIVE = "comprehensive"  # Full analysis with all features

# ============================================================================
# PROFILE COMPONENT DATA CLASSES
# ============================================================================

@dataclass
class BasicDocumentInfo:
    """Basic document information - always required"""
    file_path: str
    image_dimensions: Tuple[int, int]
    file_size: int
    timestamp: float = field(default_factory=time.time)
    analysis_id: str = field(default_factory=lambda: f"doc_{int(time.time() * 1000)}")

@dataclass  
class QualityMetrics:
    """Image quality analysis results"""
    quality_score: float = 0.0  # 0-100
    quality_level: QualityLevel = QualityLevel.POOR
    dpi_estimate: int = 72
    noise_level: float = 0.5
    contrast_ratio: float = 0.5
    sharpness_score: float = 0.5
    brightness_level: float = 0.5
    is_processable: bool = True
    analysis_time: float = 0.0
    
    @property
    def overall_score(self) -> float:
        """Alias for quality_score to maintain compatibility (normalized 0-1)"""
        return self.quality_score / 100.0 if self.quality_score <= 100.0 else self.quality_score
    
    @property  
    def contrast_score(self) -> float:
        """Alias for contrast_ratio to maintain compatibility"""
        return self.contrast_ratio

@dataclass
class ContentAnalysis:
    """Document content analysis results"""
    document_type: DocumentType = DocumentType.UNKNOWN
    layout_type: LayoutType = LayoutType.MIXED_LAYOUT
    handwritten_ratio: float = 0.0  # 0-1
    printed_ratio: float = 1.0      # 0-1
    text_density: float = 0.5       # 0-1
    has_tables: bool = False
    has_forms: bool = False
    has_checkboxes: bool = False
    text_regions_count: int = 0
    analysis_time: float = 0.0

@dataclass
class LanguageProfile:
    """Language and script detection results"""
    detected_scripts: List[str] = field(default_factory=lambda: ["latin"])
    language_complexity: str = "single"  # 'single', 'multi'
    script_confidence: Dict[str, float] = field(default_factory=lambda: {"latin": 0.8})
    primary_language: str = "english"
    secondary_languages: List[str] = field(default_factory=list)
    text_direction: str = "ltr"  # left-to-right, right-to-left
    analysis_time: float = 0.0

@dataclass
class GeometryProfile:
    """Document orientation and geometry analysis"""
    orientation_angle: float = 0.0  # degrees
    is_rotated: bool = False
    needs_deskewing: bool = False
    perspective_correction_needed: bool = False
    rotation_confidence: float = 0.9
    skew_angle: float = 0.0
    page_margins: Tuple[int, int, int, int] = (0, 0, 0, 0)  # top, right, bottom, left
    analysis_time: float = 0.0

@dataclass
class MedicalFeatures:
    """Medical document specific features"""
    has_letterhead: bool = False
    has_stamps_watermarks: bool = False
    has_signatures: bool = False
    has_medical_forms: bool = False
    has_prescription_format: bool = False
    hospital_template_match: Optional[str] = None
    medical_complexity: str = "basic"  # basic, intermediate, complex
    detected_medical_entities: List[str] = field(default_factory=list)
    analysis_time: float = 0.0

@dataclass
class ProcessingRecommendations:
    """OCR processing recommendations"""
    recommended_primary_engine: str = "tesseract"
    recommended_secondary_engine: str = "easyocr"
    # PaddleOCR inactive — kept for future use
    # recommended_tertiary_engine: str = "paddleocr"
    recommended_tertiary_engine: str = "surya"
    preprocessing_requirements: List[str] = field(default_factory=list)
    estimated_processing_time: float = 1.0
    confidence_threshold: float = 0.7
    suggested_psm_mode: int = 6  # Tesseract PSM mode
    language_codes: List[str] = field(default_factory=lambda: ["eng"])
    analysis_time: float = 0.0

# ============================================================================
# COMPOSITE DOCUMENT PROFILE
# ============================================================================

@dataclass
class DocumentProfile:
    """
    Composite document profile that aggregates all analysis components.
    Built incrementally by specialized analyzers coordinated by MasterProfiler.
    """
    # Required: Basic document info (always present)
    basic_info: BasicDocumentInfo
    
    # Optional: Analysis components (populated by specialized analyzers)
    quality: Optional[QualityMetrics] = None
    content: Optional[ContentAnalysis] = None
    language: Optional[LanguageProfile] = None
    geometry: Optional[GeometryProfile] = None
    medical: Optional[MedicalFeatures] = None
    processing: Optional[ProcessingRecommendations] = None
    
    # Metadata
    analysis_depth: AnalysisDepth = AnalysisDepth.BASIC
    total_analysis_time: float = 0.0
    profiler_version: str = "2.0.0"
    analyzers_used: List[str] = field(default_factory=list)
    
    @property
    def is_processable(self) -> bool:
        """Check if document can be processed"""
        if self.quality:
            return self.quality.is_processable
        return True  # Assume processable if no quality analysis
    
    @property
    def analysis_completeness(self) -> float:
        """Return analysis completeness as percentage (0.0-1.0)"""
        components = [self.quality, self.content, self.language, 
                     self.geometry, self.medical, self.processing]
        completed = sum(1 for comp in components if comp is not None)
        return completed / len(components)
    
    # Convenience properties for backward compatibility
    @property
    def quality_level(self) -> QualityLevel:
        """Get quality level - convenience property for engine selector"""
        if self.quality:
            return self.quality.quality_level
        return QualityLevel.POOR  # Conservative default
    
    @property
    def quality_score(self) -> float:
        """Get quality score - convenience property"""
        if self.quality:
            return self.quality.quality_score
        return 50.0  # Conservative default
    
    @property
    def image_dimensions(self) -> Tuple[int, int]:
        """Get image dimensions - convenience property"""
        return self.basic_info.image_dimensions
    
    @property
    def noise_level(self) -> float:
        """Get noise level - convenience property"""
        if self.quality:
            return self.quality.noise_level
        return 0.5  # Default
    
    @property
    def contrast_ratio(self) -> float:
        """Get contrast ratio - convenience property"""
        if self.quality:
            return self.quality.contrast_ratio
        return 0.5  # Default
    
    @property
    def sharpness_score(self) -> float:
        """Get sharpness score - convenience property"""
        if self.quality:
            return self.quality.sharpness_score
        return 0.5  # Default
    
    @property
    def document_type(self) -> DocumentType:
        """Get document type - convenience property"""
        if self.content:
            return self.content.document_type
        return DocumentType.UNKNOWN
    
    @property
    def layout_type(self) -> LayoutType:
        """Get layout type - convenience property"""
        if self.content:
            return self.content.layout_type
        return LayoutType.MIXED_LAYOUT
    
    @property
    def handwritten_ratio(self) -> float:
        """Get handwritten ratio - convenience property"""
        if self.content:
            return self.content.handwritten_ratio
        return 0.0
    
    @property
    def detected_scripts(self) -> List[str]:
        """Get detected scripts - convenience property"""
        if self.language:
            return self.language.detected_scripts
        return ["latin"]
    
    @property
    def script_confidence(self) -> Dict[str, float]:
        """Get script confidence - convenience property"""
        if self.language:
            return self.language.script_confidence
        return {"latin": 0.8}
    
    @property
    def language_complexity(self) -> str:
        """Get language complexity - convenience property"""
        if self.language:
            return self.language.language_complexity
        return "single"
    
    @property
    def needs_deskewing(self) -> bool:
        """Get deskewing need - convenience property"""
        if self.geometry:
            return self.geometry.needs_deskewing
        return False
    
    @property
    def is_rotated(self) -> bool:
        """Get rotation status - convenience property"""
        if self.geometry:
            return self.geometry.is_rotated
        return False
    
    @property
    def perspective_correction_needed(self) -> bool:
        """Get perspective correction need - convenience property"""
        if self.geometry:
            return self.geometry.perspective_correction_needed
        return False
    
    @property
    def has_signatures(self) -> bool:
        """Get signature presence - convenience property"""
        if self.medical:
            return self.medical.has_signatures
        return False
    
    def has_component(self, component_name: str) -> bool:
        """Check if specific analysis component is available"""
        return getattr(self, component_name, None) is not None
    
    def get_engine_recommendation(self) -> str:
        """Get primary OCR engine recommendation"""
        if self.processing:
            return self.processing.recommended_primary_engine
        return "tesseract"  # Default fallback
    
    def get_preprocessing_requirements(self) -> List[str]:
        """Get list of preprocessing requirements"""
        if self.processing:
            return self.processing.preprocessing_requirements
        return []
    
    def summary_dict(self) -> Dict[str, Any]:
        """Return a summary dictionary for logging/debugging"""
        return {
            "file_path": self.basic_info.file_path,
            "analysis_completeness": f"{self.analysis_completeness:.1%}",
            "quality_level": self.quality.quality_level.value if self.quality else "unknown",
            "document_type": self.content.document_type.value if self.content else "unknown",
            "is_processable": self.is_processable,
            "recommended_engine": self.get_engine_recommendation(),
            "analysis_time": f"{self.total_analysis_time:.3f}s",
            "analyzers_used": len(self.analyzers_used)
        }