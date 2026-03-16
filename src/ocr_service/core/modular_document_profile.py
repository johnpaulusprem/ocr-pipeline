"""
Modular Document Profile Architecture
Decomposes the monolithic DocumentProfile into specialized, composable components
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from pathlib import Path
import time

# Keep existing enums
class DocumentType(Enum):
    PRESCRIPTION = "prescription"
    LAB_REPORT = "lab_report"
    DISCHARGE_SUMMARY = "discharge_summary"
    FORM = "medical_form"
    UNKNOWN = "unknown"

class LayoutType(Enum):
    STRUCTURED_FORM = "structured_form"
    TABLE_DOMINANT = "table_dominant"
    FREE_TEXT = "free_text"
    MIXED_LAYOUT = "mixed_layout"
    HANDWRITTEN_NOTES = "handwritten_notes"

class QualityLevel(Enum):
    EXCELLENT = "excellent"  # >90%
    GOOD = "good"           # 70-90%
    FAIR = "fair"           # 50-70%
    POOR = "poor"           # <50%

# ============================================================================
# SPECIALIZED PROFILE COMPONENTS (Each handles one concern)
# ============================================================================

@dataclass
class BasicDocumentInfo:
    """Basic document information - always required"""
    file_path: str
    image_dimensions: Tuple[int, int]
    file_size: int
    timestamp: float = field(default_factory=time.time)

@dataclass  
class QualityMetrics:
    """Image quality analysis - with sensible defaults"""
    quality_score: float = 0.0  # 0-100
    quality_level: QualityLevel = QualityLevel.POOR
    dpi_estimate: int = 72
    noise_level: float = 0.5
    contrast_ratio: float = 0.5
    sharpness_score: float = 0.5
    is_processable: bool = True

@dataclass
class ContentAnalysis:
    """Document content analysis"""
    document_type: DocumentType = DocumentType.UNKNOWN
    layout_type: LayoutType = LayoutType.MIXED_LAYOUT
    handwritten_ratio: float = 0.0  # 0-1
    printed_ratio: float = 1.0      # 0-1
    text_density: float = 0.5       # 0-1

@dataclass
class LanguageProfile:
    """Language and script detection"""
    detected_scripts: List[str] = field(default_factory=lambda: ["latin"])
    language_complexity: str = "single"  # 'single', 'multi'
    script_confidence: Dict[str, float] = field(default_factory=lambda: {"latin": 0.8})
    primary_language: str = "english"

@dataclass
class GeometryProfile:
    """Document orientation and geometry"""
    orientation_angle: float = 0.0  # degrees
    is_rotated: bool = False
    needs_deskewing: bool = False
    perspective_correction_needed: bool = False
    rotation_confidence: float = 0.9

@dataclass
class MedicalFeatures:
    """Medical document specific features"""
    has_letterhead: bool = False
    has_stamps_watermarks: bool = False
    has_signatures: bool = False
    has_medical_forms: bool = False
    hospital_template_match: Optional[str] = None
    medical_complexity: str = "basic"  # basic, intermediate, complex

@dataclass
class ProcessingRecommendations:
    """OCR processing recommendations"""
    recommended_primary_engine: str = "tesseract"
    recommended_secondary_engine: str = "easyocr"
    preprocessing_requirements: List[str] = field(default_factory=list)
    estimated_processing_time: float = 1.0
    confidence_threshold: float = 0.7

@dataclass
class AnalysisMetadata:
    """Analysis metadata and versioning"""
    analysis_time: float = 0.0
    profiler_version: str = "2.0.0"
    analyzers_used: List[str] = field(default_factory=list)
    analysis_depth: str = "basic"  # basic, detailed, comprehensive

# ============================================================================
# COMPOSITIONAL DOCUMENT PROFILE
# ============================================================================

@dataclass
class ModularDocumentProfile:
    """
    Compositional document profile that aggregates specialized components.
    Only requires basic info - all other components are optional and can be built incrementally.
    """
    # Required: Basic document info
    basic_info: BasicDocumentInfo
    
    # Optional: Specialized analysis components
    quality: Optional[QualityMetrics] = None
    content: Optional[ContentAnalysis] = None
    language: Optional[LanguageProfile] = None
    geometry: Optional[GeometryProfile] = None
    medical: Optional[MedicalFeatures] = None
    processing: Optional[ProcessingRecommendations] = None
    metadata: Optional[AnalysisMetadata] = None
    
    @property
    def is_processable(self) -> bool:
        """Check if document can be processed"""
        if self.quality:
            return self.quality.is_processable
        return True  # Assume processable if no quality analysis
    
    @property
    def analysis_completeness(self) -> float:
        """Return analysis completeness as percentage"""
        components = [self.quality, self.content, self.language, self.geometry, 
                     self.medical, self.processing, self.metadata]
        completed = sum(1 for comp in components if comp is not None)
        return completed / len(components)
    
    def has_component(self, component_name: str) -> bool:
        """Check if specific analysis component is available"""
        return getattr(self, component_name) is not None
    
    def get_engine_recommendation(self) -> str:
        """Get OCR engine recommendation"""
        if self.processing:
            return self.processing.recommended_primary_engine
        return "tesseract"  # Default fallback

# ============================================================================
# INCREMENTAL PROFILE BUILDER
# ============================================================================

class DocumentProfileBuilder:
    """
    Builder pattern for incremental document profile construction.
    Allows building profiles step-by-step without requiring all analysis upfront.
    """
    
    def __init__(self, image_path: str):
        # Start with basic info only
        import os
        from PIL import Image
        
        path_obj = Path(image_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
            
        # Get basic file info
        file_size = path_obj.stat().st_size
        
        # Get image dimensions
        try:
            with Image.open(image_path) as img:
                dimensions = img.size  # (width, height)
        except Exception:
            dimensions = (0, 0)
        
        self.basic_info = BasicDocumentInfo(
            file_path=str(path_obj),
            image_dimensions=dimensions,
            file_size=file_size
        )
        
        # Initialize optional components as None
        self._quality = None
        self._content = None
        self._language = None
        self._geometry = None
        self._medical = None
        self._processing = None
        self._metadata = None
        
    def analyze_quality(self, quick: bool = True) -> 'DocumentProfileBuilder':
        """Add quality analysis component"""
        # Simple quality analysis (can be enhanced)
        if quick:
            self._quality = QualityMetrics(
                quality_score=75.0,
                quality_level=QualityLevel.GOOD,
                dpi_estimate=150,
                is_processable=True
            )
        else:
            # TODO: Implement detailed quality analysis
            pass
        return self
        
    def analyze_content(self, document_type: DocumentType = None) -> 'DocumentProfileBuilder':
        """Add content analysis component"""
        self._content = ContentAnalysis(
            document_type=document_type or DocumentType.PRESCRIPTION,
            layout_type=LayoutType.MIXED_LAYOUT,
            text_density=0.7
        )
        return self
        
    def analyze_language(self, primary_language: str = "english") -> 'DocumentProfileBuilder':
        """Add language analysis component"""
        self._language = LanguageProfile(
            primary_language=primary_language,
            detected_scripts=["latin"],
            script_confidence={"latin": 0.9}
        )
        return self
        
    def analyze_geometry(self) -> 'DocumentProfileBuilder':
        """Add geometry analysis component"""
        self._geometry = GeometryProfile(
            orientation_angle=0.0,
            needs_deskewing=False
        )
        return self
        
    def analyze_medical_features(self) -> 'DocumentProfileBuilder':
        """Add medical-specific analysis component"""
        self._medical = MedicalFeatures(
            has_medical_forms=True,
            medical_complexity="basic"
        )
        return self
        
    def recommend_processing(self, 
                           primary_engine: str = "tesseract",
                           secondary_engine: str = "easyocr") -> 'DocumentProfileBuilder':
        """Add processing recommendations component"""
        self._processing = ProcessingRecommendations(
            recommended_primary_engine=primary_engine,
            recommended_secondary_engine=secondary_engine,
            preprocessing_requirements=["deskewing", "enhancement"]
        )
        return self
        
    def add_metadata(self, analyzers_used: List[str] = None) -> 'DocumentProfileBuilder':
        """Add analysis metadata component"""
        self._metadata = AnalysisMetadata(
            analysis_time=time.time(),
            analyzers_used=analyzers_used or ["basic"],
            analysis_depth="basic"
        )
        return self
        
    def build(self) -> ModularDocumentProfile:
        """Build the final modular document profile"""
        return ModularDocumentProfile(
            basic_info=self.basic_info,
            quality=self._quality,
            content=self._content,
            language=self._language,
            geometry=self._geometry,
            medical=self._medical,
            processing=self._processing,
            metadata=self._metadata
        )

# ============================================================================
# CONVENIENCE FACTORY METHODS
# ============================================================================

def create_basic_profile(image_path: str) -> ModularDocumentProfile:
    """Create a basic profile with minimal analysis"""
    return (DocumentProfileBuilder(image_path)
            .analyze_quality(quick=True)
            .analyze_content()
            .build())

def create_comprehensive_profile(image_path: str, 
                                document_type: DocumentType = DocumentType.PRESCRIPTION) -> ModularDocumentProfile:
    """Create a comprehensive profile with all analysis components"""
    return (DocumentProfileBuilder(image_path)
            .analyze_quality(quick=False)
            .analyze_content(document_type)
            .analyze_language()
            .analyze_geometry()
            .analyze_medical_features()
            .recommend_processing()
            .add_metadata(["quality", "content", "language", "geometry", "medical"])
            .build())

def create_prescription_profile(image_path: str) -> ModularDocumentProfile:
    """Create a prescription-optimized profile"""
    return (DocumentProfileBuilder(image_path)
            .analyze_quality()
            .analyze_content(DocumentType.PRESCRIPTION)
            .analyze_medical_features()
            .recommend_processing("tesseract", "easyocr")
            .build())