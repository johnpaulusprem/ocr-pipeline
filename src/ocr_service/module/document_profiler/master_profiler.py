"""
Master Document Profiler
Coordinates specialized analyzers to build comprehensive document profiles
"""

import time
from typing import Optional, Dict, Any, List
import numpy as np
from pathlib import Path

from ..profile_models import (
    DocumentProfile, BasicDocumentInfo, AnalysisDepth
)
from .analyzers import (
    QualityAnalyzer, ContentAnalyzer, LanguageAnalyzer,
    GeometryAnalyzer, MedicalAnalyzer, ProcessingAnalyzer
)
from ...shared.image_utils import load_image, image_to_numpy


class MasterProfiler:
    """
    Master coordinator that orchestrates specialized document analyzers
    to build comprehensive document profiles incrementally.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Initialize specialized analyzers
        self.quality_analyzer = QualityAnalyzer(self.config.get("quality", {}))
        self.content_analyzer = ContentAnalyzer(self.config.get("content", {}))
        self.language_analyzer = LanguageAnalyzer(self.config.get("language", {}))
        self.geometry_analyzer = GeometryAnalyzer(self.config.get("geometry", {}))
        self.medical_analyzer = MedicalAnalyzer(self.config.get("medical", {}))
        self.processing_analyzer = ProcessingAnalyzer(self.config.get("processing", {}))
        
        # Analysis configuration
        self.default_depth = AnalysisDepth(self.config.get("default_depth", "standard"))
        self.profiler_version = "2.0.0"
    
    def create_profile(self, image_path: str, 
                      analysis_depth: Optional[AnalysisDepth] = None,
                      components: Optional[List[str]] = None) -> DocumentProfile:
        """
        Create a comprehensive document profile by coordinating specialized analyzers.
        
        Args:
            image_path: Path to the document image
            analysis_depth: Depth of analysis to perform
            components: Specific components to analyze (None = all components)
        
        Returns:
            Complete DocumentProfile with requested analysis components
        """
        start_time = time.time()
        depth = analysis_depth or self.default_depth
        
        # Validate image path
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Create basic document info
        basic_info = self._create_basic_info(image_path)
        
        # Load image once for all analyzers
        image = self._load_image(image_path)
        
        # Initialize profile with basic info
        profile = DocumentProfile(
            basic_info=basic_info,
            analysis_depth=depth,
            profiler_version=self.profiler_version,
            analyzers_used=[]
        )
        
        # Determine which components to analyze
        requested_components = components or self._get_default_components(depth)
        
        # Execute analysis components based on depth and requests
        analyzers_used = []
        
        try:
            if "quality" in requested_components:
                profile.quality = self.quality_analyzer.analyze(image_path, image)
                analyzers_used.append("quality")
            
            if "content" in requested_components:
                profile.content = self.content_analyzer.analyze(image_path, image)
                analyzers_used.append("content")
            
            if "language" in requested_components:
                profile.language = self.language_analyzer.analyze(image_path, image)
                analyzers_used.append("language")
            
            if "geometry" in requested_components:
                profile.geometry = self.geometry_analyzer.analyze(image_path, image)
                analyzers_used.append("geometry")
            
            if "medical" in requested_components:
                profile.medical = self.medical_analyzer.analyze(image_path, image)
                analyzers_used.append("medical")
            
            if "processing" in requested_components:
                # Processing analyzer can use results from other analyzers
                profile_dict = self._profile_to_dict(profile)
                profile.processing = self.processing_analyzer.analyze(
                    image_path, image, profile_dict
                )
                analyzers_used.append("processing")
        
        except Exception as e:
            # Log error but don't fail completely
            print(f"Warning: Analysis component failed: {e}")
        
        # Update profile metadata
        profile.total_analysis_time = time.time() - start_time
        profile.analyzers_used = analyzers_used
        
        return profile
    
    def create_basic_profile(self, image_path: str) -> DocumentProfile:
        """Create a basic profile with essential analysis only"""
        return self.create_profile(
            image_path, 
            analysis_depth=AnalysisDepth.BASIC,
            components=["quality", "content"]
        )
    
    def create_standard_profile(self, image_path: str) -> DocumentProfile:
        """Create a standard profile with balanced analysis"""
        return self.create_profile(
            image_path,
            analysis_depth=AnalysisDepth.STANDARD,
            components=["quality", "content", "geometry", "processing"]
        )
    
    def create_comprehensive_profile(self, image_path: str) -> DocumentProfile:
        """Create a comprehensive profile with all analysis components"""
        return self.create_profile(
            image_path,
            analysis_depth=AnalysisDepth.COMPREHENSIVE,
            components=None  # All components
        )
    
    def create_medical_profile(self, image_path: str) -> DocumentProfile:
        """Create a medical-focused profile"""
        return self.create_profile(
            image_path,
            analysis_depth=AnalysisDepth.DETAILED,
            components=["quality", "content", "medical", "processing"]
        )
    
    def update_profile(self, profile: DocumentProfile, 
                      additional_components: List[str]) -> DocumentProfile:
        """
        Update an existing profile with additional analysis components
        
        Args:
            profile: Existing DocumentProfile to update
            additional_components: List of additional components to analyze
        
        Returns:
            Updated DocumentProfile
        """
        image_path = profile.basic_info.file_path
        image = self._load_image(image_path)
        
        for component in additional_components:
            if component == "quality" and profile.quality is None:
                profile.quality = self.quality_analyzer.analyze(image_path, image)
                profile.analyzers_used.append("quality")
            
            elif component == "content" and profile.content is None:
                profile.content = self.content_analyzer.analyze(image_path, image)
                profile.analyzers_used.append("content")
            
            elif component == "language" and profile.language is None:
                profile.language = self.language_analyzer.analyze(image_path, image)
                profile.analyzers_used.append("language")
            
            elif component == "geometry" and profile.geometry is None:
                profile.geometry = self.geometry_analyzer.analyze(image_path, image)
                profile.analyzers_used.append("geometry")
            
            elif component == "medical" and profile.medical is None:
                profile.medical = self.medical_analyzer.analyze(image_path, image)
                profile.analyzers_used.append("medical")
            
            elif component == "processing" and profile.processing is None:
                profile_dict = self._profile_to_dict(profile)
                profile.processing = self.processing_analyzer.analyze(
                    image_path, image, profile_dict
                )
                profile.analyzers_used.append("processing")
        
        return profile
    
    def validate_profile(self, profile: DocumentProfile) -> Dict[str, Any]:
        """
        Validate profile completeness and consistency
        
        Returns:
            Validation report with issues and recommendations
        """
        issues = []
        recommendations = []
        
        # Check for missing critical components
        if profile.quality is None:
            issues.append("Missing quality analysis - cannot determine processability")
            recommendations.append("Add quality analysis component")
        
        if profile.processing is None:
            issues.append("Missing processing recommendations")
            recommendations.append("Add processing analysis component")
        
        # Check for inconsistencies
        if profile.quality and profile.processing:
            if (profile.quality.quality_level.value == "poor" and 
                profile.processing.confidence_threshold > 0.8):
                issues.append("High confidence threshold for poor quality image")
                recommendations.append("Lower confidence threshold for poor quality images")
        
        # Check completeness based on analysis depth
        expected_components = self._get_default_components(profile.analysis_depth)
        missing_components = []
        
        for component in expected_components:
            if not profile.has_component(component):
                missing_components.append(component)
        
        if missing_components:
            issues.append(f"Missing components for {profile.analysis_depth.value} analysis: {missing_components}")
            recommendations.append(f"Add missing components: {missing_components}")
        
        return {
            "is_valid": len(issues) == 0,
            "completeness": profile.analysis_completeness,
            "issues": issues,
            "recommendations": recommendations,
            "analysis_time": profile.total_analysis_time,
            "analyzers_used": profile.analyzers_used
        }
    
    def _create_basic_info(self, image_path: str) -> BasicDocumentInfo:
        """Create basic document information"""
        path_obj = Path(image_path)
        file_size = path_obj.stat().st_size
        
        # Get image dimensions
        try:
            import cv2
            image = cv2.imread(str(path_obj))
            if image is not None:
                dimensions = (image.shape[1], image.shape[0])  # (width, height)
            else:
                dimensions = (0, 0)
        except Exception:
            dimensions = (0, 0)
        
        return BasicDocumentInfo(
            file_path=str(path_obj),
            image_dimensions=dimensions,
            file_size=file_size
        )
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Load image for analysis"""
        pil_image = load_image(image_path)
        return image_to_numpy(pil_image)
    
    def _get_default_components(self, depth: AnalysisDepth) -> List[str]:
        """Get default components for analysis depth"""
        components_by_depth = {
            AnalysisDepth.BASIC: ["quality", "content"],
            AnalysisDepth.STANDARD: ["quality", "content", "geometry", "processing"],
            AnalysisDepth.DETAILED: ["quality", "content", "language", "geometry", "medical", "processing"],
            AnalysisDepth.COMPREHENSIVE: ["quality", "content", "language", "geometry", "medical", "processing"]
        }
        
        return components_by_depth.get(depth, ["quality", "content", "processing"])
    
    def _profile_to_dict(self, profile: DocumentProfile) -> Dict[str, Any]:
        """Convert profile components to dictionary for processing analyzer"""
        profile_dict = {}
        
        if profile.quality:
            profile_dict["quality"] = {
                "quality_level": profile.quality.quality_level.value,
                "quality_score": profile.quality.quality_score,
                "is_processable": profile.quality.is_processable
            }
        
        if profile.content:
            profile_dict["content"] = {
                "document_type": profile.content.document_type.value,
                "layout_type": profile.content.layout_type.value,
                "handwritten_ratio": profile.content.handwritten_ratio,
                "text_density": profile.content.text_density
            }
        
        if profile.language:
            profile_dict["language"] = {
                "primary_language": profile.language.primary_language,
                "secondary_languages": profile.language.secondary_languages,
                "detected_scripts": profile.language.detected_scripts
            }
        
        if profile.geometry:
            profile_dict["geometry"] = {
                "needs_deskewing": profile.geometry.needs_deskewing,
                "perspective_correction_needed": profile.geometry.perspective_correction_needed,
                "skew_angle": profile.geometry.skew_angle
            }
        
        if profile.medical:
            profile_dict["medical"] = {
                "medical_complexity": profile.medical.medical_complexity,
                "has_medical_forms": profile.medical.has_medical_forms,
                "has_signatures": profile.medical.has_signatures
            }
        
        return profile_dict