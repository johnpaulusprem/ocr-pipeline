"""
Data models and schemas for the healthcare OCR/NLP system
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from enum import Enum

class DocumentType(Enum):
    """Enumeration of supported document types"""
    LAB_REPORT = "lab_report"
    PRESCRIPTION = "prescription"
    DISCHARGE_SUMMARY = "discharge_summary"
    RADIOLOGY_REPORT = "radiology_report"
    CLINICAL_NOTE = "clinical_note"
    CONSULTATION = "consultation"
    INSURANCE_FORM = "insurance_form"
    UNKNOWN = "unknown"

class EntityType(Enum):
    """Medical entity types"""
    MEDICATION = "medication"
    DIAGNOSIS = "diagnosis"
    PROCEDURE = "procedure"
    LAB_VALUE = "lab_value"
    ANATOMY = "anatomy"
    SYMPTOM = "symptom"
    PROVIDER = "provider"
    DATE = "date"
    DOSAGE = "dosage"

@dataclass
class BoundingBox:
    """Represents a bounding box for text location"""
    x: int
    y: int
    width: int
    height: int
    page: int = 1

@dataclass
class ExtractedEntity:
    """Represents an extracted medical entity"""
    text: str
    entity_type: EntityType
    start_pos: int
    end_pos: int
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    bounding_box: Optional[BoundingBox] = None
    umls_cui: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return {
            'text': self.text,
            'type': self.entity_type.value,
            'start': self.start_pos,
            'end': self.end_pos,
            'confidence': self.confidence,
            'metadata': self.metadata,
            'umls_cui': self.umls_cui
        }

@dataclass
class LabValue:
    """Represents a laboratory test result"""
    test_name: str
    value: float
    unit: str
    reference_range: Optional[Tuple[float, float]] = None
    flag: Optional[str] = None  # H, L, N
    collection_date: Optional[datetime] = None
    
    @property
    def is_abnormal(self) -> bool:
        """Check if value is abnormal"""
        if self.flag and self.flag in ['H', 'L']:
            return True
        if self.reference_range:
            return not (self.reference_range[0] <= self.value <= self.reference_range[1])
        return False

@dataclass
class Medication:
    """Represents medication information"""
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None
    duration: Optional[str] = None
    quantity: Optional[int] = None
    refills: Optional[int] = None
    prescriber: Optional[str] = None
    instructions: Optional[str] = None

@dataclass
class OCRResult:
    """Container for OCR processing results"""
    raw_text: str
    pages: List[Dict[str, Any]]
    confidence: float
    processing_time: float
    method: str  # 'OCR' or 'digital_extraction'
    metadata: Dict[str, Any] = field(default_factory=dict)
    tables: List[List[List[str]]] = field(default_factory=list)
    
    @property
    def page_count(self) -> int:
        return len(self.pages)

@dataclass
class NLPResult:
    """Container for NLP processing results"""
    document_type: DocumentType
    entities: Dict[EntityType, List[ExtractedEntity]]
    structured_data: Dict[str, Any]
    confidence: float
    processing_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_entities_by_type(self, entity_type: EntityType) -> List[ExtractedEntity]:
        """Get all entities of a specific type"""
        return self.entities.get(entity_type, [])

@dataclass
class ProcessedDocument:
    """Complete processed document with all results"""
    file_path: str
    document_id: str
    ocr_result: OCRResult
    nlp_result: NLPResult
    total_processing_time: float
    processed_at: datetime = field(default_factory=datetime.now)
    validation_results: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'document_id': self.document_id,
            'file_path': self.file_path,
            'document_type': self.nlp_result.document_type.value,
            'confidence': (self.ocr_result.confidence + self.nlp_result.confidence) / 2,
            'entities': {
                entity_type.value: [e.to_dict() for e in entities]
                for entity_type, entities in self.nlp_result.entities.items()
            },
            'structured_data': self.nlp_result.structured_data,
            'page_count': self.ocr_result.page_count,
            'processing_time': self.total_processing_time,
            'processed_at': self.processed_at.isoformat()
        }

@dataclass
class BatchProcessingResult:
    """Results from batch document processing"""
    documents: List[ProcessedDocument]
    total_documents: int
    successful: int
    failed: int
    duplicates: List[Tuple[str, str, float]]  # doc1_id, doc2_id, similarity
    total_time: float
    average_time_per_doc: float
    
    @property
    def success_rate(self) -> float:
        return (self.successful / self.total_documents * 100) if self.total_documents > 0 else 0