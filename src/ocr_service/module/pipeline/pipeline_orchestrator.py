"""
Main pipeline orchestrator that coordinates OCR and NLP processing
"""

import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
import json
from ...core.io_utils import atomic_write_json
from ...core.security import validate_path
from datetime import datetime
import cv2

from ...core.models import (
    ProcessedDocument,
    OCRResult,
    NLPResult,
    DocumentType,
    BatchProcessingResult
)
from ...core.config import config
from ...core.exceptions import PipelineException

from ..extraction.pdf_handler import PDFHandler
from ..extraction.text_extractor import TextExtractor
from ...core.image_preprocessor_advanced import AdvancedImagePreprocessor as ImagePreprocessor
from ..extraction.table_extractor import TableExtractor
from ..medical.entity_extractor import EntityExtractor
from ..medical.document_classifier import DocumentClassifier
from ..processors.lab_report_processor import LabReportProcessor
from ..processors.prescription_processor import PrescriptionProcessor
from ..processors.discharge_processor import DischargeProcessor
from ..processors.radiology_processor import RadiologyProcessor

logger = logging.getLogger(__name__)

class HealthcarePipelineOrchestrator:
    """
    Main orchestrator for the healthcare document processing pipeline
    Coordinates OCR, NLP, and specialized processors
    """
    
    def __init__(self):
        """Initialize pipeline components"""
        self.config = config
        
        # Initialize OCR components
        self.pdf_handler = PDFHandler()
        self.text_extractor = TextExtractor()
        self.preprocessor = ImagePreprocessor()
        self.table_extractor = TableExtractor()
        
        # Initialize NLP components
        self.entity_extractor = EntityExtractor()
        self.document_classifier = DocumentClassifier()
        # Note: This will be created in Phase 2
        # self.medical_validator = MedicalValidator()
        
        # Initialize specialized processors
        self.processors = {
            DocumentType.LAB_REPORT: LabReportProcessor(),
            DocumentType.PRESCRIPTION: PrescriptionProcessor(),
            DocumentType.DISCHARGE_SUMMARY: DischargeProcessor(),
            DocumentType.RADIOLOGY_REPORT: RadiologyProcessor()
        }
        
        # Initialize utilities
        # Note: These will be created in Phase 2
        # self.cache_manager = CacheManager()
        # self.memory_manager = MemoryManager()
        # self.similarity_analyzer = SimilarityAnalyzer()
        
        # Statistics tracking
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'total_time': 0
        }
    
    def process_document(
        self,
        file_path: str,
        use_cache: bool = True,
        validate: bool = True
    ) -> ProcessedDocument:
        """
        Process a single document through the complete pipeline using temporary directory for safety
        
        Args:
            file_path: Path to the document file
            use_cache: Whether to use cached results
            validate: Whether to validate medical terms
            
        Returns:
            ProcessedDocument with complete results
        """
        from ...core.io_utils import temp_directory
        
        start_time = time.time()
        document_id = str(uuid.uuid4())
        
        try:
            logger.info(f"Processing document: {file_path} (ID: {document_id})")
            
            # Use temporary directory for any intermediate processing
            with temp_directory(prefix=f"doc_proc_{document_id[:8]}_") as temp_dir:
                # Check cache (when implemented)
                # if use_cache:
                #     cached = self.cache_manager.get(file_path)
                #     if cached:
                #         logger.info(f"Using cached result for {file_path}")
                #         return cached
                
                # Check memory (when implemented)
                # self.memory_manager.check_memory()
                
                # Stage 1: OCR Processing
                ocr_result = self._perform_ocr(file_path, temp_dir)
                
                # Stage 1.5: Table Extraction (if tables detected)
                table_data = self._extract_tables(file_path, ocr_result, temp_dir)
            
            # Stage 2: Document Classification
            classification_result = self.document_classifier.classify(ocr_result.raw_text)
            doc_type = classification_result.get('document_type', DocumentType.UNKNOWN)
            classification_confidence = classification_result.get('confidence', 0.0)
            logger.info(f"Document classified as: {doc_type.value} (confidence: {classification_confidence:.2f})")
            
            # Stage 3: Entity Extraction
            entities = self.entity_extractor.extract(ocr_result.raw_text)
            
            # Stage 4: Specialized Processing
            structured_data = self._process_by_type(
                ocr_result.raw_text,
                doc_type,
                entities
            )
            
            # Stage 5: Validation (basic for now)
            validation_results = {}
            if validate:
                validation_results = self._basic_validation(entities, structured_data)
            
            # Create NLP result
            nlp_result = NLPResult(
                document_type=doc_type,
                entities=entities,
                structured_data=structured_data,
                confidence=self._calculate_nlp_confidence(entities),
                processing_time=time.time() - start_time,
                metadata={'validation': validation_results, 'extracted_tables': table_data}
            )
            
            # Create final processed document
            processed_doc = ProcessedDocument(
                file_path=file_path,
                document_id=document_id,
                ocr_result=ocr_result,
                nlp_result=nlp_result,
                total_processing_time=time.time() - start_time,
                validation_results=validation_results
            )
            
            # Cache result (when implemented)
            # if use_cache:
            #     self.cache_manager.set(file_path, processed_doc)
            
            # Update statistics
            self._update_stats(True, time.time() - start_time)
            
            logger.info(f"Document processed successfully in {processed_doc.total_processing_time:.2f}s")
            
            return processed_doc
            
        except Exception as e:
            self._update_stats(False, time.time() - start_time)
            logger.error(f"Pipeline failed for {file_path}: {str(e)}")
            raise PipelineException(f"Processing failed: {str(e)}")
    
    def process_batch(
        self,
        file_paths: List[str],
        parallel: bool = True,
        find_duplicates: bool = True
    ) -> BatchProcessingResult:
        """
        Process multiple documents
        
        Args:
            file_paths: List of document file paths
            parallel: Whether to process in parallel
            find_duplicates: Whether to detect duplicate documents
            
        Returns:
            BatchProcessingResult with all results
        """
        start_time = time.time()
        results = []
        failed_docs = []
        
        logger.info(f"Starting batch processing of {len(file_paths)} documents")
        
        for file_path in file_paths:
            try:
                result = self.process_document(file_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {str(e)}")
                failed_docs.append(file_path)
        
        # Find duplicates (basic implementation for now)
        duplicates = []
        if find_duplicates and len(results) > 1:
            duplicates = self._find_duplicates_simple(results)
        
        # Create batch result
        batch_result = BatchProcessingResult(
            documents=results,
            total_documents=len(file_paths),
            successful=len(results),
            failed=len(failed_docs),
            duplicates=duplicates,
            total_time=time.time() - start_time,
            average_time_per_doc=(time.time() - start_time) / len(file_paths) if file_paths else 0
        )
        
        logger.info(f"Batch processing complete: {batch_result.successful}/{batch_result.total_documents} successful")
        
        return batch_result
    
    def _perform_ocr(self, file_path: str, temp_dir: Optional[Path] = None) -> OCRResult:
        """Perform OCR on document"""
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.pdf':
            return self.pdf_handler.process_pdf(file_path)
        else:
            # Handle image files
            image = cv2.imread(str(file_path))
            preprocessed = self.preprocessor.preprocess(image)
            
            text = self.text_extractor.extract_text(preprocessed)
            confidence = self.text_extractor.calculate_confidence(preprocessed)
            
            return OCRResult(
                raw_text=text,
                pages=[{'page_num': 1, 'text': text}],
                confidence=confidence,
                processing_time=0,
                method='OCR'
            )
    
    def _classify_document_simple(self, text: str) -> DocumentType:
        """Simple document classification (fallback)"""
        text_lower = text.lower()
        
        # Simple keyword-based classification
        if any(word in text_lower for word in ['lab', 'laboratory', 'blood', 'urine', 'result']):
            return DocumentType.LAB_REPORT
        elif any(word in text_lower for word in ['prescription', 'medication', 'rx', 'refill']):
            return DocumentType.PRESCRIPTION
        elif any(word in text_lower for word in ['discharge', 'summary', 'hospital']):
            return DocumentType.DISCHARGE_SUMMARY
        elif any(word in text_lower for word in ['radiology', 'x-ray', 'ct', 'mri', 'imaging']):
            return DocumentType.RADIOLOGY_REPORT
        else:
            return DocumentType.UNKNOWN
    
    def _process_by_type(
        self,
        text: str,
        doc_type: DocumentType,
        entities: Dict
    ) -> Dict[str, Any]:
        """Process document based on its type"""
        if doc_type in self.processors:
            processor = self.processors[doc_type]
            return processor.process(text, entities)
        
        return {}
    
    def _basic_validation(self, entities: Dict, structured_data: Dict) -> Dict[str, Any]:
        """Basic validation (placeholder)"""
        return {
            'entity_count': sum(len(entity_list) for entity_list in entities.values()),
            'has_structured_data': bool(structured_data),
            'validation_passed': True
        }
    
    def _calculate_nlp_confidence(self, entities: Dict) -> float:
        """Calculate overall NLP confidence"""
        if not entities:
            return 50.0
        
        all_confidences = []
        for entity_list in entities.values():
            for entity in entity_list:
                if hasattr(entity, 'confidence'):
                    all_confidences.append(entity.confidence)
        
        if all_confidences:
            return sum(all_confidences) / len(all_confidences)
        
        return 75.0
    
    def _find_duplicates_simple(self, documents: List[ProcessedDocument]) -> List[Tuple[str, str, float]]:
        """Simple duplicate detection (placeholder)"""
        duplicates = []
        
        for i, doc1 in enumerate(documents):
            for j, doc2 in enumerate(documents[i+1:], i+1):
                text1 = doc1.ocr_result.raw_text[:500].lower()
                text2 = doc2.ocr_result.raw_text[:500].lower()
                
                # Simple Jaccard similarity
                words1 = set(text1.split())
                words2 = set(text2.split())
                
                if words1 and words2:
                    similarity = len(words1 & words2) / len(words1 | words2)
                    
                    if similarity > 0.8:  # 80% similarity threshold
                        duplicates.append((doc1.document_id, doc2.document_id, similarity))
        
        return duplicates
    
    def _update_stats(self, success: bool, processing_time: float):
        """Update processing statistics"""
        self.stats['total_processed'] += 1
        if success:
            self.stats['successful'] += 1
        else:
            self.stats['failed'] += 1
        self.stats['total_time'] += processing_time
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return {
            **self.stats,
            'success_rate': (
                self.stats['successful'] / self.stats['total_processed'] * 100
                if self.stats['total_processed'] > 0 else 0
            ),
            'average_time': (
                self.stats['total_time'] / self.stats['total_processed']
                if self.stats['total_processed'] > 0 else 0
            )
        }
    
    def save_results(self, document: ProcessedDocument, output_dir: str):
        """Save processing results to file with security validation and atomic write"""
        output_dir = Path(output_dir)
        
        # Validate output directory for security
        try:
            output_dir = validate_path(output_dir, operation="write")
        except Exception as e:
            logger.error(f"Invalid output directory: {e}")
            raise
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON with atomic write
        output_file = output_dir / f"{document.document_id}.json"
        
        # Use atomic write to prevent partial writes
        atomic_write_json(document.to_dict(), output_file)
        
        logger.info(f"Results saved to {output_file}")
    
    def _extract_tables(self, file_path: str, ocr_result: OCRResult, temp_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Extract tables from document"""
        tables = []
        
        try:
            file_path = Path(file_path)
            
            # Extract tables from text first (pipe-separated, etc.)
            text_tables = self.table_extractor.extract_tables_from_text(ocr_result.raw_text)
            tables.extend(text_tables)
            
            # Extract tables from images if not PDF with embedded tables
            if file_path.suffix.lower() != '.pdf' or not ocr_result.tables:
                if file_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                    # Load image and extract tables
                    import cv2
                    image = cv2.imread(str(file_path))
                    if image is not None:
                        image_tables = self.table_extractor.extract_tables_from_image(image)
                        tables.extend(image_tables)
            
            # Use existing PDF table data if available
            if ocr_result.tables:
                for i, pdf_table in enumerate(ocr_result.tables):
                    tables.append({
                        'table_id': f'pdf_table_{i}',
                        'type': 'pdf_extracted',
                        'source': 'pdfplumber',
                        'raw_data': pdf_table,
                        'medical_data': {},
                        'confidence': 95.0
                    })
            
            logger.info(f"Extracted {len(tables)} tables from {file_path.name}")
            return tables
            
        except Exception as e:
            logger.error(f"Table extraction failed: {str(e)}")
            return []