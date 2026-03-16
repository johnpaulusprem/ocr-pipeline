"""
Integration layer between Dynamic OCR Orchestrator and Prescription Extractor
Provides enhanced prescription processing with intelligent OCR selection
"""

import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import numpy as np

# Import advanced medical extraction system
from ..optimized_base import UnifiedMedicalExtractor
from ...module.medical.entity_extractor import SectionType, SemanticType

class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types and other non-serializable objects"""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from .main_orchestrator import OCROrchestrator, OrchestrationResult
from ...module.document_profiler.master_profiler import MasterProfiler, DocumentProfile
from ...module.orchestrator_config import OrchestratorConfig
from ...module.infrastructure.metrics_dashboard import MetricsCollector, setup_default_monitoring


class EnhancedPrescriptionExtractor:
    """
    Enhanced prescription extractor using dynamic OCR orchestration
    Integrates with existing prescription_extractor.py functionality
    """
    
    def __init__(
        self, 
        input_dir: str = "input", 
        output_dir: str = "output",
        config_path: Optional[str] = None,
        enable_monitoring: bool = True
    ):
        """Initialize enhanced prescription extractor"""
        
        # Directory setup
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize OCR Orchestrator
        self.orchestrator = OCROrchestrator(config_path)
        
        # Monitoring setup
        self.enable_monitoring = enable_monitoring
        if enable_monitoring:
            self.metrics_collector, self.alert_manager, self.dashboard = setup_default_monitoring()
        
        # Processing state
        self.processing_stats = {
            'total_processed': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'average_confidence': 0.0,
            'average_processing_time': 0.0,
            'engine_usage': {}
        }
        
        # Supported image extensions
        self.supported_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp'}
        
        # Setup logging
        self.logger = logging.getLogger("EnhancedPrescriptionExtractor")
        self.logger.setLevel(logging.INFO)
        
        self.logger.info("Enhanced Prescription Extractor initialized with Dynamic OCR Orchestrator")

    async def process_prescription(
        self, 
        image_path: Union[str, Path],
        enable_validation: bool = True,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Process a single prescription image with dynamic OCR orchestration
        
        Args:
            image_path: Path to prescription image
            enable_validation: Whether to perform medical validation
            save_results: Whether to save results to files
            
        Returns:
            Enhanced extraction result dictionary
        """
        
        image_path = Path(image_path)
        start_time = time.time()
        
        try:
            self.logger.info(f"Processing prescription: {image_path.name}")
            
            # Record metrics
            if self.enable_monitoring:
                self.metrics_collector.record_metric('ocr.task_started', 1.0, 
                                                   tags={'file': image_path.name})
            
            # Use OCR Orchestrator for intelligent processing
            orchestration_result = await self.orchestrator.process_document(
                image_path=image_path,
                enable_validation=enable_validation,
                enable_learning=True
            )
            
            # Convert to prescription-specific format
            prescription_result = await self._convert_to_prescription_format(
                orchestration_result, image_path
            )
            
            # Update processing statistics
            processing_time = time.time() - start_time
            self._update_processing_stats(prescription_result, processing_time)
            
            # Record metrics
            if self.enable_monitoring:
                self._record_processing_metrics(prescription_result, processing_time)
            
            # Save results if requested
            if save_results and prescription_result['success']:
                await self._save_prescription_results(prescription_result, image_path)
            
            self.logger.info(
                f"Prescription processing completed: {prescription_result['success']}, "
                f"confidence: {prescription_result['confidence']:.3f}, "
                f"medications found: {len(prescription_result.get('medications', []))}, "
                f"time: {processing_time:.2f}s"
            )
            
            return prescription_result
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_result = self._create_error_result(image_path, str(e), processing_time)
            
            # Update stats and metrics
            self._update_processing_stats(error_result, processing_time)
            if self.enable_monitoring:
                self._record_processing_metrics(error_result, processing_time)
            
            self.logger.error(f"Error processing prescription {image_path.name}: {str(e)}")
            return error_result

    async def process_batch(self) -> Dict[str, Any]:
        """
        Process all prescription images in the input directory (batch mode)
        Alias for process_all_prescriptions for backward compatibility
        
        Returns:
            Summary results dictionary
        """
        return await self.process_all_prescriptions()
    
    async def process_all_prescriptions(self, batch_size: int = 5) -> Dict[str, Any]:
        """
        Process all prescription images in the input directory
        
        Args:
            batch_size: Number of images to process concurrently
            
        Returns:
            Summary results dictionary
        """
        
        start_time = time.time()
        
        # Find all prescription images
        image_files = []
        for ext in self.supported_extensions:
            image_files.extend(self.input_dir.glob(f'*{ext}'))
            image_files.extend(self.input_dir.glob(f'*{ext.upper()}'))
        
        total_files = len(image_files)
        self.logger.info(f"Found {total_files} prescription images to process")
        
        if total_files == 0:
            return {
                'total_files': 0,
                'successful_extractions': 0,
                'failed_extractions': 0,
                'processing_time': 0.0,
                'results': {},
                'message': 'No prescription images found in input directory'
            }
        
        # Process in batches
        all_results = {}
        batch_tasks = []
        
        for i, image_file in enumerate(image_files):
            # Add to current batch
            task = self.process_prescription(image_file, enable_validation=True, save_results=True)
            batch_tasks.append((image_file.name, task))
            
            # Process batch when full or at end
            if len(batch_tasks) >= batch_size or i == total_files - 1:
                self.logger.info(f"Processing batch of {len(batch_tasks)} images...")
                
                # Execute batch concurrently
                batch_results = await asyncio.gather(
                    *[task for _, task in batch_tasks],
                    return_exceptions=True
                )
                
                # Store results
                for (filename, _), result in zip(batch_tasks, batch_results):
                    if isinstance(result, Exception):
                        all_results[filename] = self._create_error_result(
                            Path(filename), str(result), 0.0
                        )
                    else:
                        all_results[filename] = result
                
                batch_tasks = []
        
        # Generate summary
        total_time = time.time() - start_time
        summary = self._generate_batch_summary(all_results, total_time)
        
        # Save summary
        await self._save_batch_summary(summary)
        
        # Generate dashboard if monitoring enabled
        if self.enable_monitoring:
            dashboard_path = self.output_dir / "processing_dashboard.html"
            self.dashboard.generate_html_dashboard(str(dashboard_path))
        
        return summary

    async def _convert_to_prescription_format(
        self, 
        orchestration_result: OrchestrationResult,
        image_path: Path
    ) -> Dict[str, Any]:
        """Convert orchestration result to prescription format"""
        
        # Extract prescription-specific data from OCR text
        extracted_text = orchestration_result.final_text
        
        # Use the orchestrator's document profiler for structure analysis
        # and then apply prescription-specific extraction patterns
        prescription_data = await self._extract_prescription_data(
            extracted_text, orchestration_result
        )
        
        return {
            'file_name': image_path.name,
            'processed_at': datetime.now().isoformat(),
            'success': orchestration_result.success,
            'confidence': orchestration_result.confidence_score,
            'processing_time': orchestration_result.execution_time,
            'selected_engines': orchestration_result.selected_engines,
            'raw_text': extracted_text,
            'patient_info': prescription_data.get('patient_info', {}),
            'medications': prescription_data.get('medications', []),
            'clinical_data': prescription_data.get('clinical_data', {}),
            'validation_results': self._format_validation_results(
                orchestration_result.validation_results
            ) if orchestration_result.validation_results else None,
            'document_profile': {
                'quality_score': orchestration_result.document_profile.quality.quality_score if orchestration_result.document_profile.quality else 0,
                'quality_level': orchestration_result.document_profile.quality.quality_level.value if orchestration_result.document_profile.quality else 'unknown',
                'document_type': orchestration_result.document_profile.content.document_type.value if orchestration_result.document_profile.content else 'unknown',
                'layout_type': orchestration_result.document_profile.content.layout_type.value if orchestration_result.document_profile.content else 'unknown',
                'text_density': orchestration_result.document_profile.content.text_density if orchestration_result.document_profile.content else 0,
                'detected_scripts': orchestration_result.document_profile.language.detected_scripts if orchestration_result.document_profile.language else [],
                'primary_language': orchestration_result.document_profile.language.primary_language if orchestration_result.document_profile.language else 'english',
                'preprocessing_applied': orchestration_result.preprocessing_applied
            },
            'orchestration_metadata': orchestration_result.metadata,
            'error': orchestration_result.error_details
        }

    async def _extract_prescription_data(
        self, 
        text: str, 
        orchestration_result: OrchestrationResult
    ) -> Dict[str, Any]:
        """Extract structured prescription data from OCR text"""
        
        # Import the patterns from original prescription extractor
        # This maintains compatibility with existing extraction logic
        prescription_patterns = {
            # Patient information patterns
            'patient_name': r'(?:NAME|Patient|Mr\.|Mrs\.|Ms\.)\s*[:\-]?\s*([A-Z][A-Z\s\.]+)',
            'age': r'(?:AGE|Age)\s*[:\-]?\s*(\d+)\s*(?:Years?|Y|yrs?)',
            'gender': r'(?:GENDER|Gender|Sex)\s*[:\-]?\s*(MALE|FEMALE|M|F)',
            'date': r'(?:DATE|Date)\s*[:\-]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})',
            'doctor': r'(?:Dr\.|Doctor|DR\.)\s*([A-Z][A-Za-z\s\.]+)',
            'hospital': r'(?:Hospital|Clinic|Centre|Center)\s*[:\-]?\s*([A-Z][A-Za-z\s]+)',
            'mobile': r'(?:Mobile|Mob|Ph|Phone)\s*[:\-]?\s*(\d{10})',
            'mrn': r'(?:MRN|ID|Patient\s*ID)\s*[:\-]?\s*([A-Z0-9]+)',
        }
        
        # Medical patterns
        medical_patterns = {
            'bp': r'(?:BP|Blood\s*Pressure)\s*[:\-]?\s*(\d{2,3}\/\d{2,3})',
            'weight': r'(?:Weight|Wt)\s*[:\-]?\s*(\d+)\s*(?:kg|Kg|KG)',
            'height': r'(?:Height|Ht)\s*[:\-]?\s*(\d+)\s*(?:cm|Cm|CM)',
        }
        
        # Medication patterns - enhanced for OCR artifacts and real-world medical text
        medication_patterns = {
            # Common medication formulations with OCR-tolerant patterns
            'tablet': [
                # Standard tablet patterns with OCR tolerance
                r'(?:TAB|tab|Tab)\.?\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+?)(?:\s*[-\|\)]*\s*(\d+\.?\d*\s*(?:mg|MG|mg|g|G)))?',
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(\d+\.?\d*\s*(?:mg|MG|mg|g|G))\s*(?:TAB|tab|Tab)',
                # OCR may split or corrupt TAB -> T AB, etc.
                r'(?:T\s?AB|tab|Tab)\.?\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+)',
            ],
            'capsule': [
                r'(?:CAP|cap|Cap)\.?\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+?)(?:\s*[-\|\)]*\s*(\d+\.?\d*\s*(?:mg|MG|mg|g|G)))?',
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(\d+\.?\d*\s*(?:mg|MG|mg|g|G))\s*(?:CAP|cap|Cap)',
            ],
            'drops': [
                # Eye drops, nasal drops, etc.
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(?:drops|DROPS|Drops|drop|DROP)',
                r'(?:drops|DROPS|Drops)\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+)',
                # Common abbreviations: gtt, gtts
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(?:gtt|gtts|GTT|GTTS)',
            ],
            'ointment': [
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(?:ointment|OINTMENT|Ointment|oint|OINT)',
                r'(?:ointment|OINTMENT|Ointment|oint|OINT)\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+)',
            ],
            'syrup': [
                r'(?:SYP|syp|Syp|SYRUP|syrup|Syrup)\.?\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+?)(?:\s*[-\|\)]*\s*(\d+\.?\d*\s*(?:ml|ML|mg|MG|g|G)))?',
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(\d+\.?\d*\s*(?:ml|ML|mg|MG))\s*(?:SYP|syp|SYRUP|syrup)',
            ],
            'injection': [
                r'(?:INJ|inj|Inj|INJECTION|injection)\.?\s*([A-Za-z][A-Za-z\s\-0-9\|\)]+?)(?:\s*[-\|\)]*\s*(\d+\.?\d*\s*(?:mg|MG|ml|ML|units?|UNITS?)))?',
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]+?)\s*(\d+\.?\d*\s*(?:mg|MG|ml|ML|units?|UNITS?))\s*(?:INJ|inj|INJECTION|injection)',
            ],
            # Generic medication patterns for when formulation is not clear
            'generic_medication': [
                # Pattern for medication names near dosage info
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]{3,15})\s*[-\|\)]*\s*(\d+\.?\d*\s*(?:mg|MG|ml|ML|g|G|mcg|MCG|units?|UNITS?))\s*(?:bid|BID|od|OD|tid|TID|qid|QID|once|twice|daily|DAILY)',
                # Pattern for text that looks like medication (3+ chars, contains letters)
                r'(?:Treatment|treatment|TREATMENT|Locally|locally|LOCALLY).*?([A-Za-z][A-Za-z\s\-0-9\|\)]{3,12})\s*(?:bid|BID|od|OD|eld|ELD|gld|GLD)',
                # Common medical abbreviations followed by medication-like text
                r'(?:etd|ETD|eld|ELD|gld|GLD|bd|BD|od|OD)\s+([A-Za-z][A-Za-z\s\-0-9\|\)]{3,15})',
                # Medication names before frequency (bid, od, etc.)
                r'([A-Za-z][A-Za-z\s\-0-9\|\)]{3,15})\s+(?:bid|BID|od|OD|eld|ELD|gld|GLD|bd|BD)',
            ],
            # Specific patterns for common medications that might be corrupted
            'antibiotics': [
                # Moxifloxacin and variants (I saw "moxi" in the text)
                r'(?:moxi|MOXI|Moxi)[A-Za-z\-\|\)]*',
                r'(?:amoxi|AMOXI|Amoxi)[A-Za-z\-\|\)]*',
                r'(?:cipro|CIPRO|Cipro)[A-Za-z\-\|\)]*',
                r'(?:azithro|AZITHRO|Azithro)[A-Za-z\-\|\)]*',
            ],
            'eye_medications': [
                # Common eye drops/medications
                r'(?:pred|PRED|Pred)[A-Za-z\-\|\)]*\s*(?:eye|EYE|drops|DROPS)?',
                r'(?:tobra|TOBRA|Tobra)[A-Za-z\-\|\)]*',
                r'(?:genta|GENTA|Genta)[A-Za-z\-\|\)]*',
                r'(?:dexa|DEXA|Dexa)[A-Za-z\-\|\)]*',
            ]
        }
        
        # Extract patient information
        patient_info = {}
        for field, pattern in prescription_patterns.items():
            import re
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                patient_info[field] = match.group(1).strip()
        
        # Extract medical data
        clinical_data = {}
        for field, pattern in medical_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                clinical_data[field] = match.group(1).strip()
        
        # Extract medications using advanced UnifiedMedicalExtractor
        medications = []
        found_meds = set()

        # Split text into lines for better extraction
        text_lines = [line.strip() for line in text.split('\n') if line.strip()]

        # Use UnifiedMedicalExtractor for sophisticated medication extraction
        entity_id = 1
        for i, line in enumerate(text_lines):
            # Normalize the line first using the unified system
            normalized_line = UnifiedMedicalExtractor.normalize_text(line)
            if not normalized_line:
                continue

            # Extract medication data using the advanced system
            block_lines = [normalized_line]

            # Try to extract medication using the unified extractor
            med_data = UnifiedMedicalExtractor.extract_medication_data(
                text=normalized_line,
                block_lines=block_lines,
                entity_id=entity_id
            )

            if med_data and med_data['name'] and med_data['name'].lower() not in found_meds:
                # Use the sophisticated confidence calculation from UnifiedMedicalExtractor
                base_confidence = med_data['confidence_score'] / 100.0  # Convert to 0-1 scale

                # Enhance confidence based on orchestration validation if available
                if orchestration_result.validation_results:
                    med_entities = orchestration_result.validation_results.medical_entities
                    if 'medications' in med_entities and med_data['name'].lower() in [m.lower() for m in med_entities['medications']]:
                        base_confidence = min(base_confidence + 0.15, 1.0)

                # Apply context enhancement
                context_lines = text_lines[max(0, i-1):min(len(text_lines), i+2)]
                context_text = ' '.join(context_lines).lower()

                # Look for medical context indicators
                if any(indicator in context_text for indicator in ['treatment', 'medication', 'medicine', 'rx', 'prescription']):
                    base_confidence += 0.05

                # Look for dosage frequency indicators
                if any(freq in context_text for freq in ['daily', 'twice', 'morning', 'evening', 'bid', 'od', 'tid', 'qid']):
                    base_confidence += 0.05

                # Determine semantic type based on medication characteristics
                semantic_type = self._classify_medication_semantic_type(med_data, normalized_line)

                medications.append({
                    'type': 'unified_medication',
                    'name': med_data['name'],
                    'strength': med_data.get('strength', 'Not specified'),
                    'frequency': med_data.get('frequency', 'Not specified'),
                    'timing': med_data.get('timing', 'Not specified'),
                    'duration': med_data.get('duration', 'Not specified'),
                    'dosage': med_data.get('strength', 'Not specified'),  # For backward compatibility
                    'confidence': min(base_confidence, 1.0),
                    'validated': orchestration_result.validation_results is not None,
                    'extraction_method': 'UnifiedMedicalExtractor',
                    'original_text': line,
                    'normalized_text': normalized_line,
                    'entity_id': entity_id,

                    # UMLS semantic classification
                    'semantic_type': semantic_type,
                    'umls_category': self._get_umls_category(semantic_type),
                })

                found_meds.add(med_data['name'].lower())
                entity_id += 1
        
        # Extract clinical notes and diagnosis
        diagnosis_patterns = [
            r'(?:Diagnosis|Dx|DIAGNOSIS)\s*[:\-]?\s*([A-Z][A-Za-z\s,]+)',
            r'(?:Impression|IMP)\s*[:\-]?\s*([A-Z][A-Za-z\s,]+)',
        ]
        
        for pattern in diagnosis_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                clinical_data['diagnosis'] = match.group(1).strip()
                break
        
        return {
            'patient_info': patient_info,
            'medications': medications,
            'clinical_data': clinical_data
        }

    def _classify_medication_semantic_type(self, med_data: Dict, text: str) -> str:
        """Classify medication into UMLS semantic type"""
        import re

        # Default to clinical drug
        if med_data.get('strength') and any(unit in med_data['strength'].lower()
                                           for unit in ['mg', 'ml', 'g', 'mcg', 'units']):
            return SemanticType.CLINICAL_DRUG

        # Check for pharmacologic substance indicators
        pharma_indicators = ['injection', 'tablet', 'capsule', 'syrup', 'drops', 'ointment']
        if any(indicator in text.lower() for indicator in pharma_indicators):
            return SemanticType.PHARMACOLOGIC_SUBSTANCE

        # Default classification
        return SemanticType.CLINICAL_DRUG

    def _get_umls_category(self, semantic_type: str) -> str:
        """Get human-readable category from UMLS semantic type"""
        category_map = {
            SemanticType.CLINICAL_DRUG: "Clinical Drug",
            SemanticType.PHARMACOLOGIC_SUBSTANCE: "Pharmacologic Substance",
            SemanticType.DISEASE_SYNDROME: "Disease or Syndrome",
            SemanticType.THERAPEUTIC_PROCEDURE: "Therapeutic Procedure",
            SemanticType.DIAGNOSTIC_PROCEDURE: "Diagnostic Procedure",
            SemanticType.ANATOMICAL_STRUCTURE: "Anatomical Structure",
            SemanticType.LABORATORY_PROCEDURE: "Laboratory Procedure",
            SemanticType.SIGN_SYMPTOM: "Sign or Symptom",
            SemanticType.BODY_SUBSTANCE: "Body Substance",
        }
        return category_map.get(semantic_type, "Unknown")

    def _format_validation_results(self, validation_results) -> Dict[str, Any]:
        """Format validation results for prescription output"""
        
        if not validation_results:
            return None
        
        return {
            'is_valid': validation_results.is_valid,
            'confidence': validation_results.confidence,
            'overall_score': validation_results.overall_score,
            'issues_count': len(validation_results.issues),
            'critical_issues': len([i for i in validation_results.issues if i.severity == 'critical']),
            'major_issues': len([i for i in validation_results.issues if i.severity == 'major']),
            'minor_issues': len([i for i in validation_results.issues if i.severity == 'minor']),
            'suggestions_count': len(validation_results.suggestions),
            'medical_entities': validation_results.medical_entities,
            'validation_time': validation_results.validation_time
        }

    def _create_error_result(self, image_path: Path, error_message: str, processing_time: float) -> Dict[str, Any]:
        """Create error result dictionary"""
        
        return {
            'file_name': image_path.name,
            'processed_at': datetime.now().isoformat(),
            'success': False,
            'confidence': 0.0,
            'processing_time': processing_time,
            'selected_engines': [],
            'raw_text': '',
            'patient_info': {},
            'medications': [],
            'clinical_data': {},
            'validation_results': None,
            'document_profile': None,
            'orchestration_metadata': {},
            'error': error_message
        }

    def _update_processing_stats(self, result: Dict[str, Any], processing_time: float):
        """Update processing statistics"""
        
        self.processing_stats['total_processed'] += 1
        
        if result['success']:
            self.processing_stats['successful_extractions'] += 1
        else:
            self.processing_stats['failed_extractions'] += 1
        
        # Update running averages
        total = self.processing_stats['total_processed']
        self.processing_stats['average_confidence'] = (
            (self.processing_stats['average_confidence'] * (total - 1) + result['confidence']) / total
        )
        self.processing_stats['average_processing_time'] = (
            (self.processing_stats['average_processing_time'] * (total - 1) + processing_time) / total
        )
        
        # Track engine usage
        for engine in result.get('selected_engines', []):
            if engine not in self.processing_stats['engine_usage']:
                self.processing_stats['engine_usage'][engine] = 0
            self.processing_stats['engine_usage'][engine] += 1

    def _record_processing_metrics(self, result: Dict[str, Any], processing_time: float):
        """Record processing metrics for monitoring"""
        
        if not self.enable_monitoring:
            return
        
        # Record basic metrics
        self.metrics_collector.record_metric('ocr.processing_time', processing_time)
        self.metrics_collector.record_metric('ocr.confidence_score', result['confidence'])
        
        if result['success']:
            self.metrics_collector.record_metric('ocr.successful_tasks', 1.0)
            self.metrics_collector.record_metric('ocr.failed_tasks', 0.0)
            self.metrics_collector.record_metric('ocr.medications_found', len(result.get('medications', [])))
        else:
            self.metrics_collector.record_metric('ocr.successful_tasks', 0.0)
            self.metrics_collector.record_metric('ocr.failed_tasks', 1.0)
        
        # Record engine usage
        for engine in result.get('selected_engines', []):
            self.metrics_collector.record_metric(
                'ocr.engine_usage', 1.0, 
                tags={'engine': engine}
            )
        
        # Record validation metrics if available
        if result.get('validation_results'):
            val_results = result['validation_results']
            self.metrics_collector.record_metric('ocr.validation_score', val_results['overall_score'])
            self.metrics_collector.record_metric('ocr.critical_issues', val_results['critical_issues'])

    async def _save_prescription_results(self, result: Dict[str, Any], image_path: Path):
        """Save prescription results to files"""
        
        # Save individual result
        output_filename = f"{image_path.stem}_extracted.json"
        output_path = self.output_dir / output_filename
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        except Exception as e:
            self.logger.error(f"Error saving results for {image_path.name}: {e}")

    def _generate_batch_summary(self, results: Dict[str, Any], total_time: float) -> Dict[str, Any]:
        """Generate summary of batch processing results"""
        
        successful = sum(1 for r in results.values() if r['success'])
        failed = len(results) - successful
        
        if successful > 0:
            avg_confidence = sum(r['confidence'] for r in results.values() if r['success']) / successful
            total_medications = sum(len(r.get('medications', [])) for r in results.values() if r['success'])
        else:
            avg_confidence = 0.0
            total_medications = 0
        
        # Engine usage summary
        engine_usage = {}
        for result in results.values():
            for engine in result.get('selected_engines', []):
                engine_usage[engine] = engine_usage.get(engine, 0) + 1
        
        return {
            'processing_summary': {
                'processed_at': datetime.now().isoformat(),
                'total_files': len(results),
                'successful_extractions': successful,
                'failed_extractions': failed,
                'success_rate': (successful / len(results)) * 100 if results else 0,
                'total_processing_time': total_time,
                'average_processing_time': total_time / len(results) if results else 0,
                'average_confidence': avg_confidence,
                'total_medications_found': total_medications
            },
            'engine_usage': engine_usage,
            'file_results': {
                filename: {
                    'success': result['success'],
                    'confidence': result['confidence'],
                    'medications_count': len(result.get('medications', [])),
                    'processing_time': result['processing_time'],
                    'selected_engines': result.get('selected_engines', []),
                    'has_validation': result.get('validation_results') is not None,
                    'error': result.get('error')
                }
                for filename, result in results.items()
            },
            'overall_stats': self.processing_stats.copy()
        }

    async def _save_batch_summary(self, summary: Dict[str, Any]):
        """Save batch processing summary"""
        
        summary_path = self.output_dir / "extraction_summary.json"
        
        try:
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            
            # Also generate text report
            await self._generate_text_report(summary)
            
        except Exception as e:
            self.logger.error(f"Error saving batch summary: {e}")

    async def _generate_text_report(self, summary: Dict[str, Any]):
        """Generate human-readable text report"""
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("ENHANCED PRESCRIPTION EXTRACTION REPORT")
        report_lines.append("=" * 60)
        
        proc_summary = summary['processing_summary']
        report_lines.append(f"Processed At: {proc_summary['processed_at']}")
        report_lines.append(f"Total Files: {proc_summary['total_files']}")
        report_lines.append(f"Successful Extractions: {proc_summary['successful_extractions']}")
        report_lines.append(f"Failed Extractions: {proc_summary['failed_extractions']}")
        report_lines.append(f"Success Rate: {proc_summary['success_rate']:.1f}%")
        report_lines.append(f"Total Processing Time: {proc_summary['total_processing_time']:.2f}s")
        report_lines.append(f"Average Processing Time: {proc_summary['average_processing_time']:.2f}s")
        report_lines.append(f"Average Confidence: {proc_summary['average_confidence']:.3f}")
        report_lines.append(f"Total Medications Found: {proc_summary['total_medications_found']}")
        report_lines.append("")
        
        # Engine usage
        report_lines.append("ENGINE USAGE:")
        report_lines.append("-" * 20)
        for engine, count in summary['engine_usage'].items():
            percentage = (count / proc_summary['total_files']) * 100
            report_lines.append(f"{engine}: {count} times ({percentage:.1f}%)")
        report_lines.append("")
        
        # Top successful files
        successful_files = [
            (filename, details) for filename, details in summary['file_results'].items()
            if details['success']
        ]
        
        if successful_files:
            report_lines.append("TOP SUCCESSFUL EXTRACTIONS:")
            report_lines.append("-" * 30)
            # Sort by confidence
            successful_files.sort(key=lambda x: x[1]['confidence'], reverse=True)
            
            for i, (filename, details) in enumerate(successful_files[:5], 1):
                report_lines.append(
                    f"{i}. {filename}: "
                    f"confidence={details['confidence']:.3f}, "
                    f"medications={details['medications_count']}, "
                    f"time={details['processing_time']:.2f}s"
                )
            report_lines.append("")
        
        # Failed files
        failed_files = [
            (filename, details) for filename, details in summary['file_results'].items()
            if not details['success']
        ]
        
        if failed_files:
            report_lines.append("FAILED EXTRACTIONS:")
            report_lines.append("-" * 20)
            for filename, details in failed_files:
                report_lines.append(f"{filename}: {details.get('error', 'Unknown error')}")
            report_lines.append("")
        
        # Save text report
        report_path = self.output_dir / "extraction_report.txt"
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
        except Exception as e:
            self.logger.error(f"Error saving text report: {e}")

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics"""
        return self.processing_stats.copy()

    async def shutdown(self):
        """Gracefully shutdown the enhanced extractor"""
        self.logger.info("Shutting down Enhanced Prescription Extractor")
        
        # Shutdown orchestrator
        if hasattr(self.orchestrator, 'shutdown'):
            await self.orchestrator.shutdown()
        
        # Shutdown monitoring if enabled
        if self.enable_monitoring:
            self.metrics_collector.stop_collection()
            self.alert_manager.stop_monitoring()
            self.metrics_collector.close()
        
        self.logger.info("Enhanced Prescription Extractor shutdown complete")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb):
        asyncio.create_task(self.shutdown())


# Convenience function for backward compatibility
def create_enhanced_extractor(
    input_dir: str = "input", 
    output_dir: str = "output",
    config_file: Optional[str] = None
) -> EnhancedPrescriptionExtractor:
    """Create enhanced prescription extractor with default settings"""
    
    return EnhancedPrescriptionExtractor(
        input_dir=input_dir,
        output_dir=output_dir,
        config_path=config_file,
        enable_monitoring=True
    )


# Main function for command-line usage
async def main():
    """Main function for running enhanced prescription extraction"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced Prescription Extractor with Dynamic OCR')
    parser.add_argument('--input', '-i', default='input', help='Input directory containing prescription images')
    parser.add_argument('--output', '-o', default='output', help='Output directory for extracted data')
    parser.add_argument('--config', '-c', help='Configuration file path')
    parser.add_argument('--batch-size', '-b', type=int, default=5, help='Batch size for concurrent processing')
    parser.add_argument('--single', '-s', help='Process single image file')
    parser.add_argument('--no-monitoring', action='store_true', help='Disable performance monitoring')
    
    args = parser.parse_args()
    
    # Create enhanced extractor
    extractor = EnhancedPrescriptionExtractor(
        input_dir=args.input,
        output_dir=args.output,
        config_path=args.config,
        enable_monitoring=not args.no_monitoring
    )
    
    try:
        if args.single:
            # Process single image
            result = await extractor.process_prescription(args.single)
            print(f"\nProcessing Result:")
            print(f"Success: {result['success']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"Medications found: {len(result.get('medications', []))}")
            print(f"Processing time: {result['processing_time']:.2f}s")
            print(f"Selected engines: {', '.join(result['selected_engines'])}")
        else:
            # Process all images in batch
            print(f"Starting batch processing from {args.input}")
            results = await extractor.process_all_prescriptions(batch_size=args.batch_size)
            
            print(f"\nBatch Processing Complete:")
            print(f"Total files: {results['processing_summary']['total_files']}")
            print(f"Successful: {results['processing_summary']['successful_extractions']}")
            print(f"Failed: {results['processing_summary']['failed_extractions']}")
            print(f"Success rate: {results['processing_summary']['success_rate']:.1f}%")
            print(f"Total time: {results['processing_summary']['total_processing_time']:.2f}s")
            print(f"Results saved to: {args.output}")
            
            if extractor.enable_monitoring:
                dashboard_path = Path(args.output) / "processing_dashboard.html"
                print(f"Dashboard available at: {dashboard_path}")
    
    finally:
        await extractor.shutdown()


if __name__ == "__main__":
    asyncio.run(main())