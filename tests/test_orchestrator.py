"""
Comprehensive test suite for Dynamic OCR Orchestrator
Tests all major components and integration scenarios
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import cv2

# Import orchestrator components
from ..core.orchestrator import OCROrchestrator, OrchestrationResult
from ..core.document_profiler import DocumentProfiler, DocumentProfile
from ..core.engine_selector import EngineSelector, EngineConfig
from ..learning.adaptive_learning_system import AdaptiveLearningSystem, LearningRecord
from ..validation.medical_context_validator import MedicalContextValidator, ValidationResult
from ..processors.parallel_processor import ParallelProcessor, OCRTask, ProcessingPriority
from ..config.orchestrator_config import OrchestratorConfig, EngineSelectionRule
from ..monitoring.metrics_dashboard import MetricsCollector, AlertManager
from ..integration.prescription_orchestrator import EnhancedPrescriptionExtractor


class TestDocumentProfiler(unittest.TestCase):
    """Test document profiler functionality"""
    
    def setUp(self):
        self.profiler = DocumentProfiler()
        # Create a test image
        self.test_image = np.ones((300, 400, 3), dtype=np.uint8) * 255
        cv2.putText(self.test_image, "Test Prescription", (50, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    def test_image_quality_analysis(self):
        """Test image quality analysis"""
        # Create temporary image file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, self.test_image)
            tmp_path = Path(tmp.name)
        
        try:
            profile = self.profiler.analyze_document(str(tmp_path))
            
            # Check profile structure
            self.assertIsInstance(profile, DocumentProfile)
            self.assertTrue(hasattr(profile, 'quality'))
            self.assertTrue(hasattr(profile, 'geometry'))
            self.assertTrue(hasattr(profile, 'content'))
            
            # Check quality metrics
            self.assertTrue(0.0 <= profile.quality.overall_score <= 1.0)
            self.assertTrue(0.0 <= profile.quality.sharpness_score <= 1.0)
            self.assertTrue(0.0 <= profile.quality.contrast_score <= 1.0)
            self.assertTrue(0.0 <= profile.quality.noise_level <= 1.0)
            
        finally:
            tmp_path.unlink()
    
    def test_geometry_analysis(self):
        """Test geometry analysis"""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, self.test_image)
            tmp_path = Path(tmp.name)
        
        try:
            profile = self.profiler.analyze_document(str(tmp_path))
            
            # Check geometry properties
            self.assertEqual(profile.geometry.dimensions, (400, 300))  # width, height
            self.assertTrue(-45.0 <= profile.geometry.skew_angle <= 45.0)
            
        finally:
            tmp_path.unlink()
    
    def test_content_analysis(self):
        """Test content analysis"""
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, self.test_image)
            tmp_path = Path(tmp.name)
        
        try:
            profile = self.profiler.analyze_document(str(tmp_path))
            
            # Check content properties
            self.assertIsInstance(profile.content.detected_scripts, list)
            self.assertTrue(0.0 <= profile.content.text_complexity <= 10.0)
            self.assertTrue(0.0 <= profile.content.estimated_text_amount <= 1.0)
            
        finally:
            tmp_path.unlink()


class TestEngineSelector(unittest.TestCase):
    """Test engine selector functionality"""
    
    def setUp(self):
        self.selector = EngineSelector()
        self.mock_profile = Mock(spec=DocumentProfile)
        self.mock_profile.quality.overall_score = 0.8
        self.mock_profile.content.detected_scripts = ['english']
        self.mock_profile.content.text_complexity = 5.0
    
    def test_engine_selection_high_quality(self):
        """Test engine selection for high quality documents"""
        result = self.selector.select_engines(self.mock_profile)
        
        # Should have at least primary engines
        self.assertTrue(len(result.primary_engines) > 0)
        self.assertIsInstance(result.primary_engines[0], EngineConfig)
    
    def test_engine_ranking(self):
        """Test engine ranking functionality"""
        rankings = self.selector.rank_engines_by_suitability(
            self.mock_profile, ['tesseract', 'easyocr', 'surya']
        )
        
        # Should return ranked list
        self.assertTrue(len(rankings) > 0)
        self.assertIsInstance(rankings[0], tuple)
        self.assertEqual(len(rankings[0]), 2)  # (engine_name, score)


class TestAdaptiveLearningSystem(unittest.TestCase):
    """Test adaptive learning system"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.learning_system = AdaptiveLearningSystem(self.temp_dir)
    
    def tearDown(self):
        self.learning_system.close()
        # Cleanup temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_record_ocr_result(self):
        """Test recording OCR results"""
        mock_profile = Mock(spec=DocumentProfile)
        mock_profile.quality.overall_score = 0.8
        
        mock_config = Mock(spec=EngineConfig)
        mock_config.name = 'tesseract'
        
        result = {'text': 'test text', 'confidence': 0.9}
        
        record = self.learning_system.record_ocr_result(
            document_profile=mock_profile,
            engine_name='tesseract',
            engine_config=mock_config,
            predicted_confidence=0.8,
            actual_result=result,
            processing_time=1.5
        )
        
        # Check record was created
        self.assertIsInstance(record, LearningRecord)
        self.assertEqual(record.engine_name, 'tesseract')
        self.assertEqual(record.actual_confidence, 0.9)
    
    def test_confidence_prediction(self):
        """Test confidence prediction"""
        mock_profile = Mock(spec=DocumentProfile)
        mock_profile.quality.overall_score = 0.8
        mock_profile.content.text_complexity = 5.0
        mock_profile.content.detected_scripts = ['english']
        
        mock_config = Mock(spec=EngineConfig)
        mock_config.confidence_weight = 1.0
        
        # Should return a valid confidence score
        confidence = self.learning_system.predict_engine_confidence(
            mock_profile, 'tesseract', mock_config
        )
        
        self.assertTrue(0.0 <= confidence <= 1.0)


class TestMedicalContextValidator(unittest.TestCase):
    """Test medical context validator"""
    
    def setUp(self):
        self.validator = MedicalContextValidator()
    
    def test_validate_prescription_text(self):
        """Test validation of prescription text"""
        test_text = """
        Patient Name: John Doe
        Age: 45 Years
        Doctor: Dr. Smith
        
        Medications:
        1. TAB PARACETAMOL 500mg - twice daily
        2. CAP AMOXICILLIN 250mg - three times daily
        
        BP: 120/80
        """
        
        result = self.validator.validate_text(test_text)
        
        # Check validation result structure
        self.assertIsInstance(result, ValidationResult)
        self.assertIsInstance(result.is_valid, bool)
        self.assertTrue(0.0 <= result.confidence <= 1.0)
        self.assertIsInstance(result.issues, list)
        self.assertIsInstance(result.medical_entities, dict)
    
    def test_medication_extraction(self):
        """Test medication entity extraction"""
        test_text = "TAB PARACETAMOL 500mg twice daily, CAP AMOXICILLIN 250mg"
        
        result = self.validator.validate_text(test_text)
        
        # Should find medications
        if 'medications' in result.medical_entities:
            self.assertTrue(len(result.medical_entities['medications']) > 0)


class TestParallelProcessor(unittest.TestCase):
    """Test parallel processor"""
    
    def setUp(self):
        self.processor = ParallelProcessor(max_workers=2)
    
    def tearDown(self):
        self.processor.shutdown(wait=False)
    
    def test_task_submission(self):
        """Test task submission and tracking"""
        mock_profile = Mock(spec=DocumentProfile)
        mock_config = Mock(spec=EngineConfig)
        mock_config.parameters = {}
        
        # Create test image
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        
        task_id = self.processor.submit_task(
            engine_name='tesseract',
            engine_config=mock_config,
            image_data=test_image,
            document_profile=mock_profile
        )
        
        # Should return valid task ID
        self.assertIsInstance(task_id, str)
        self.assertTrue(task_id.startswith('task_'))
        
        # Should be able to get task status
        status = self.processor.get_task_status(task_id)
        self.assertIsNotNone(status)
    
    def test_queue_status(self):
        """Test queue status reporting"""
        status = self.processor.get_queue_status()
        
        self.assertIn('pending_tasks', status)
        self.assertIn('active_tasks', status)
        self.assertIn('completed_tasks', status)
        self.assertIn('tier_status', status)


class TestOrchestratorConfig(unittest.TestCase):
    """Test orchestrator configuration"""
    
    def test_default_config(self):
        """Test default configuration creation"""
        config = OrchestratorConfig()
        
        # Check basic structure
        self.assertTrue(hasattr(config, 'thresholds'))
        self.assertTrue(hasattr(config, 'engines'))
        self.assertTrue(hasattr(config, 'selection_rules'))
        
        # Check validation
        errors = config.validate_config()
        self.assertEqual(len(errors), 0, f"Config validation failed: {errors}")
    
    def test_config_serialization(self):
        """Test configuration save/load"""
        config = OrchestratorConfig()
        
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as tmp:
            tmp_path = Path(tmp.name)
        
        try:
            # Save config
            success = config.save_config(str(tmp_path))
            self.assertTrue(success)
            
            # Load config
            new_config = OrchestratorConfig(str(tmp_path))
            success = new_config.load_config()
            self.assertTrue(success)
            
            # Compare key values
            self.assertEqual(config.thresholds.primary_confidence_threshold, 
                           new_config.thresholds.primary_confidence_threshold)
            
        finally:
            tmp_path.unlink()


class TestMetricsCollector(unittest.TestCase):
    """Test metrics collection"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.collector = MetricsCollector(self.temp_dir)
    
    def tearDown(self):
        self.collector.stop_collection()
        self.collector.close()
        # Cleanup temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_metric_recording(self):
        """Test metric recording and retrieval"""
        # Record some metrics
        self.collector.record_metric('test.metric', 1.5)
        self.collector.record_metric('test.metric', 2.0)
        self.collector.record_metric('test.metric', 1.0)
        
        # Get recent metrics
        recent = self.collector.get_recent_metrics('test.metric', hours=1)
        self.assertEqual(len(recent), 3)
        
        # Get aggregates
        aggregates = self.collector.get_metric_aggregates('test.metric')
        self.assertIsNotNone(aggregates)
        self.assertEqual(aggregates['count'], 3)
        self.assertEqual(aggregates['mean'], 1.5)


class TestOCROrchestrator(unittest.TestCase):
    """Test main OCR orchestrator integration"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.orchestrator = OCROrchestrator()
        
        # Create test image
        self.test_image = np.ones((300, 400, 3), dtype=np.uint8) * 255
        cv2.putText(self.test_image, "Test Prescription", (50, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    def tearDown(self):
        asyncio.run(self.orchestrator.shutdown())
        # Cleanup temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('ocr_service.core.orchestrator.main_orchestrator.OCROrchestrator._get_engine_module')
    def test_document_processing(self, mock_get_engine):
        """Test full document processing pipeline"""
        # Mock engine module
        mock_engine = Mock()
        mock_engine.extract_text.return_value = {
            'text': 'Test prescription text',
            'confidence': 0.8
        }
        mock_get_engine.return_value = mock_engine
        
        # Create temporary image file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, self.test_image)
            tmp_path = Path(tmp.name)
        
        try:
            # Process document
            result = asyncio.run(self.orchestrator.process_document(
                image_path=tmp_path,
                enable_validation=False,
                enable_learning=False
            ))
            
            # Check result structure
            self.assertIsInstance(result, OrchestrationResult)
            self.assertIsInstance(result.success, bool)
            self.assertTrue(0.0 <= result.confidence_score <= 1.0)
            self.assertTrue(result.execution_time > 0)
            
        finally:
            tmp_path.unlink()


class TestEnhancedPrescriptionExtractor(unittest.TestCase):
    """Test enhanced prescription extractor integration"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.temp_dir) / "input"
        self.output_dir = Path(self.temp_dir) / "output"
        self.input_dir.mkdir()
        
        # Create test image
        test_image = np.ones((300, 400, 3), dtype=np.uint8) * 255
        cv2.putText(test_image, "Dr. Smith", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.putText(test_image, "Patient: John Doe", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.putText(test_image, "TAB PARACETAMOL 500mg", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        # Save test image
        self.test_image_path = self.input_dir / "test_prescription.png"
        cv2.imwrite(str(self.test_image_path), test_image)
    
    def tearDown(self):
        # Cleanup temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @patch('ocr_service.core.orchestrator.main_orchestrator.OCROrchestrator._get_engine_module')
    def test_prescription_extraction(self, mock_get_engine):
        """Test prescription extraction with mocked OCR"""
        # Mock engine module
        mock_engine = Mock()
        mock_engine.extract_text.return_value = {
            'text': 'Dr. Smith\nPatient: John Doe\nAge: 45 Years\nTAB PARACETAMOL 500mg twice daily',
            'confidence': 0.9
        }
        mock_get_engine.return_value = mock_engine
        
        # Create extractor
        extractor = EnhancedPrescriptionExtractor(
            input_dir=str(self.input_dir),
            output_dir=str(self.output_dir),
            enable_monitoring=False
        )
        
        try:
            # Process single prescription
            result = asyncio.run(extractor.process_prescription(
                self.test_image_path,
                enable_validation=False,
                save_results=True
            ))
            
            # Check result structure
            self.assertIsInstance(result, dict)
            self.assertIn('success', result)
            self.assertIn('confidence', result)
            self.assertIn('medications', result)
            self.assertIn('patient_info', result)
            
            # Check that output files were created
            output_files = list(self.output_dir.glob('*.json'))
            self.assertTrue(len(output_files) > 0)
            
        finally:
            asyncio.run(extractor.shutdown())


class TestIntegrationScenarios(unittest.TestCase):
    """Test integration scenarios and edge cases"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_config_validation_errors(self):
        """Test configuration validation with errors"""
        config = OrchestratorConfig()
        
        # Introduce errors
        config.thresholds.primary_confidence_threshold = 0.5
        config.thresholds.secondary_confidence_threshold = 0.8  # Higher than primary
        
        errors = config.validate_config()
        self.assertTrue(len(errors) > 0)
        self.assertTrue(any('threshold' in error.lower() for error in errors))
    
    def test_empty_input_directory(self):
        """Test handling of empty input directory"""
        empty_dir = Path(self.temp_dir) / "empty"
        empty_dir.mkdir()
        
        extractor = EnhancedPrescriptionExtractor(
            input_dir=str(empty_dir),
            output_dir=str(Path(self.temp_dir) / "output"),
            enable_monitoring=False
        )
        
        try:
            result = asyncio.run(extractor.process_all_prescriptions())
            
            self.assertEqual(result['processing_summary']['total_files'], 0)
            self.assertIn('No prescription images found', result.get('message', ''))
            
        finally:
            asyncio.run(extractor.shutdown())


# Test runner and utilities

def create_test_suite():
    """Create comprehensive test suite"""
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestDocumentProfiler,
        TestEngineSelector,
        TestAdaptiveLearningSystem,
        TestMedicalContextValidator,
        TestParallelProcessor,
        TestOrchestratorConfig,
        TestMetricsCollector,
        TestOCROrchestrator,
        TestEnhancedPrescriptionExtractor,
        TestIntegrationScenarios
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    return suite


def run_tests(verbosity=2):
    """Run all tests with specified verbosity"""
    suite = create_test_suite()
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    # Run tests when script is executed directly
    print("Running Dynamic OCR Orchestrator Test Suite...")
    success = run_tests(verbosity=2)
    
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed!")
    
    exit(0 if success else 1)