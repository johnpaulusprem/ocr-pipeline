"""
Adaptive Learning System for OCR Orchestrator
Tracks performance, learns from results, and optimizes engine selection over time
"""

import json
import sqlite3
import numpy as np
import pandas as pd
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from statistics import mean, stdev
import logging

from ..document_profiler.master_profiler import DocumentProfile
from ...core.orchestrator.engine_selector import EngineConfig
from ...shared.database_utils import get_connection, initialize_table, execute_safe


@dataclass
class PerformanceMetrics:
    """Performance metrics for OCR engines and document types"""
    accuracy: float
    processing_time: float
    success_rate: float
    confidence_correlation: float = 0.0
    memory_usage_mb: float = 0.0
    error_rate: float = 0.0
    text_quality_score: float = 0.0


@dataclass
class LearningRecord:
    """Individual learning record for system training"""
    timestamp: datetime
    document_hash: str
    document_profile: Dict[str, Any]
    engine_name: str
    engine_config: Dict[str, Any]
    predicted_confidence: float
    actual_confidence: float
    processing_time: float
    text_length: int
    success: bool
    validation_score: Optional[float] = None
    user_feedback: Optional[int] = None  # 1-5 rating if available


@dataclass
class EnginePerformanceStats:
    """Aggregated performance statistics for an OCR engine"""
    engine_name: str
    total_processed: int
    success_count: int
    average_confidence: float
    average_processing_time: float
    average_accuracy: float
    best_document_types: List[str]
    worst_document_types: List[str]
    confidence_reliability: float  # How well predicted confidence matches actual
    recent_trend: str  # 'improving', 'stable', 'declining'
    last_updated: datetime
    performance_history: List[float] = field(default_factory=list)


@dataclass
class DocumentTypeProfile:
    """Performance profile for a specific document type"""
    document_type: str
    characteristics: Dict[str, Any]
    best_engines: List[Tuple[str, float]]  # (engine_name, success_rate)
    processing_complexity: float
    typical_confidence_range: Tuple[float, float]
    optimal_preprocessing: List[str]
    sample_count: int
    last_updated: datetime


class AdaptiveLearningSystem:
    """
    Adaptive learning system that continuously improves OCR orchestration
    by learning from historical performance and outcomes
    """
    
    def __init__(self, data_dir: Optional[str] = None):
        """Initialize the adaptive learning system"""
        self.data_dir = Path(data_dir) if data_dir else Path("learning_data")
        self.data_dir.mkdir(exist_ok=True, parents=True)
        
        # Database for storing learning records
        self.db_path = self.data_dir / "learning_database.sqlite"
        self.connection = None
        self.db_lock = threading.RLock()  # Reentrant lock for database operations
        
        # In-memory caches
        self.engine_stats: Dict[str, EnginePerformanceStats] = {}
        self.document_profiles: Dict[str, DocumentTypeProfile] = {}
        self.learning_records: deque = deque(maxlen=10000)  # Keep recent records in memory
        
        # Learning parameters
        self.min_samples_for_learning = 10
        self.confidence_prediction_window = 100  # Records to consider for trend analysis
        self.performance_decay_factor = 0.95  # Weight recent performance more heavily
        
        # Setup logging
        self.logger = logging.getLogger("AdaptiveLearningSystem")
        self.logger.setLevel(logging.INFO)
        
        # Initialize database and load existing data
        self._initialize_database()
        self._load_existing_data()
        
        self.logger.info("Adaptive Learning System initialized")

    def _initialize_database(self):
        """Initialize SQLite database for persistent storage"""
        with self.db_lock:
            self.connection = get_connection(self.db_path, check_same_thread=False)

            # Create tables
            initialize_table(self.connection, "learning_records", """
                CREATE TABLE learning_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    document_hash TEXT NOT NULL,
                    document_profile TEXT NOT NULL,
                    engine_name TEXT NOT NULL,
                    engine_config TEXT NOT NULL,
                    predicted_confidence REAL NOT NULL,
                    actual_confidence REAL NOT NULL,
                    processing_time REAL NOT NULL,
                    text_length INTEGER NOT NULL,
                    success BOOLEAN NOT NULL,
                    validation_score REAL,
                    user_feedback INTEGER
                )
            """)

            initialize_table(self.connection, "engine_performance", """
                CREATE TABLE engine_performance (
                    engine_name TEXT PRIMARY KEY,
                    stats TEXT NOT NULL,
                    last_updated TEXT NOT NULL
                )
            """)

            initialize_table(self.connection, "document_profiles", """
                CREATE TABLE document_profiles (
                    document_type TEXT PRIMARY KEY,
                    profile_data TEXT NOT NULL,
                    last_updated TEXT NOT NULL
                )
            """)

            # Create indices for faster queries
            execute_safe(self.connection, "CREATE INDEX IF NOT EXISTS idx_timestamp ON learning_records (timestamp)", commit=True)
            execute_safe(self.connection, "CREATE INDEX IF NOT EXISTS idx_engine ON learning_records (engine_name)", commit=True)
            execute_safe(self.connection, "CREATE INDEX IF NOT EXISTS idx_document_hash ON learning_records (document_hash)", commit=True)

    def _load_existing_data(self):
        """Load existing data from database into memory"""
        try:
            # Load engine performance stats
            cursor = self.connection.cursor()
            cursor.execute("SELECT engine_name, stats FROM engine_performance")
            
            for engine_name, stats_json in cursor.fetchall():
                try:
                    stats_dict = json.loads(stats_json)
                    self.engine_stats[engine_name] = EnginePerformanceStats(**stats_dict)
                except (json.JSONDecodeError, TypeError) as e:
                    self.logger.warning(f"Failed to load stats for engine {engine_name}: {e}")
            
            # Load document profiles
            cursor.execute("SELECT document_type, profile_data FROM document_profiles")
            
            for doc_type, profile_json in cursor.fetchall():
                try:
                    profile_dict = json.loads(profile_json)
                    # Handle datetime conversion
                    if 'last_updated' in profile_dict:
                        profile_dict['last_updated'] = datetime.fromisoformat(profile_dict['last_updated'])
                    self.document_profiles[doc_type] = DocumentTypeProfile(**profile_dict)
                except (json.JSONDecodeError, TypeError) as e:
                    self.logger.warning(f"Failed to load profile for document type {doc_type}: {e}")
            
            # Load recent learning records into memory
            cursor.execute("""
                SELECT * FROM learning_records 
                ORDER BY timestamp DESC 
                LIMIT ?
            """, (self.learning_records.maxlen,))
            
            for row in cursor.fetchall():
                try:
                    record = LearningRecord(
                        timestamp=datetime.fromisoformat(row[1]),
                        document_hash=row[2],
                        document_profile=json.loads(row[3]),
                        engine_name=row[4],
                        engine_config=json.loads(row[5]),
                        predicted_confidence=row[6],
                        actual_confidence=row[7],
                        processing_time=row[8],
                        text_length=row[9],
                        success=bool(row[10]),
                        validation_score=row[11],
                        user_feedback=row[12]
                    )
                    self.learning_records.appendleft(record)
                except (json.JSONDecodeError, ValueError) as e:
                    self.logger.warning(f"Failed to load learning record: {e}")
            
            self.logger.info(f"Loaded {len(self.engine_stats)} engine profiles, "
                           f"{len(self.document_profiles)} document profiles, "
                           f"{len(self.learning_records)} recent records")
                           
        except Exception as e:
            self.logger.error(f"Failed to load existing data: {e}")

    def record_ocr_result(
        self,
        document_profile: DocumentProfile,
        engine_name: str,
        engine_config: EngineConfig,
        predicted_confidence: float,
        actual_result: Dict[str, Any],
        processing_time: float
    ) -> LearningRecord:
        """
        Record a new OCR result for learning
        
        Args:
            document_profile: Profile of the processed document
            engine_name: Name of the OCR engine used
            engine_config: Configuration used for the engine
            predicted_confidence: Confidence predicted before processing
            actual_result: Actual OCR result with confidence and text
            processing_time: Time taken for processing
            
        Returns:
            Created learning record
        """
        # Create learning record
        record = LearningRecord(
            timestamp=datetime.now(),
            document_hash=self._generate_document_hash(document_profile),
            document_profile=self._serialize_document_profile(document_profile),
            engine_name=engine_name,
            engine_config=asdict(engine_config),
            predicted_confidence=predicted_confidence,
            actual_confidence=actual_result.get('confidence', 0.0),
            processing_time=processing_time,
            text_length=len(actual_result.get('text', '')),
            success=len(actual_result.get('text', '').strip()) > 0
        )
        
        # Add to in-memory storage
        self.learning_records.append(record)
        
        # Store in database
        self._store_learning_record(record)
        
        # Update engine statistics
        self._update_engine_statistics(record)
        
        # Update document type profiles
        self._update_document_profile(record, document_profile)
        
        self.logger.debug(f"Recorded learning result for {engine_name}: "
                         f"predicted={predicted_confidence:.3f}, "
                         f"actual={record.actual_confidence:.3f}")
        
        return record

    def predict_engine_confidence(
        self,
        document_profile: DocumentProfile,
        engine_name: str,
        engine_config: EngineConfig
    ) -> float:
        """
        Predict the confidence an engine will achieve for a document
        
        Args:
            document_profile: Profile of the document to process
            engine_name: Name of the OCR engine
            engine_config: Configuration for the engine
            
        Returns:
            Predicted confidence score (0.0 to 1.0)
        """
        # Get document type
        doc_type = self._classify_document_type(document_profile)
        
        # Base prediction from engine statistics
        base_confidence = 0.5  # Default
        
        if engine_name in self.engine_stats:
            engine_stats = self.engine_stats[engine_name]
            base_confidence = engine_stats.average_confidence
            
            # Adjust based on document type suitability
            if doc_type in engine_stats.best_document_types:
                base_confidence = min(base_confidence * 1.2, 1.0)
            elif doc_type in engine_stats.worst_document_types:
                base_confidence = max(base_confidence * 0.8, 0.0)
        
        # Adjust based on document characteristics
        quality_factor = document_profile.quality.overall_score
        complexity_factor = 1.0 - (document_profile.content.text_complexity / 10.0)  # Assume 0-10 scale
        
        # Combine factors
        predicted_confidence = base_confidence * quality_factor * complexity_factor
        
        # Apply machine learning if enough data is available
        if len(self.learning_records) >= self.min_samples_for_learning:
            ml_adjustment = self._apply_ml_prediction(document_profile, engine_name, predicted_confidence)
            predicted_confidence = (predicted_confidence + ml_adjustment) / 2.0
        
        return max(0.0, min(1.0, predicted_confidence))

    def get_engine_ranking(
        self,
        document_profile: DocumentProfile,
        available_engines: List[str]
    ) -> List[Tuple[str, float]]:
        """
        Rank available engines by predicted performance for a document
        
        Args:
            document_profile: Profile of the document to process
            available_engines: List of available engine names
            
        Returns:
            List of (engine_name, predicted_confidence) tuples, sorted by confidence
        """
        rankings = []
        
        for engine_name in available_engines:
            # Use default configuration for prediction
            default_config = EngineConfig(
                name=engine_name,
                parameters={},
                confidence_weight=1.0
            )
            
            predicted_confidence = self.predict_engine_confidence(
                document_profile, engine_name, default_config
            )
            
            rankings.append((engine_name, predicted_confidence))
        
        # Sort by predicted confidence (descending)
        rankings.sort(key=lambda x: x[1], reverse=True)
        
        return rankings

    def get_optimal_preprocessing(self, document_profile: DocumentProfile) -> List[str]:
        """
        Recommend optimal preprocessing steps based on learning
        
        Args:
            document_profile: Profile of the document to process
            
        Returns:
            List of recommended preprocessing step names
        """
        doc_type = self._classify_document_type(document_profile)
        
        if doc_type in self.document_profiles:
            return self.document_profiles[doc_type].optimal_preprocessing.copy()
        
        # Default preprocessing based on document characteristics
        preprocessing = []
        
        if document_profile.quality.noise_level > 0.3:
            preprocessing.append("noise_reduction")
        
        if document_profile.quality.sharpness_score < 0.7:
            preprocessing.append("sharpening")
        
        if abs(document_profile.geometry.skew_angle) > 1.0:
            preprocessing.append("skew_correction")
        
        if document_profile.quality.contrast_score < 0.6:
            preprocessing.append("contrast_enhancement")
        
        return preprocessing

    def get_performance_report(self, days: int = 30) -> Dict[str, Any]:
        """
        Generate a performance report for the specified time period
        
        Args:
            days: Number of days to include in the report
            
        Returns:
            Comprehensive performance report
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        
        # Filter recent records
        recent_records = [
            record for record in self.learning_records
            if record.timestamp >= cutoff_date
        ]
        
        if not recent_records:
            return {
                'period_days': days,
                'total_processed': 0,
                'message': 'No data available for the specified period'
            }
        
        # Overall statistics
        total_processed = len(recent_records)
        successful_processes = sum(1 for r in recent_records if r.success)
        success_rate = successful_processes / total_processed if total_processed > 0 else 0.0
        
        # Engine performance
        engine_performance = {}
        for engine_name in set(r.engine_name for r in recent_records):
            engine_records = [r for r in recent_records if r.engine_name == engine_name]
            
            engine_performance[engine_name] = {
                'processed': len(engine_records),
                'success_rate': sum(1 for r in engine_records if r.success) / len(engine_records),
                'average_confidence': mean([r.actual_confidence for r in engine_records]),
                'average_processing_time': mean([r.processing_time for r in engine_records]),
                'confidence_accuracy': self._calculate_confidence_accuracy(engine_records)
            }
        
        # Document type analysis
        doc_type_performance = {}
        for record in recent_records:
            doc_type = self._extract_document_type_from_profile(record.document_profile)
            if doc_type not in doc_type_performance:
                doc_type_performance[doc_type] = []
            doc_type_performance[doc_type].append(record)
        
        doc_type_stats = {}
        for doc_type, records in doc_type_performance.items():
            doc_type_stats[doc_type] = {
                'processed': len(records),
                'success_rate': sum(1 for r in records if r.success) / len(records),
                'average_confidence': mean([r.actual_confidence for r in records])
            }
        
        # Learning effectiveness
        prediction_errors = [
            abs(r.predicted_confidence - r.actual_confidence)
            for r in recent_records
        ]
        
        return {
            'period_days': days,
            'total_processed': total_processed,
            'overall_success_rate': success_rate,
            'average_prediction_error': mean(prediction_errors) if prediction_errors else 0.0,
            'engine_performance': engine_performance,
            'document_type_performance': doc_type_stats,
            'learning_records_count': len(self.learning_records),
            'active_engines': len(self.engine_stats),
            'active_document_types': len(self.document_profiles),
            'generated_at': datetime.now().isoformat()
        }

    def _generate_document_hash(self, document_profile: DocumentProfile) -> str:
        """Generate a consistent hash for a document profile"""
        import hashlib
        
        # Create a deterministic representation
        profile_str = (
            f"{document_profile.geometry.dimensions}"
            f"{document_profile.quality.overall_score}"
            f"{document_profile.content.detected_scripts}"
            f"{document_profile.content.text_complexity}"
        )
        
        return hashlib.sha256(profile_str.encode()).hexdigest()

    def _serialize_document_profile(self, document_profile: DocumentProfile) -> Dict[str, Any]:
        """Serialize document profile for storage"""
        # Convert to dictionary format for JSON serialization
        return {
            'geometry': {
                'dimensions': document_profile.geometry.dimensions,
                'skew_angle': document_profile.geometry.skew_angle
            },
            'quality': {
                'overall_score': document_profile.quality.overall_score,
                'sharpness_score': document_profile.quality.sharpness_score,
                'contrast_score': document_profile.quality.contrast_score,
                'noise_level': document_profile.quality.noise_level
            },
            'content': {
                'detected_scripts': document_profile.content.detected_scripts,
                'text_complexity': document_profile.content.text_complexity,
                'estimated_text_amount': document_profile.content.estimated_text_amount
            }
        }

    def _store_learning_record(self, record: LearningRecord):
        """Store a learning record in the database"""
        try:
            with self.db_lock:
                cursor = self.connection.cursor()
                cursor.execute("""
                    INSERT INTO learning_records (
                        timestamp, document_hash, document_profile, engine_name,
                        engine_config, predicted_confidence, actual_confidence,
                        processing_time, text_length, success, validation_score, user_feedback
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.timestamp.isoformat(),
                    record.document_hash,
                    json.dumps(record.document_profile),
                    record.engine_name,
                    json.dumps(record.engine_config),
                    record.predicted_confidence,
                    record.actual_confidence,
                    record.processing_time,
                    record.text_length,
                    record.success,
                    record.validation_score,
                    record.user_feedback
                ))
                self.connection.commit()
        except Exception as e:
            self.logger.error(f"Failed to store learning record: {e}")

    def _update_engine_statistics(self, record: LearningRecord):
        """Update engine performance statistics"""
        engine_name = record.engine_name
        
        if engine_name not in self.engine_stats:
            self.engine_stats[engine_name] = EnginePerformanceStats(
                engine_name=engine_name,
                total_processed=0,
                success_count=0,
                average_confidence=0.0,
                average_processing_time=0.0,
                average_accuracy=0.0,
                best_document_types=[],
                worst_document_types=[],
                confidence_reliability=0.0,
                recent_trend='stable',
                last_updated=datetime.now(),
                performance_history=[]
            )
        
        stats = self.engine_stats[engine_name]
        
        # Update counters
        stats.total_processed += 1
        if record.success:
            stats.success_count += 1
        
        # Update running averages with decay factor
        decay = self.performance_decay_factor
        stats.average_confidence = (
            stats.average_confidence * decay + record.actual_confidence * (1 - decay)
        )
        stats.average_processing_time = (
            stats.average_processing_time * decay + record.processing_time * (1 - decay)
        )
        
        # Update confidence reliability
        confidence_error = abs(record.predicted_confidence - record.actual_confidence)
        if hasattr(stats, 'confidence_reliability'):
            stats.confidence_reliability = (
                stats.confidence_reliability * decay + (1.0 - confidence_error) * (1 - decay)
            )
        else:
            stats.confidence_reliability = 1.0 - confidence_error
        
        # Update performance history
        stats.performance_history.append(record.actual_confidence)
        if len(stats.performance_history) > 100:  # Keep last 100 records
            stats.performance_history = stats.performance_history[-100:]
        
        # Determine recent trend
        if len(stats.performance_history) >= 10:
            recent_half = stats.performance_history[-5:]
            older_half = stats.performance_history[-10:-5]
            recent_avg = mean(recent_half)
            older_avg = mean(older_half)
            
            if recent_avg > older_avg + 0.05:
                stats.recent_trend = 'improving'
            elif recent_avg < older_avg - 0.05:
                stats.recent_trend = 'declining'
            else:
                stats.recent_trend = 'stable'
        
        stats.last_updated = datetime.now()
        
        # Persist to database
        self._persist_engine_stats(engine_name, stats)

    def _update_document_profile(self, record: LearningRecord, document_profile: DocumentProfile):
        """Update document type profiles based on learning"""
        doc_type = self._classify_document_type(document_profile)
        
        if doc_type not in self.document_profiles:
            self.document_profiles[doc_type] = DocumentTypeProfile(
                document_type=doc_type,
                characteristics={},
                best_engines=[],
                processing_complexity=0.5,
                typical_confidence_range=(0.0, 1.0),
                optimal_preprocessing=[],
                sample_count=0,
                last_updated=datetime.now()
            )
        
        profile = self.document_profiles[doc_type]
        profile.sample_count += 1
        profile.last_updated = datetime.now()
        
        # Update best engines list
        engine_performance = (record.engine_name, 1.0 if record.success else 0.0)
        
        # Update or add engine performance
        updated = False
        for i, (engine, score) in enumerate(profile.best_engines):
            if engine == record.engine_name:
                # Update existing engine score with running average
                new_score = (score + engine_performance[1]) / 2.0
                profile.best_engines[i] = (engine, new_score)
                updated = True
                break
        
        if not updated:
            profile.best_engines.append(engine_performance)
        
        # Sort and keep top engines
        profile.best_engines.sort(key=lambda x: x[1], reverse=True)
        profile.best_engines = profile.best_engines[:5]  # Keep top 5
        
        # Persist to database
        self._persist_document_profile(doc_type, profile)

    def _classify_document_type(self, document_profile: DocumentProfile) -> str:
        """Classify document type based on profile characteristics"""
        # Simple classification based on characteristics
        if hasattr(document_profile.content, 'estimated_text_amount'):
            text_amount = document_profile.content.estimated_text_amount
        else:
            text_amount = 0.5  # Default
        
        scripts = document_profile.content.detected_scripts
        quality = document_profile.quality.overall_score
        
        # Classification logic
        if 'english' in scripts and text_amount > 0.7:
            if quality > 0.8:
                return 'high_quality_prescription'
            else:
                return 'low_quality_prescription'
        elif len(scripts) > 1:
            return 'multilingual_document'
        elif quality < 0.5:
            return 'poor_quality_document'
        else:
            return 'standard_document'

    def _extract_document_type_from_profile(self, profile_dict: Dict[str, Any]) -> str:
        """Extract document type from serialized profile"""
        # Simple extraction from stored profile
        scripts = profile_dict.get('content', {}).get('detected_scripts', ['english'])
        quality = profile_dict.get('quality', {}).get('overall_score', 0.5)
        
        if 'english' in scripts and quality > 0.7:
            return 'prescription'
        elif len(scripts) > 1:
            return 'multilingual'
        else:
            return 'standard'

    def _apply_ml_prediction(
        self,
        document_profile: DocumentProfile,
        engine_name: str,
        base_prediction: float
    ) -> float:
        """Apply machine learning to improve prediction accuracy"""
        
        # Get relevant historical records
        relevant_records = [
            record for record in list(self.learning_records)[-self.confidence_prediction_window:]
            if record.engine_name == engine_name
        ]
        
        if len(relevant_records) < 5:
            return base_prediction
        
        # Simple linear correlation adjustment
        prediction_errors = [
            record.actual_confidence - record.predicted_confidence
            for record in relevant_records
        ]
        
        # Calculate average prediction bias
        avg_bias = mean(prediction_errors)
        
        # Apply bias correction
        adjusted_prediction = base_prediction + (avg_bias * 0.3)  # Damped correction
        
        return max(0.0, min(1.0, adjusted_prediction))

    def _calculate_confidence_accuracy(self, records: List[LearningRecord]) -> float:
        """Calculate how accurately confidence was predicted"""
        if not records:
            return 0.0
        
        errors = [
            abs(record.predicted_confidence - record.actual_confidence)
            for record in records
        ]
        
        # Convert error to accuracy (lower error = higher accuracy)
        avg_error = mean(errors)
        return max(0.0, 1.0 - avg_error)

    def _persist_engine_stats(self, engine_name: str, stats: EnginePerformanceStats):
        """Persist engine statistics to database"""
        try:
            stats_dict = asdict(stats)
            # Handle datetime serialization
            stats_dict['last_updated'] = stats.last_updated.isoformat()
            
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO engine_performance (engine_name, stats, last_updated)
                VALUES (?, ?, ?)
            """, (
                engine_name,
                json.dumps(stats_dict),
                stats.last_updated.isoformat()
            ))
            self.connection.commit()
        except Exception as e:
            self.logger.error(f"Failed to persist engine stats for {engine_name}: {e}")

    def _persist_document_profile(self, doc_type: str, profile: DocumentTypeProfile):
        """Persist document profile to database"""
        try:
            profile_dict = asdict(profile)
            # Handle datetime serialization
            profile_dict['last_updated'] = profile.last_updated.isoformat()
            
            cursor = self.connection.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO document_profiles (document_type, profile_data, last_updated)
                VALUES (?, ?, ?)
            """, (
                doc_type,
                json.dumps(profile_dict),
                profile.last_updated.isoformat()
            ))
            self.connection.commit()
        except Exception as e:
            self.logger.error(f"Failed to persist document profile for {doc_type}: {e}")

    def add_user_feedback(self, document_hash: str, rating: int):
        """Add user feedback for a processed document"""
        if not (1 <= rating <= 5):
            raise ValueError("Rating must be between 1 and 5")
        
        try:
            with self.db_lock:
                cursor = self.connection.cursor()
                cursor.execute("""
                    UPDATE learning_records 
                    SET user_feedback = ? 
                    WHERE document_hash = ? AND user_feedback IS NULL
                """, (rating, document_hash))
                
                if cursor.rowcount > 0:
                    self.connection.commit()
                    self.logger.info(f"Added user feedback ({rating}) for document {document_hash}")
                    return True
                else:
                    self.logger.warning(f"No matching record found for document {document_hash}")
                    return False
                
        except Exception as e:
            self.logger.error(f"Failed to add user feedback: {e}")
            return False

    def export_learning_data(self, output_path: str) -> bool:
        """Export learning data for external analysis"""
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Export to JSON
            export_data = {
                'engine_stats': {
                    name: asdict(stats) for name, stats in self.engine_stats.items()
                },
                'document_profiles': {
                    doc_type: asdict(profile) for doc_type, profile in self.document_profiles.items()
                },
                'recent_records': [
                    {
                        'timestamp': record.timestamp.isoformat(),
                        'engine_name': record.engine_name,
                        'predicted_confidence': record.predicted_confidence,
                        'actual_confidence': record.actual_confidence,
                        'processing_time': record.processing_time,
                        'success': record.success
                    }
                    for record in list(self.learning_records)[-1000:]  # Last 1000 records
                ],
                'export_timestamp': datetime.now().isoformat()
            }
            
            # Handle datetime serialization
            for stats in export_data['engine_stats'].values():
                stats['last_updated'] = stats['last_updated'] if isinstance(stats['last_updated'], str) else stats['last_updated'].isoformat()
            
            for profile in export_data['document_profiles'].values():
                profile['last_updated'] = profile['last_updated'] if isinstance(profile['last_updated'], str) else profile['last_updated'].isoformat()
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Learning data exported to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export learning data: {e}")
            return False

    def cleanup_old_records(self, days_to_keep: int = 90):
        """Clean up old learning records to manage database size"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            
            cursor = self.connection.cursor()
            cursor.execute("""
                DELETE FROM learning_records 
                WHERE timestamp < ?
            """, (cutoff_date.isoformat(),))
            
            deleted_count = cursor.rowcount
            self.connection.commit()
            
            self.logger.info(f"Cleaned up {deleted_count} old learning records")
            return deleted_count
            
        except Exception as e:
            self.logger.error(f"Failed to cleanup old records: {e}")
            return 0

    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            self.logger.info("Adaptive Learning System closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb):
        self.close()