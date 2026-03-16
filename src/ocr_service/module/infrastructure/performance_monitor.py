#!/usr/bin/env python3
"""
Production Performance Monitor

Comprehensive monitoring system for healthcare OCR production environments:
- Real-time performance metrics collection
- Resource usage monitoring
- OCR accuracy tracking
- System health checks
- Alert generation
- Performance optimization recommendations
"""

import time
import psutil
import logging
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, asdict
from pathlib import Path
import json
from collections import deque, defaultdict
import asyncio


@dataclass
class PerformanceMetrics:
    """Container for performance metrics"""
    timestamp: str
    processing_time: float
    memory_usage_mb: float
    cpu_percent: float
    disk_usage_percent: float
    active_threads: int
    queue_size: int
    documents_processed: int
    errors_count: int
    average_confidence: float


@dataclass
class OCRAccuracyMetrics:
    """Container for OCR accuracy metrics"""
    timestamp: str
    document_type: str
    character_accuracy: float
    word_accuracy: float
    confidence_score: float
    processing_engine: str
    document_id: str


@dataclass
class SystemAlert:
    """Container for system alerts"""
    timestamp: str
    alert_type: str
    severity: str  # "low", "medium", "high", "critical"
    message: str
    metric_value: float
    threshold: float
    component: str


class MetricsCollector:
    """Collects system and application metrics"""
    
    def __init__(self):
        self.process = psutil.Process()
        self.start_time = time.time()
        self.document_count = 0
        self.error_count = 0
        self.confidence_scores = deque(maxlen=1000)
        self.processing_times = deque(maxlen=1000)
        
    def get_system_metrics(self) -> Dict[str, float]:
        """Get current system metrics"""
        return {
            "memory_usage_mb": self.process.memory_info().rss / 1024 / 1024,
            "cpu_percent": self.process.cpu_percent(),
            "disk_usage_percent": psutil.disk_usage('/').percent,
            "active_threads": threading.active_count(),
            "uptime_seconds": time.time() - self.start_time
        }
    
    def record_document_processing(self, processing_time: float, confidence: float):
        """Record document processing metrics"""
        self.document_count += 1
        self.processing_times.append(processing_time)
        self.confidence_scores.append(confidence)
    
    def record_error(self):
        """Record an error occurrence"""
        self.error_count += 1
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary statistics"""
        avg_processing_time = sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0
        avg_confidence = sum(self.confidence_scores) / len(self.confidence_scores) if self.confidence_scores else 0
        
        return {
            "documents_processed": self.document_count,
            "errors_count": self.error_count,
            "error_rate": self.error_count / max(self.document_count, 1),
            "average_processing_time": avg_processing_time,
            "average_confidence": avg_confidence,
            "throughput_per_hour": self.document_count / ((time.time() - self.start_time) / 3600)
        }


class PerformanceAlertManager:
    """Manages system alerts and notifications"""
    
    def __init__(self):
        self.alert_thresholds = {
            "memory_usage_mb": {"high": 1000, "critical": 2000},
            "cpu_percent": {"high": 80, "critical": 95},
            "disk_usage_percent": {"high": 85, "critical": 95},
            "error_rate": {"medium": 0.05, "high": 0.10, "critical": 0.20},
            "processing_time": {"medium": 10, "high": 30, "critical": 60},
            "confidence_score": {"low": 0.70, "medium": 0.60, "high": 0.50}
        }
        self.active_alerts = {}
        self.alert_callbacks: List[Callable] = []
        
    def add_alert_callback(self, callback: Callable[[SystemAlert], None]):
        """Add callback for alert notifications"""
        self.alert_callbacks.append(callback)
    
    def check_metrics(self, metrics: PerformanceMetrics) -> List[SystemAlert]:
        """Check metrics against thresholds and generate alerts"""
        alerts = []
        
        # Check memory usage
        memory_alert = self._check_threshold(
            "memory_usage", metrics.memory_usage_mb, 
            self.alert_thresholds["memory_usage_mb"]
        )
        if memory_alert:
            alerts.append(memory_alert)
        
        # Check CPU usage
        cpu_alert = self._check_threshold(
            "cpu_usage", metrics.cpu_percent,
            self.alert_thresholds["cpu_percent"]
        )
        if cpu_alert:
            alerts.append(cpu_alert)
        
        # Check disk usage
        disk_alert = self._check_threshold(
            "disk_usage", metrics.disk_usage_percent,
            self.alert_thresholds["disk_usage_percent"]
        )
        if disk_alert:
            alerts.append(disk_alert)
        
        # Check error rate
        error_rate = metrics.errors_count / max(metrics.documents_processed, 1)
        error_alert = self._check_threshold(
            "error_rate", error_rate,
            self.alert_thresholds["error_rate"]
        )
        if error_alert:
            alerts.append(error_alert)
        
        # Check confidence score (inverse threshold - lower is worse)
        if metrics.average_confidence < self.alert_thresholds["confidence_score"]["high"]:
            confidence_alert = SystemAlert(
                timestamp=datetime.now().isoformat(),
                alert_type="low_confidence",
                severity="high",
                message=f"Average OCR confidence is low: {metrics.average_confidence:.2f}",
                metric_value=metrics.average_confidence,
                threshold=self.alert_thresholds["confidence_score"]["high"],
                component="ocr_engine"
            )
            alerts.append(confidence_alert)
        
        # Notify callbacks
        for alert in alerts:
            for callback in self.alert_callbacks:
                try:
                    callback(alert)
                except Exception as e:
                    logging.error(f"Alert callback error: {e}")
        
        return alerts
    
    def _check_threshold(self, metric_name: str, value: float, 
                        thresholds: Dict[str, float]) -> Optional[SystemAlert]:
        """Check a metric against its thresholds"""
        for severity, threshold in sorted(thresholds.items(), 
                                        key=lambda x: x[1], reverse=True):
            if value >= threshold:
                return SystemAlert(
                    timestamp=datetime.now().isoformat(),
                    alert_type=metric_name,
                    severity=severity,
                    message=f"{metric_name} is {severity}: {value:.2f} (threshold: {threshold})",
                    metric_value=value,
                    threshold=threshold,
                    component="system"
                )
        return None


class PerformanceOptimizer:
    """Provides performance optimization recommendations"""
    
    def __init__(self):
        self.optimization_history = deque(maxlen=100)
        
    def analyze_performance(self, metrics_history: List[PerformanceMetrics]) -> List[str]:
        """Analyze performance and provide optimization recommendations"""
        recommendations = []
        
        if not metrics_history:
            return recommendations
        
        recent_metrics = metrics_history[-10:]  # Last 10 measurements
        
        # Memory usage analysis
        avg_memory = sum(m.memory_usage_mb for m in recent_metrics) / len(recent_metrics)
        if avg_memory > 800:
            recommendations.append(
                "High memory usage detected. Consider implementing more aggressive caching cleanup."
            )
        
        # CPU usage analysis
        avg_cpu = sum(m.cpu_percent for m in recent_metrics) / len(recent_metrics)
        if avg_cpu > 70:
            recommendations.append(
                "High CPU usage. Consider reducing preprocessing steps or using faster algorithms."
            )
        
        # Processing time analysis
        processing_times = [m.processing_time for m in recent_metrics if m.processing_time > 0]
        if processing_times:
            avg_processing_time = sum(processing_times) / len(processing_times)
            if avg_processing_time > 15:
                recommendations.append(
                    "Slow processing detected. Consider optimizing OCR engine settings or using parallel processing."
                )
        
        # Queue size analysis
        avg_queue_size = sum(m.queue_size for m in recent_metrics) / len(recent_metrics)
        if avg_queue_size > 10:
            recommendations.append(
                "Large queue detected. Consider scaling up processing capacity or optimizing bottlenecks."
            )
        
        # Confidence analysis
        avg_confidence = sum(m.average_confidence for m in recent_metrics) / len(recent_metrics)
        if avg_confidence < 0.80:
            recommendations.append(
                "Low OCR confidence scores. Consider improving preprocessing or using multiple OCR engines."
            )
        
        # Error rate analysis
        total_docs = sum(m.documents_processed for m in recent_metrics)
        total_errors = sum(m.errors_count for m in recent_metrics)
        error_rate = total_errors / max(total_docs, 1)
        if error_rate > 0.05:
            recommendations.append(
                "High error rate detected. Review error logs and improve input validation."
            )
        
        return recommendations
    
    def get_configuration_recommendations(self, metrics: PerformanceMetrics) -> Dict[str, Any]:
        """Get specific configuration recommendations"""
        recommendations = {}
        
        # OCR engine recommendations
        if metrics.average_confidence < 0.75:
            recommendations["ocr_engine"] = {
                "use_multiple_engines": True,
                "enable_preprocessing": True,
                "confidence_threshold": 0.80
            }
        
        # Memory management recommendations
        if metrics.memory_usage_mb > 1000:
            recommendations["memory"] = {
                "enable_cache_cleanup": True,
                "max_cache_size": "500MB",
                "garbage_collection_frequency": "aggressive"
            }
        
        # Processing recommendations
        if metrics.processing_time > 10:
            recommendations["processing"] = {
                "enable_parallel_processing": True,
                "worker_threads": min(4, psutil.cpu_count()),
                "batch_size": 5
            }
        
        return recommendations


class ProductionMonitor:
    """Main production monitoring system"""
    
    def __init__(self, log_file: Optional[Path] = None):
        self.metrics_collector = MetricsCollector()
        self.alert_manager = PerformanceAlertManager()
        self.performance_optimizer = PerformanceOptimizer()
        
        self.metrics_history = deque(maxlen=1000)
        self.accuracy_history = deque(maxlen=1000)
        self.alerts_history = deque(maxlen=500)
        
        self.monitoring_active = False
        self.monitor_thread = None
        self.monitor_interval = 30  # seconds
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if log_file:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def start_monitoring(self):
        """Start continuous monitoring"""
        if self.monitoring_active:
            return
        
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
        self.logger.info("Production monitoring started")
    
    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        self.logger.info("Production monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop"""
        while self.monitoring_active:
            try:
                # Collect metrics
                system_metrics = self.metrics_collector.get_system_metrics()
                performance_summary = self.metrics_collector.get_performance_summary()
                
                # Create metrics object
                metrics = PerformanceMetrics(
                    timestamp=datetime.now().isoformat(),
                    processing_time=performance_summary.get("average_processing_time", 0),
                    memory_usage_mb=system_metrics["memory_usage_mb"],
                    cpu_percent=system_metrics["cpu_percent"],
                    disk_usage_percent=system_metrics["disk_usage_percent"],
                    active_threads=system_metrics["active_threads"],
                    queue_size=0,  # Would be populated by queue monitoring
                    documents_processed=performance_summary["documents_processed"],
                    errors_count=performance_summary["errors_count"],
                    average_confidence=performance_summary["average_confidence"]
                )
                
                # Store metrics
                self.metrics_history.append(metrics)
                
                # Check for alerts
                alerts = self.alert_manager.check_metrics(metrics)
                self.alerts_history.extend(alerts)
                
                # Log metrics
                self.logger.info(f"Metrics collected: {asdict(metrics)}")
                
                # Log alerts
                for alert in alerts:
                    self.logger.warning(f"Alert: {alert.message}")
                
                time.sleep(self.monitor_interval)
                
            except Exception as e:
                self.logger.error(f"Monitoring error: {e}")
                time.sleep(self.monitor_interval)
    
    def record_document_processing(self, document_id: str, processing_time: float, 
                                 confidence: float, document_type: str = "unknown",
                                 engine: str = "tesseract"):
        """Record document processing metrics"""
        self.metrics_collector.record_document_processing(processing_time, confidence)
        
        # Record accuracy metrics
        accuracy_metrics = OCRAccuracyMetrics(
            timestamp=datetime.now().isoformat(),
            document_type=document_type,
            character_accuracy=0.0,  # Would be calculated if ground truth available
            word_accuracy=0.0,       # Would be calculated if ground truth available
            confidence_score=confidence,
            processing_engine=engine,
            document_id=document_id
        )
        self.accuracy_history.append(accuracy_metrics)
    
    def record_error(self, error_type: str, error_message: str):
        """Record error occurrence"""
        self.metrics_collector.record_error()
        self.logger.error(f"Error recorded: {error_type} - {error_message}")
    
    def get_current_metrics(self) -> Optional[PerformanceMetrics]:
        """Get the most recent metrics"""
        return self.metrics_history[-1] if self.metrics_history else None
    
    def get_metrics_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get metrics summary for the specified time period"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_metrics = [
            m for m in self.metrics_history 
            if datetime.fromisoformat(m.timestamp) >= cutoff_time
        ]
        
        if not recent_metrics:
            return {}
        
        return {
            "period_hours": hours,
            "total_documents": sum(m.documents_processed for m in recent_metrics),
            "total_errors": sum(m.errors_count for m in recent_metrics),
            "average_processing_time": sum(m.processing_time for m in recent_metrics) / len(recent_metrics),
            "average_memory_usage": sum(m.memory_usage_mb for m in recent_metrics) / len(recent_metrics),
            "average_cpu_usage": sum(m.cpu_percent for m in recent_metrics) / len(recent_metrics),
            "average_confidence": sum(m.average_confidence for m in recent_metrics) / len(recent_metrics),
            "peak_memory_usage": max(m.memory_usage_mb for m in recent_metrics),
            "peak_cpu_usage": max(m.cpu_percent for m in recent_metrics)
        }
    
    def get_optimization_recommendations(self) -> List[str]:
        """Get performance optimization recommendations"""
        return self.performance_optimizer.analyze_performance(list(self.metrics_history))
    
    def get_active_alerts(self, severity: Optional[str] = None) -> List[SystemAlert]:
        """Get active alerts, optionally filtered by severity"""
        recent_alerts = [
            alert for alert in self.alerts_history
            if datetime.fromisoformat(alert.timestamp) >= datetime.now() - timedelta(hours=1)
        ]
        
        if severity:
            recent_alerts = [alert for alert in recent_alerts if alert.severity == severity]
        
        return recent_alerts
    
    def export_metrics(self, file_path: Path, format: str = "json"):
        """Export metrics to file"""
        data = {
            "export_timestamp": datetime.now().isoformat(),
            "metrics_history": [asdict(m) for m in self.metrics_history],
            "accuracy_history": [asdict(a) for a in self.accuracy_history],
            "alerts_history": [asdict(a) for a in self.alerts_history]
        }
        
        if format.lower() == "json":
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check"""
        current_metrics = self.get_current_metrics()
        if not current_metrics:
            return {"status": "unknown", "message": "No metrics available"}
        
        health_status = "healthy"
        issues = []
        
        # Check critical thresholds
        if current_metrics.memory_usage_mb > 2000:
            health_status = "critical"
            issues.append("Critical memory usage")
        
        if current_metrics.cpu_percent > 95:
            health_status = "critical"
            issues.append("Critical CPU usage")
        
        if current_metrics.disk_usage_percent > 95:
            health_status = "critical"
            issues.append("Critical disk usage")
        
        # Check warning thresholds
        if current_metrics.memory_usage_mb > 1000 and health_status == "healthy":
            health_status = "warning"
            issues.append("High memory usage")
        
        if current_metrics.cpu_percent > 80 and health_status == "healthy":
            health_status = "warning"
            issues.append("High CPU usage")
        
        if current_metrics.average_confidence < 0.70 and health_status == "healthy":
            health_status = "warning"
            issues.append("Low OCR confidence")
        
        return {
            "status": health_status,
            "timestamp": datetime.now().isoformat(),
            "issues": issues,
            "metrics": asdict(current_metrics),
            "uptime_seconds": time.time() - self.metrics_collector.start_time
        }


# Global monitor instance
_global_monitor: Optional[ProductionMonitor] = None


def get_monitor() -> ProductionMonitor:
    """Get or create global monitor instance"""
    global _global_monitor
    if _global_monitor is None:
        _global_monitor = ProductionMonitor()
    return _global_monitor


def start_monitoring():
    """Start global monitoring"""
    monitor = get_monitor()
    monitor.start_monitoring()


def stop_monitoring():
    """Stop global monitoring"""
    if _global_monitor:
        _global_monitor.stop_monitoring()


# Convenience functions
def record_processing(document_id: str, processing_time: float, confidence: float):
    """Record document processing (convenience function)"""
    monitor = get_monitor()
    monitor.record_document_processing(document_id, processing_time, confidence)


def record_error(error_type: str, error_message: str):
    """Record error (convenience function)"""
    monitor = get_monitor()
    monitor.record_error(error_type, error_message)


if __name__ == "__main__":
    # Example usage
    monitor = ProductionMonitor()
    
    # Start monitoring
    monitor.start_monitoring()
    
    # Simulate some processing
    import random
    for i in range(10):
        processing_time = random.uniform(2, 8)
        confidence = random.uniform(0.70, 0.95)
        monitor.record_document_processing(f"doc_{i}", processing_time, confidence)
        time.sleep(1)
    
    # Get health check
    health = monitor.health_check()
    print("Health check:", health)
    
    # Get recommendations
    recommendations = monitor.get_optimization_recommendations()
    print("Recommendations:", recommendations)
    
    # Stop monitoring
    monitor.stop_monitoring()