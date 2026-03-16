"""
Performance Monitoring and Metrics Dashboard for OCR Orchestrator
Provides real-time monitoring, alerts, and dashboard functionality
"""

import json
import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable, Tuple
import sqlite3
from statistics import mean, stdev
import psutil


@dataclass
class MetricPoint:
    """Individual metric data point"""
    timestamp: datetime
    metric_name: str
    value: float
    tags: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AlertRule:
    """Rule for triggering alerts"""
    name: str
    description: str
    metric_name: str
    condition: str  # 'gt', 'lt', 'eq', 'ge', 'le', 'ne'
    threshold: float
    enabled: bool = True
    severity: str = 'warning'  # 'info', 'warning', 'error', 'critical'
    cooldown_minutes: int = 10  # Minimum time between alerts
    last_triggered: Optional[datetime] = None
    notification_channels: List[str] = field(default_factory=list)


@dataclass
class AlertEvent:
    """Alert event record"""
    timestamp: datetime
    rule_name: str
    metric_name: str
    current_value: float
    threshold: float
    severity: str
    message: str
    acknowledged: bool = False
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None


@dataclass
class SystemHealthStatus:
    """Current system health status"""
    overall_status: str  # 'healthy', 'warning', 'critical'
    cpu_usage_percent: float
    memory_usage_mb: float
    memory_usage_percent: float
    disk_usage_percent: float
    active_tasks: int
    queue_size: int
    success_rate_24h: float
    average_processing_time: float
    error_rate_24h: float
    last_updated: datetime


class MetricsCollector:
    """Collects and stores performance metrics"""
    
    def __init__(self, data_dir: Optional[str] = None, max_memory_points: int = 10000):
        """Initialize metrics collector"""
        self.data_dir = Path(data_dir) if data_dir else Path("monitoring_data")
        self.data_dir.mkdir(exist_ok=True, parents=True)
        
        # In-memory storage for recent metrics
        self.memory_metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_memory_points))
        self.metric_aggregates: Dict[str, Dict[str, float]] = defaultdict(dict)
        
        # Database for persistent storage
        self.db_path = self.data_dir / "metrics.sqlite"
        self.connection = None
        
        # Collection settings
        self.collection_interval = 60.0  # seconds
        self.collecting = False
        self.collector_thread = None
        
        # Setup logging
        self.logger = logging.getLogger("MetricsCollector")
        
        # Initialize database
        self._initialize_database()

    def _initialize_database(self):
        """Initialize SQLite database for metrics storage"""
        from ...shared.database_utils import get_connection, initialize_table, execute_safe

        try:
            self.connection = get_connection(self.db_path, check_same_thread=False)

            # Create metrics table
            initialize_table(self.connection, "metrics", """
                CREATE TABLE metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    tags TEXT,
                    metadata TEXT
                )
            """)

            # Create indices
            execute_safe(self.connection, "CREATE INDEX IF NOT EXISTS idx_timestamp ON metrics (timestamp)", commit=True)
            execute_safe(self.connection, "CREATE INDEX IF NOT EXISTS idx_metric_name ON metrics (metric_name)", commit=True)
            execute_safe(self.connection, "CREATE INDEX IF NOT EXISTS idx_metric_timestamp ON metrics (metric_name, timestamp)", commit=True)

        except Exception as e:
            self.logger.error(f"Failed to initialize metrics database: {e}")

    def start_collection(self, interval: float = 60.0):
        """Start automatic metrics collection"""
        self.collection_interval = interval
        self.collecting = True
        
        self.collector_thread = threading.Thread(target=self._collection_loop, daemon=True)
        self.collector_thread.start()
        
        self.logger.info(f"Started metrics collection with {interval}s interval")

    def stop_collection(self):
        """Stop automatic metrics collection"""
        self.collecting = False
        if self.collector_thread:
            self.collector_thread.join(timeout=5.0)
        
        self.logger.info("Stopped metrics collection")

    def record_metric(self, metric_name: str, value: float, tags: Optional[Dict[str, str]] = None, metadata: Optional[Dict[str, Any]] = None):
        """Record a single metric point"""
        
        point = MetricPoint(
            timestamp=datetime.now(),
            metric_name=metric_name,
            value=value,
            tags=tags or {},
            metadata=metadata or {}
        )
        
        # Store in memory
        self.memory_metrics[metric_name].append(point)
        
        # Update aggregates
        self._update_aggregates(metric_name, value)
        
        # Store in database (async)
        if self.connection:
            try:
                cursor = self.connection.cursor()
                cursor.execute("""
                    INSERT INTO metrics (timestamp, metric_name, value, tags, metadata)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    point.timestamp.isoformat(),
                    metric_name,
                    value,
                    json.dumps(tags) if tags else '{}',
                    json.dumps(metadata) if metadata else '{}'
                ))
                self.connection.commit()
            except Exception as e:
                self.logger.error(f"Failed to store metric in database: {e}")

    def _update_aggregates(self, metric_name: str, value: float):
        """Update running aggregates for a metric"""
        
        if metric_name not in self.metric_aggregates:
            self.metric_aggregates[metric_name] = {
                'count': 0,
                'sum': 0.0,
                'min': float('inf'),
                'max': float('-inf'),
                'mean': 0.0
            }
        
        agg = self.metric_aggregates[metric_name]
        agg['count'] += 1
        agg['sum'] += value
        agg['min'] = min(agg['min'], value)
        agg['max'] = max(agg['max'], value)
        agg['mean'] = agg['sum'] / agg['count']

    def get_recent_metrics(self, metric_name: str, hours: int = 1) -> List[MetricPoint]:
        """Get recent metrics for a specific metric name"""
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        if metric_name in self.memory_metrics:
            return [
                point for point in self.memory_metrics[metric_name]
                if point.timestamp >= cutoff_time
            ]
        
        return []

    def get_metric_aggregates(self, metric_name: str) -> Optional[Dict[str, float]]:
        """Get aggregated statistics for a metric"""
        return self.metric_aggregates.get(metric_name)

    def _collection_loop(self):
        """Background metrics collection loop"""
        
        while self.collecting:
            try:
                # Collect system metrics
                self._collect_system_metrics()
                
                # Clean up old metrics
                self._cleanup_old_metrics()
                
                time.sleep(self.collection_interval)
                
            except Exception as e:
                self.logger.error(f"Error in metrics collection loop: {e}")
                time.sleep(10.0)

    def _collect_system_metrics(self):
        """Collect system performance metrics"""
        
        try:
            # CPU metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            self.record_metric('system.cpu_usage_percent', cpu_percent)
            
            # Memory metrics
            memory = psutil.virtual_memory()
            self.record_metric('system.memory_usage_mb', memory.used / 1024 / 1024)
            self.record_metric('system.memory_usage_percent', memory.percent)
            self.record_metric('system.memory_available_mb', memory.available / 1024 / 1024)
            
            # Disk metrics
            disk = psutil.disk_usage('/')
            self.record_metric('system.disk_usage_percent', disk.percent)
            
            # Process metrics
            process = psutil.Process()
            process_memory = process.memory_info()
            self.record_metric('process.memory_usage_mb', process_memory.rss / 1024 / 1024)
            self.record_metric('process.cpu_percent', process.cpu_percent())
            self.record_metric('process.num_threads', process.num_threads())
            
        except Exception as e:
            self.logger.error(f"Error collecting system metrics: {e}")

    def _cleanup_old_metrics(self):
        """Clean up old metrics from database"""
        
        if not self.connection:
            return
        
        try:
            # Keep metrics for last 30 days only
            cutoff_time = datetime.now() - timedelta(days=30)
            
            cursor = self.connection.cursor()
            cursor.execute("DELETE FROM metrics WHERE timestamp < ?", (cutoff_time.isoformat(),))
            
            deleted_count = cursor.rowcount
            if deleted_count > 0:
                self.connection.commit()
                self.logger.info(f"Cleaned up {deleted_count} old metrics")
                
        except Exception as e:
            self.logger.error(f"Error cleaning up old metrics: {e}")

    def export_metrics(self, output_path: str, metric_names: Optional[List[str]] = None, hours: int = 24) -> bool:
        """Export metrics to JSON file"""
        
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            export_data = {}
            
            metrics_to_export = metric_names or list(self.memory_metrics.keys())
            
            for metric_name in metrics_to_export:
                recent_points = self.get_recent_metrics(metric_name, hours)
                export_data[metric_name] = [
                    {
                        'timestamp': point.timestamp.isoformat(),
                        'value': point.value,
                        'tags': point.tags,
                        'metadata': point.metadata
                    }
                    for point in recent_points
                ]
            
            # Include aggregates
            export_data['_aggregates'] = {
                metric_name: agg for metric_name, agg in self.metric_aggregates.items()
                if metric_names is None or metric_name in metric_names
            }
            
            # Save to file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Exported metrics to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export metrics: {e}")
            return False

    def close(self):
        """Close metrics collector and database connection"""
        self.stop_collection()
        if self.connection:
            self.connection.close()


class AlertManager:
    """Manages alerts and notifications"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        """Initialize alert manager"""
        self.metrics_collector = metrics_collector
        self.alert_rules: Dict[str, AlertRule] = {}
        self.alert_history: deque = deque(maxlen=1000)  # Keep last 1000 alerts
        
        # Notification callbacks
        self.notification_handlers: Dict[str, Callable] = {}
        
        # Alert checking
        self.checking = False
        self.check_interval = 30.0  # seconds
        self.checker_thread = None
        
        # Setup logging
        self.logger = logging.getLogger("AlertManager")

    def add_alert_rule(self, rule: AlertRule):
        """Add an alert rule"""
        self.alert_rules[rule.name] = rule
        self.logger.info(f"Added alert rule: {rule.name}")

    def remove_alert_rule(self, rule_name: str) -> bool:
        """Remove an alert rule"""
        if rule_name in self.alert_rules:
            del self.alert_rules[rule_name]
            self.logger.info(f"Removed alert rule: {rule_name}")
            return True
        return False

    def add_notification_handler(self, channel_name: str, handler: Callable[[AlertEvent], None]):
        """Add notification handler for a channel"""
        self.notification_handlers[channel_name] = handler
        self.logger.info(f"Added notification handler: {channel_name}")

    def start_monitoring(self, check_interval: float = 30.0):
        """Start alert monitoring"""
        self.check_interval = check_interval
        self.checking = True
        
        self.checker_thread = threading.Thread(target=self._check_loop, daemon=True)
        self.checker_thread.start()
        
        self.logger.info(f"Started alert monitoring with {check_interval}s interval")

    def stop_monitoring(self):
        """Stop alert monitoring"""
        self.checking = False
        if self.checker_thread:
            self.checker_thread.join(timeout=5.0)
        
        self.logger.info("Stopped alert monitoring")

    def _check_loop(self):
        """Background alert checking loop"""
        
        while self.checking:
            try:
                for rule_name, rule in self.alert_rules.items():
                    if rule.enabled:
                        self._check_rule(rule)
                
                time.sleep(self.check_interval)
                
            except Exception as e:
                self.logger.error(f"Error in alert check loop: {e}")
                time.sleep(10.0)

    def _check_rule(self, rule: AlertRule):
        """Check a single alert rule"""
        
        try:
            # Get recent metric points
            recent_points = self.metrics_collector.get_recent_metrics(rule.metric_name, hours=1)
            
            if not recent_points:
                return
            
            # Get latest value
            latest_point = recent_points[-1]
            current_value = latest_point.value
            
            # Check condition
            triggered = False
            if rule.condition == 'gt':
                triggered = current_value > rule.threshold
            elif rule.condition == 'ge':
                triggered = current_value >= rule.threshold
            elif rule.condition == 'lt':
                triggered = current_value < rule.threshold
            elif rule.condition == 'le':
                triggered = current_value <= rule.threshold
            elif rule.condition == 'eq':
                triggered = abs(current_value - rule.threshold) < 0.001
            elif rule.condition == 'ne':
                triggered = abs(current_value - rule.threshold) >= 0.001
            
            # Check cooldown
            if triggered and rule.last_triggered:
                cooldown_end = rule.last_triggered + timedelta(minutes=rule.cooldown_minutes)
                if datetime.now() < cooldown_end:
                    return  # Still in cooldown period
            
            if triggered:
                self._trigger_alert(rule, current_value)
                
        except Exception as e:
            self.logger.error(f"Error checking rule {rule.name}: {e}")

    def _trigger_alert(self, rule: AlertRule, current_value: float):
        """Trigger an alert"""
        
        # Create alert event
        alert = AlertEvent(
            timestamp=datetime.now(),
            rule_name=rule.name,
            metric_name=rule.metric_name,
            current_value=current_value,
            threshold=rule.threshold,
            severity=rule.severity,
            message=f"Alert: {rule.description} - Current value: {current_value:.2f}, Threshold: {rule.threshold:.2f}"
        )
        
        # Add to history
        self.alert_history.append(alert)
        
        # Update rule last triggered
        rule.last_triggered = datetime.now()
        
        # Send notifications
        for channel in rule.notification_channels:
            if channel in self.notification_handlers:
                try:
                    self.notification_handlers[channel](alert)
                except Exception as e:
                    self.logger.error(f"Error sending notification to {channel}: {e}")
        
        self.logger.warning(f"Alert triggered: {alert.message}")

    def acknowledge_alert(self, alert_index: int, acknowledged_by: str) -> bool:
        """Acknowledge an alert"""
        
        if 0 <= alert_index < len(self.alert_history):
            alert = self.alert_history[alert_index]
            alert.acknowledged = True
            alert.acknowledged_by = acknowledged_by
            alert.acknowledged_at = datetime.now()
            
            self.logger.info(f"Alert acknowledged by {acknowledged_by}: {alert.rule_name}")
            return True
        
        return False

    def get_active_alerts(self) -> List[AlertEvent]:
        """Get list of unacknowledged alerts"""
        return [alert for alert in self.alert_history if not alert.acknowledged]

    def get_alert_history(self, hours: int = 24) -> List[AlertEvent]:
        """Get alert history for specified time period"""
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        return [
            alert for alert in self.alert_history
            if alert.timestamp >= cutoff_time
        ]


class MetricsDashboard:
    """Performance metrics dashboard"""
    
    def __init__(self, metrics_collector: MetricsCollector, alert_manager: AlertManager):
        """Initialize metrics dashboard"""
        self.metrics_collector = metrics_collector
        self.alert_manager = alert_manager
        
        # Dashboard state
        self.refresh_interval = 5.0  # seconds
        self.running = False
        
        # Setup logging
        self.logger = logging.getLogger("MetricsDashboard")

    def get_system_health_status(self) -> SystemHealthStatus:
        """Get current system health status"""
        
        try:
            # Get recent metrics
            cpu_usage = self._get_latest_metric_value('system.cpu_usage_percent', default=0.0)
            memory_usage_mb = self._get_latest_metric_value('system.memory_usage_mb', default=0.0)
            memory_usage_percent = self._get_latest_metric_value('system.memory_usage_percent', default=0.0)
            disk_usage_percent = self._get_latest_metric_value('system.disk_usage_percent', default=0.0)
            
            # Get OCR metrics
            active_tasks = self._get_latest_metric_value('ocr.active_tasks', default=0)
            queue_size = self._get_latest_metric_value('ocr.queue_size', default=0)
            
            # Calculate 24h metrics
            success_rate_24h = self._calculate_success_rate(hours=24)
            error_rate_24h = self._calculate_error_rate(hours=24)
            avg_processing_time = self._get_average_metric_value('ocr.processing_time', hours=24)
            
            # Determine overall status
            overall_status = self._determine_overall_status(
                cpu_usage, memory_usage_percent, disk_usage_percent, success_rate_24h, error_rate_24h
            )
            
            return SystemHealthStatus(
                overall_status=overall_status,
                cpu_usage_percent=cpu_usage,
                memory_usage_mb=memory_usage_mb,
                memory_usage_percent=memory_usage_percent,
                disk_usage_percent=disk_usage_percent,
                active_tasks=int(active_tasks),
                queue_size=int(queue_size),
                success_rate_24h=success_rate_24h,
                average_processing_time=avg_processing_time,
                error_rate_24h=error_rate_24h,
                last_updated=datetime.now()
            )
            
        except Exception as e:
            self.logger.error(f"Error getting system health status: {e}")
            return SystemHealthStatus(
                overall_status='unknown',
                cpu_usage_percent=0.0,
                memory_usage_mb=0.0,
                memory_usage_percent=0.0,
                disk_usage_percent=0.0,
                active_tasks=0,
                queue_size=0,
                success_rate_24h=0.0,
                average_processing_time=0.0,
                error_rate_24h=0.0,
                last_updated=datetime.now()
            )

    def _get_latest_metric_value(self, metric_name: str, default: float = 0.0) -> float:
        """Get the latest value for a metric"""
        
        recent_points = self.metrics_collector.get_recent_metrics(metric_name, hours=1)
        if recent_points:
            return recent_points[-1].value
        return default

    def _get_average_metric_value(self, metric_name: str, hours: int = 1) -> float:
        """Get average value for a metric over time period"""
        
        recent_points = self.metrics_collector.get_recent_metrics(metric_name, hours=hours)
        if recent_points:
            return mean([point.value for point in recent_points])
        return 0.0

    def _calculate_success_rate(self, hours: int = 24) -> float:
        """Calculate success rate over time period"""
        
        successful = self.metrics_collector.get_recent_metrics('ocr.successful_tasks', hours=hours)
        failed = self.metrics_collector.get_recent_metrics('ocr.failed_tasks', hours=hours)
        
        total_successful = sum(point.value for point in successful)
        total_failed = sum(point.value for point in failed)
        total_tasks = total_successful + total_failed
        
        if total_tasks > 0:
            return (total_successful / total_tasks) * 100.0
        return 100.0  # No tasks = 100% success rate

    def _calculate_error_rate(self, hours: int = 24) -> float:
        """Calculate error rate over time period"""
        
        return 100.0 - self._calculate_success_rate(hours)

    def _determine_overall_status(self, cpu: float, memory: float, disk: float, success_rate: float, error_rate: float) -> str:
        """Determine overall system status based on metrics"""
        
        # Critical conditions
        if cpu > 90 or memory > 90 or disk > 95 or success_rate < 50 or error_rate > 50:
            return 'critical'
        
        # Warning conditions
        if cpu > 70 or memory > 70 or disk > 80 or success_rate < 80 or error_rate > 20:
            return 'warning'
        
        return 'healthy'

    def get_performance_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get performance summary for time period"""
        
        try:
            health_status = self.get_system_health_status()
            active_alerts = self.alert_manager.get_active_alerts()
            alert_history = self.alert_manager.get_alert_history(hours)
            
            # Metric aggregates
            metric_summaries = {}
            for metric_name in ['ocr.processing_time', 'ocr.confidence_score', 'system.cpu_usage_percent', 'system.memory_usage_percent']:
                aggregates = self.metrics_collector.get_metric_aggregates(metric_name)
                if aggregates:
                    metric_summaries[metric_name] = aggregates
            
            return {
                'time_period_hours': hours,
                'generated_at': datetime.now().isoformat(),
                'system_health': asdict(health_status),
                'active_alerts_count': len(active_alerts),
                'total_alerts_period': len(alert_history),
                'metric_summaries': metric_summaries,
                'recent_alerts': [
                    {
                        'timestamp': alert.timestamp.isoformat(),
                        'rule_name': alert.rule_name,
                        'severity': alert.severity,
                        'message': alert.message,
                        'acknowledged': alert.acknowledged
                    }
                    for alert in alert_history[-10:]  # Last 10 alerts
                ]
            }
            
        except Exception as e:
            self.logger.error(f"Error generating performance summary: {e}")
            return {
                'error': str(e),
                'generated_at': datetime.now().isoformat()
            }

    def get_metric_chart_data(self, metric_name: str, hours: int = 6) -> Dict[str, Any]:
        """Get chart data for a specific metric"""
        
        try:
            recent_points = self.metrics_collector.get_recent_metrics(metric_name, hours)
            
            if not recent_points:
                return {
                    'metric_name': metric_name,
                    'data_points': [],
                    'summary': {'count': 0}
                }
            
            # Prepare chart data
            data_points = [
                {
                    'timestamp': point.timestamp.isoformat(),
                    'value': point.value,
                    'tags': point.tags
                }
                for point in recent_points
            ]
            
            # Calculate summary statistics
            values = [point.value for point in recent_points]
            summary = {
                'count': len(values),
                'min': min(values),
                'max': max(values),
                'mean': mean(values),
                'latest': values[-1] if values else 0.0
            }
            
            if len(values) > 1:
                summary['stdev'] = stdev(values)
            
            return {
                'metric_name': metric_name,
                'time_period_hours': hours,
                'data_points': data_points,
                'summary': summary,
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error generating chart data for {metric_name}: {e}")
            return {
                'metric_name': metric_name,
                'error': str(e),
                'generated_at': datetime.now().isoformat()
            }

    def generate_html_dashboard(self, output_path: str) -> bool:
        """Generate HTML dashboard file"""
        
        try:
            # Get dashboard data
            health_status = self.get_system_health_status()
            performance_summary = self.get_performance_summary(hours=24)
            active_alerts = self.alert_manager.get_active_alerts()
            
            # Simple HTML template
            html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>OCR Orchestrator Dashboard</title>
    <meta http-equiv="refresh" content="30">
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .status-card {{ background: white; padding: 20px; margin: 10px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .status-healthy {{ border-left: 5px solid #4CAF50; }}
        .status-warning {{ border-left: 5px solid #FF9800; }}
        .status-critical {{ border-left: 5px solid #F44336; }}
        .metric {{ display: inline-block; margin: 10px; padding: 10px; background: #e8f4f8; border-radius: 4px; }}
        .alert {{ padding: 10px; margin: 5px 0; border-radius: 4px; }}
        .alert-warning {{ background: #fff3cd; border: 1px solid #ffeaa7; }}
        .alert-error {{ background: #f8d7da; border: 1px solid #f5c6cb; }}
        .alert-critical {{ background: #f8d7da; border: 1px solid #f5c6cb; color: #721c24; }}
        h1, h2 {{ color: #333; }}
        .timestamp {{ color: #666; font-size: 0.9em; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>OCR Orchestrator Performance Dashboard</h1>
        <p class="timestamp">Last updated: {health_status.last_updated.strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="status-card status-{health_status.overall_status}">
            <h2>System Health: {health_status.overall_status.upper()}</h2>
            <div class="metric">CPU: {health_status.cpu_usage_percent:.1f}%</div>
            <div class="metric">Memory: {health_status.memory_usage_percent:.1f}%</div>
            <div class="metric">Disk: {health_status.disk_usage_percent:.1f}%</div>
            <div class="metric">Active Tasks: {health_status.active_tasks}</div>
            <div class="metric">Queue Size: {health_status.queue_size}</div>
        </div>
        
        <div class="status-card">
            <h2>Performance Metrics (24h)</h2>
            <div class="metric">Success Rate: {health_status.success_rate_24h:.1f}%</div>
            <div class="metric">Error Rate: {health_status.error_rate_24h:.1f}%</div>
            <div class="metric">Avg Processing Time: {health_status.average_processing_time:.2f}s</div>
        </div>
        
        <div class="status-card">
            <h2>Active Alerts ({len(active_alerts)})</h2>
            {self._generate_alerts_html(active_alerts)}
        </div>
        
        <div class="status-card">
            <h2>Recent Activity</h2>
            <p>Total alerts in 24h: {performance_summary.get('total_alerts_period', 0)}</p>
            <p>Metrics being monitored: {len(performance_summary.get('metric_summaries', {}))}</p>
        </div>
    </div>
</body>
</html>
            """
            
            # Write to file
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            self.logger.info(f"Generated HTML dashboard: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error generating HTML dashboard: {e}")
            return False

    def _generate_alerts_html(self, alerts: List[AlertEvent]) -> str:
        """Generate HTML for alerts list"""
        
        if not alerts:
            return "<p>No active alerts</p>"
        
        html = ""
        for alert in alerts[-10:]:  # Show last 10 alerts
            css_class = f"alert-{alert.severity}"
            html += f"""
                <div class="alert {css_class}">
                    <strong>{alert.rule_name}</strong> - {alert.message}
                    <br><small>{alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</small>
                </div>
            """
        
        return html


# Example notification handlers

def console_notification_handler(alert: AlertEvent):
    """Simple console notification handler"""
    print(f"[ALERT] {alert.severity.upper()}: {alert.message}")


def log_notification_handler(alert: AlertEvent):
    """Log file notification handler"""
    logger = logging.getLogger("AlertNotification")
    
    if alert.severity == 'critical':
        logger.critical(alert.message)
    elif alert.severity == 'error':
        logger.error(alert.message)
    elif alert.severity == 'warning':
        logger.warning(alert.message)
    else:
        logger.info(alert.message)


# Setup convenience function

def setup_default_monitoring(data_dir: Optional[str] = None) -> Tuple[MetricsCollector, AlertManager, MetricsDashboard]:
    """Setup default monitoring configuration"""
    
    # Create components
    metrics_collector = MetricsCollector(data_dir)
    alert_manager = AlertManager(metrics_collector)
    dashboard = MetricsDashboard(metrics_collector, alert_manager)
    
    # Add default alert rules
    default_rules = [
        AlertRule(
            name="high_cpu_usage",
            description="CPU usage above 80%",
            metric_name="system.cpu_usage_percent",
            condition="gt",
            threshold=80.0,
            severity="warning",
            cooldown_minutes=5
        ),
        AlertRule(
            name="high_memory_usage",
            description="Memory usage above 85%",
            metric_name="system.memory_usage_percent",
            condition="gt",
            threshold=85.0,
            severity="warning",
            cooldown_minutes=5
        ),
        AlertRule(
            name="low_success_rate",
            description="OCR success rate below 70%",
            metric_name="ocr.success_rate",
            condition="lt",
            threshold=70.0,
            severity="error",
            cooldown_minutes=10
        ),
        AlertRule(
            name="high_error_rate",
            description="OCR error rate above 30%",
            metric_name="ocr.error_rate",
            condition="gt",
            threshold=30.0,
            severity="error",
            cooldown_minutes=10
        )
    ]
    
    for rule in default_rules:
        alert_manager.add_alert_rule(rule)
    
    # Add default notification handlers
    alert_manager.add_notification_handler("console", console_notification_handler)
    alert_manager.add_notification_handler("log", log_notification_handler)
    
    # Start monitoring
    metrics_collector.start_collection(interval=60.0)
    alert_manager.start_monitoring(check_interval=30.0)
    
    return metrics_collector, alert_manager, dashboard