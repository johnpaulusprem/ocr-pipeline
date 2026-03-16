"""Document type-specific processors"""

# Note: Import processors individually to avoid circular dependencies
# from .lab_report_processor import LabReportProcessor
# from .prescription_processor import PrescriptionProcessor
# from .discharge_processor import DischargeProcessor
# from .radiology_processor import RadiologyProcessor

__all__ = [
    'LabReportProcessor',
    'PrescriptionProcessor',
    'DischargeProcessor',
    'RadiologyProcessor'
]
