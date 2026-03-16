"""
LLM Configuration for Healthcare OCR Service
Provider-agnostic configuration supporting multiple LLM providers
"""

import os
from typing import Dict, Any

# ============================================
# MODEL MAX TOKEN CAPACITIES
# ============================================

# Actual maximum output tokens per model
# Set config to 0 or very high number to auto-use these limits
MODEL_MAX_TOKENS = {
    # AWS Bedrock - Mistral
    'mistral.mistral-7b-instruct-v0:2': 8192,
    'mistral.mistral-7b-instruct-v0:3': 8192,
    'mistral.ministral-3b-instruct': 32768,
    'mistral.ministral-3-8b-instruct': 32768,
    'mistral.ministral-3-14b-instruct': 32768,

    # AWS Bedrock - Qwen
    'qwen.qwen2-5-7b-instruct-v1:0': 32768,
    'qwen.qwen2-5-14b-instruct-v1:0': 32768,
    'qwen.qwen2-5-72b-instruct-v1:0': 32768,

    # AWS Bedrock - Claude
    'anthropic.claude-3-5-sonnet-20241022-v2:0': 8192,  # Max output tokens
    'anthropic.claude-3-5-haiku-20241022-v1:0': 8192,
    'anthropic.claude-3-opus-20240229': 4096,

    # OpenAI
    'gpt-4o': 16384,
    'gpt-4o-mini': 16384,
    'gpt-4-turbo': 4096,
    'gpt-3.5-turbo': 4096,

    # Ollama (typical defaults)
    'llama3.2:3b': 8192,
    'qwen2.5:7b': 32768,
    'mistral:7b': 8192,
}

# Default max tokens if model not in lookup
DEFAULT_MAX_TOKENS = 8192

# ============================================
# LLM PROVIDER CONFIGURATION
# ============================================

# Available providers: 'aws_bedrock', 'openai', 'azure', 'ollama', 'custom'
LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'ollama')

# ============================================
# TEXT EXTRACTION LLM (OCR → Structured JSON)
# ============================================

# Max tokens configuration:
# - Set to 0 to auto-detect model's maximum (recommended)
# - Set to specific number to limit output
# - System auto-looks up actual model max from MODEL_MAX_TOKENS table

TEXT_EXTRACTION_LLM = {
    'provider': os.getenv('TEXT_LLM_PROVIDER', LLM_PROVIDER),
    'model_id': os.getenv('TEXT_LLM_MODEL', 'mistral:7b'),
    'model_name': os.getenv('TEXT_LLM_NAME', 'Mistral 7B (Ollama)'),  # Human-readable name
    'max_tokens': int(os.getenv('TEXT_LLM_MAX_TOKENS', '0')),  # 0 = auto-detect max
    'temperature': float(os.getenv('TEXT_LLM_TEMPERATURE', '0.1')),
    'top_p': float(os.getenv('TEXT_LLM_TOP_P', '0.9')),
    'timeout': int(os.getenv('TEXT_LLM_TIMEOUT', '120')),

    # Provider-specific settings
    'aws_region': os.getenv('AWS_DEFAULT_REGION', 'ap-south-1'),
    'openai_api_key': os.getenv('OPENAI_API_KEY', ''),
    'azure_endpoint': os.getenv('AZURE_ENDPOINT', ''),
    'ollama_base_url': os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
}

# ============================================
# VISION LLM (Image → Structured JSON)
# ============================================

VISION_LLM = {
    'provider': os.getenv('VISION_LLM_PROVIDER', LLM_PROVIDER),
    'model_id': os.getenv('VISION_LLM_MODEL', 'mistral.ministral-3-8b-instruct'),
    'model_name': os.getenv('VISION_LLM_NAME', 'Ministral 8B'),  # Human-readable name
    'max_tokens': int(os.getenv('VISION_LLM_MAX_TOKENS', '0')),  # 0 = auto-detect max (32768 for Ministral)
    'temperature': float(os.getenv('VISION_LLM_TEMPERATURE', '0.1')),
    'top_p': float(os.getenv('VISION_LLM_TOP_P', '0.9')),
    'timeout': int(os.getenv('VISION_LLM_TIMEOUT', '120')),
    'prompt_file': os.getenv('VISION_LLM_PROMPT', 'prompt/ministral-handwriting-prompt.txt'),

    # Provider-specific settings
    'aws_region': os.getenv('AWS_DEFAULT_REGION', 'ap-south-1'),
    'openai_api_key': os.getenv('OPENAI_API_KEY', ''),
    'azure_endpoint': os.getenv('AZURE_ENDPOINT', ''),
}

# ============================================
# VALIDATION LLM (Document Classification)
# ============================================

VALIDATION_LLM = {
    'provider': os.getenv('VALIDATION_LLM_PROVIDER', LLM_PROVIDER),
    'model_id': os.getenv('VALIDATION_LLM_MODEL', TEXT_EXTRACTION_LLM['model_id']),
    'model_name': os.getenv('VALIDATION_LLM_NAME', TEXT_EXTRACTION_LLM['model_name']),
    'max_tokens': int(os.getenv('VALIDATION_LLM_MAX_TOKENS', '500')),  # Small JSON response only
    'temperature': float(os.getenv('VALIDATION_LLM_TEMPERATURE', '0.1')),
    'timeout': int(os.getenv('VALIDATION_LLM_TIMEOUT', '60')),
}

# ============================================
# POPULAR MODEL PRESETS
# ============================================

MODEL_PRESETS = {
    # AWS Bedrock - Mistral Models
    'mistral-7b': {
        'provider': 'aws_bedrock',
        'model_id': 'mistral.mistral-7b-instruct-v0:2',
        'model_name': 'Mistral 7B',
        'client_name': 'aws-llm-mistral-7b',
    },
    'ministral-3b': {
        'provider': 'aws_bedrock',
        'model_id': 'mistral.ministral-3b-instruct',
        'model_name': 'Ministral 3B',
        'client_name': 'aws-llm-ministral-3b',
    },
    'ministral-8b': {
        'provider': 'aws_bedrock',
        'model_id': 'mistral.ministral-3-8b-instruct',
        'model_name': 'Ministral 8B',
        'client_name': 'aws-llm-ministral-8b',
    },
    'ministral-14b': {
        'provider': 'aws_bedrock',
        'model_id': 'mistral.ministral-3-14b-instruct',
        'model_name': 'Ministral 14B',
        'client_name': 'aws-llm-ministral-14b',
    },

    # AWS Bedrock - Claude Models
    'claude-sonnet': {
        'provider': 'aws_bedrock',
        'model_id': 'anthropic.claude-3-5-sonnet-20241022-v2:0',
        'model_name': 'Claude 3.5 Sonnet',
        'client_name': 'aws-llm-claude-sonnet',
    },
    'claude-haiku': {
        'provider': 'aws_bedrock',
        'model_id': 'anthropic.claude-3-5-haiku-20241022-v1:0',
        'model_name': 'Claude 3.5 Haiku',
        'client_name': 'aws-llm-claude-haiku',
    },

    # AWS Bedrock - Alibaba Qwen Models
    'qwen-2.5-7b': {
        'provider': 'aws_bedrock',
        'model_id': 'qwen.qwen2-5-7b-instruct-v1:0',
        'model_name': 'Qwen 2.5 7B',
        'client_name': 'aws-llm-qwen-7b',
    },
    'qwen-2.5-14b': {
        'provider': 'aws_bedrock',
        'model_id': 'qwen.qwen2-5-14b-instruct-v1:0',
        'model_name': 'Qwen 2.5 14B',
        'client_name': 'aws-llm-qwen-14b',
    },
    'qwen-2.5-72b': {
        'provider': 'aws_bedrock',
        'model_id': 'qwen.qwen2-5-72b-instruct-v1:0',
        'model_name': 'Qwen 2.5 72B',
        'client_name': 'aws-llm-qwen-72b',
    },

    # OpenAI Models
    'gpt-4o': {
        'provider': 'openai',
        'model_id': 'gpt-4o',
        'model_name': 'GPT-4 Omni',
        'client_name': 'openai-gpt4o',
    },
    'gpt-4o-mini': {
        'provider': 'openai',
        'model_id': 'gpt-4o-mini',
        'model_name': 'GPT-4 Omni Mini',
        'client_name': 'openai-gpt4o-mini',
    },

    # Ollama (Local)
    'llama-3.2': {
        'provider': 'ollama',
        'model_id': 'llama3.2:3b',
        'model_name': 'Llama 3.2 3B',
        'client_name': 'ollama-llama3.2',
    },
    'qwen-local': {
        'provider': 'ollama',
        'model_id': 'qwen2.5:7b',
        'model_name': 'Qwen 2.5 7B (Local)',
        'client_name': 'ollama-qwen2.5',
    },
}

# ============================================
# HANDWRITING DETECTION CONFIGURATION
# ============================================

HANDWRITING_CONFIG = {
    'enabled': os.getenv('HANDWRITING_DETECTION_ENABLED', 'true').lower() == 'true',
    'threshold_percentage': float(os.getenv('HANDWRITING_THRESHOLD', '30.0')),
    'use_vision_model': os.getenv('USE_VISION_FOR_HANDWRITING', 'true').lower() == 'true',
}

# ============================================
# DOCUMENT VALIDATION PROMPT
# ============================================

VALIDATION_PROMPT = """You are a medical document validator. Analyze the following text and determine if it's a medical document.

Text to analyze:
{text}

Respond ONLY with valid JSON in this exact format:
{{
  "is_medical": true/false,
  "confidence": 0.0-1.0,
  "document_type": "lab_report" | "prescription" | "medical_certificate" | "invoice" | "other",
  "reason": "brief explanation"
}}

Medical documents include: lab reports, prescriptions, medical certificates, discharge summaries, radiology reports, invoices from hospitals/clinics.
Non-medical documents include: general letters, marketing materials, unrelated forms."""

# ============================================
# MEDICAL DATA EXTRACTION PROMPTS
# ============================================

LAB_REPORT_PROMPT = """Extract structured medical data from this lab report. Return ONLY valid JSON.

Required JSON format:
{{
  "document_type": "lab_report",
  "patient_info": {{
    "name": "Full Name",
    "age": 25,
    "gender": "male/female",
    "id": "patient ID if present"
  }},
  "lab_info": {{
    "lab_name": "Laboratory Name",
    "report_date": "YYYY-MM-DD",
    "collection_date": "YYYY-MM-DD",
    "report_id": "Report ID"
  }},
  "tests": [
    {{
      "name": "Test Name",
      "value": "123.45",
      "unit": "mg/dL",
      "reference_range": "70-100",
      "status": "normal/high/low/critical",
      "category": "hematology/chemistry/lipid/thyroid/vitamin/other"
    }}
  ]
}}

Rules:
1. Extract ALL test results exactly as written
2. Use "status": "normal" if value is within range
3. Use "status": "high" or "low" if outside range
4. Do NOT hallucinate values - use null if missing
5. Preserve exact numerical precision
6. Return ONLY JSON, no explanatory text

Lab Report Text:
{text}"""

PRESCRIPTION_PROMPT = """Extract structured medical data from this prescription. Return ONLY valid JSON.

Required JSON format:
{{
  "document_type": "prescription",
  "patient_name": "Patient Full Name",
  "patient_info": {{
    "age": 25,
    "gender": "male/female"
  }},
  "doctor_name": "Dr. Full Name",
  "date": "YYYY-MM-DD",
  "medications": [
    {{
      "name": "Medicine Name with strength",
      "dosage": "1 tablet",
      "frequency": "twice daily",
      "duration": "7 days",
      "instructions": "after food"
    }}
  ],
  "advice": ["General advice or instructions"]
}}

Rules:
1. Extract ALL medications exactly as written
2. Include strength/dosage in medicine name (e.g., "Paracetamol 500mg")
3. Do NOT hallucinate - use null if information missing
4. Preserve exact wording for instructions
5. Return ONLY JSON, no explanatory text

Prescription Text:
{text}"""

MEDICAL_CERTIFICATE_PROMPT = """Extract structured medical data from this medical certificate. Return ONLY valid JSON.

Required JSON format:
{{
  "document_type": "medical_certificate",
  "patient_info": {{
    "name": "Patient Full Name",
    "age": 25,
    "gender": "male/female"
  }},
  "doctor_info": {{
    "name": "Dr. Full Name",
    "registration_number": "Medical Reg No",
    "qualification": "MBBS, MD"
  }},
  "hospital_info": {{
    "name": "Hospital Name",
    "address": "Full Address"
  }},
  "certificate_details": {{
    "diagnosis": "Medical condition",
    "from_date": "YYYY-MM-DD",
    "to_date": "YYYY-MM-DD",
    "rest_days": 7,
    "fitness_status": "fit/unfit for work/duty"
  }},
  "medical_details": {{
    "symptoms": ["Symptom 1", "Symptom 2"],
    "treatment_given": "Brief treatment description",
    "recommendations": ["Recommendation 1"]
  }}
}}

Rules:
1. Extract dates in YYYY-MM-DD format
2. Do NOT hallucinate - use null if missing
3. Return ONLY JSON, no explanatory text

Medical Certificate Text:
{text}"""

EXTRACTION_PROMPTS: Dict[str, str] = {
    'lab_report': LAB_REPORT_PROMPT,
    'prescription': PRESCRIPTION_PROMPT,
    'medical_certificate': MEDICAL_CERTIFICATE_PROMPT,
}

# ============================================
# HELPER FUNCTIONS
# ============================================

def get_model_max_tokens(model_id: str, configured_max: int = 0) -> int:
    """
    Get the actual max tokens to use for a model.

    Args:
        model_id: The model identifier
        configured_max: The configured max tokens (0 means auto-detect)

    Returns:
        Actual max tokens to use

    Logic:
        - If configured_max is 0 or > 100000: Look up model's actual max
        - Otherwise: Use configured_max
    """
    # If 0 or unreasonably high (>100k), auto-detect from lookup
    if configured_max == 0 or configured_max > 100000:
        return MODEL_MAX_TOKENS.get(model_id, DEFAULT_MAX_TOKENS)

    # Use configured value
    return configured_max

def get_text_llm_config() -> Dict[str, Any]:
    """Get text extraction LLM configuration with auto max_tokens"""
    config = TEXT_EXTRACTION_LLM.copy()
    config['max_tokens'] = get_model_max_tokens(
        config['model_id'],
        config['max_tokens']
    )
    return config

def get_vision_llm_config() -> Dict[str, Any]:
    """Get vision LLM configuration with auto max_tokens"""
    config = VISION_LLM.copy()
    config['max_tokens'] = get_model_max_tokens(
        config['model_id'],
        config['max_tokens']
    )
    return config

def get_validation_llm_config() -> Dict[str, Any]:
    """Get validation LLM configuration with auto max_tokens"""
    config = VALIDATION_LLM.copy()
    config['max_tokens'] = get_model_max_tokens(
        config['model_id'],
        config['max_tokens']
    )
    return config

def get_extraction_prompt(doc_type: str) -> str:
    """Get extraction prompt for document type"""
    return EXTRACTION_PROMPTS.get(doc_type, LAB_REPORT_PROMPT)

def get_validation_prompt(text: str) -> str:
    """Get validation prompt with text"""
    return VALIDATION_PROMPT.format(text=text[:2000])

def get_model_preset(preset_name: str) -> Dict[str, Any]:
    """Get model configuration from preset name"""
    return MODEL_PRESETS.get(preset_name, {})

def get_client_friendly_name(config: Dict[str, Any]) -> str:
    """
    Generate client-friendly name from LLM config
    Format: <provider>-<model_name>
    Examples: aws-llm-qwen-7b, openai-gpt4o, ollama-llama3.2
    """
    provider = config.get('provider', 'unknown')
    model_id = config.get('model_id', '')

    # Check if there's a preset with matching model_id
    for preset_name, preset_config in MODEL_PRESETS.items():
        if preset_config.get('model_id') == model_id:
            return preset_config.get('client_name', preset_name)

    # Fallback: generate from provider and model_id
    if provider == 'aws_bedrock':
        # Extract model name from ID (e.g., 'qwen.qwen2-5-7b-instruct-v1:0' → 'qwen-7b')
        model_short = model_id.split('.')[-1].split('-instruct')[0].replace('.', '-')
        return f'aws-llm-{model_short}'
    elif provider == 'openai':
        return f'openai-{model_id}'
    elif provider == 'ollama':
        return f'ollama-{model_id.split(":")[0]}'
    else:
        return f'{provider}-{model_id}'

# Backward compatibility aliases
def get_mistral_config() -> Dict[str, Any]:
    """Backward compatibility: Get text extraction LLM config"""
    return get_text_llm_config()

def get_vision_config() -> Dict[str, Any]:
    """Backward compatibility: Get vision LLM config"""
    return get_vision_llm_config()

def get_friendly_model_name(model_id_or_config: Any) -> str:
    """Backward compatibility: Get friendly name from model ID or config"""
    if isinstance(model_id_or_config, dict):
        return get_client_friendly_name(model_id_or_config)
    else:
        # Assume it's a model_id string
        for preset_config in MODEL_PRESETS.values():
            if preset_config.get('model_id') == model_id_or_config:
                return preset_config.get('client_name', model_id_or_config)
        return f'custom-{model_id_or_config}'
