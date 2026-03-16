# NOTE: Bedrock/boto3 vision processing is currently inactive.
# Code is retained for potential future reactivation with a non-AWS backend.

"""
Ministral 3 Vision Model Integration for Handwritten Medical Documents
Provides direct image-to-FHIR conversion using AWS Bedrock vision models
"""

import logging
import json
import re
from typing import Dict, Any, Optional
import os

# Configure logging
logger = logging.getLogger(__name__)

# Bedrock/boto3 inactive - force unavailable
BEDROCK_AVAILABLE = False

# Bedrock/boto3 inactive - boto3 import commented out
# try:
#     import boto3
#     from botocore.config import Config as BotoConfig
#     from botocore.exceptions import ClientError
#     BEDROCK_AVAILABLE = True
# except ImportError:
#     BEDROCK_AVAILABLE = False
#     logger.warning("boto3 not available - vision processing will not work")

# Model configuration from environment variables
MINISTRAL_VISION_MODEL_ID = os.getenv('MINISTRAL_VISION_MODEL_ID', 'mistral.ministral-3-8b-instruct')
VISION_TIMEOUT = int(os.getenv('MINISTRAL_VISION_TIMEOUT', '120'))

# Global client (lazy-loaded)
_bedrock_client = None


# Bedrock/boto3 inactive - get_bedrock_client commented out
# def get_bedrock_client():
#     """Get or initialize Bedrock runtime client with vision-optimized timeout"""
#     global _bedrock_client
#     if _bedrock_client is None and BEDROCK_AVAILABLE:
#         try:
#             # Get AWS region from environment (fallback to ap-south-1 for India)
#             aws_region = os.getenv('AWS_DEFAULT_REGION', 'ap-south-1')
#
#             config = BotoConfig(
#                 read_timeout=VISION_TIMEOUT,  # 120 seconds for vision processing
#                 connect_timeout=10,
#                 retries={'max_attempts': 3}
#             )
#             _bedrock_client = boto3.client(
#                 'bedrock-runtime',
#                 region_name=aws_region,
#                 config=config
#             )
#             logger.info(f"Bedrock client initialized for vision model (region: {aws_region}, timeout: {VISION_TIMEOUT}s)")
#         except Exception as e:
#             logger.error(f"Failed to initialize Bedrock client: {e}")
#             return None
#     return _bedrock_client


# Bedrock/boto3 inactive - invoke_ministral_vision commented out
# def invoke_ministral_vision(
#     image_bytes: bytes,
#     prompt: str,
#     model_id: Optional[str] = None,
#     max_tokens: int = 4000,
#     temperature: float = 0.1,
#     top_p: float = 0.9
# ) -> Dict[str, Any]:
#     """
#     Invoke Ministral 3 vision model via AWS Bedrock to extract FHIR data from handwritten documents
#
#     Args:
#         image_bytes: Image in bytes format (PNG/JPEG)
#         prompt: FHIR extraction prompt (from ministral-handwriting-prompt.txt)
#         model_id: Bedrock model ID (defaults to MINISTRAL_VISION_MODEL_ID env var)
#         max_tokens: Maximum response tokens (default: 4000)
#         temperature: LLM temperature for consistency (default: 0.1)
#         top_p: Nucleus sampling parameter (default: 0.9)
#
#     Returns:
#         Dict containing parsed FHIR Bundle or extracted data
#
#     Raises:
#         Exception: On any error (for fallback to OCR path)
#     """
#     if not BEDROCK_AVAILABLE:
#         raise RuntimeError("boto3 not available - cannot use vision model")
#
#     client = get_bedrock_client()
#     if client is None:
#         raise RuntimeError("Bedrock client not initialized - check AWS credentials")
#
#     # Use provided model_id or default from environment
#     model_id = model_id or MINISTRAL_VISION_MODEL_ID
#
#     logger.info(f"Invoking vision model: {model_id}")
#
#     try:
#         # Detect image format from magic bytes
#         image_format = _detect_image_format(image_bytes)
#
#         # Use Bedrock Converse API for multimodal input
#         response = client.converse(
#             modelId=model_id,
#             messages=[
#                 {
#                     "role": "user",
#                     "content": [
#                         {
#                             "image": {
#                                 "format": image_format,
#                                 "source": {
#                                     "bytes": image_bytes
#                                 }
#                             }
#                         },
#                         {
#                             "text": prompt
#                         }
#                     ]
#                 }
#             ],
#             inferenceConfig={
#                 "maxTokens": max_tokens,
#                 "temperature": temperature,
#                 "topP": top_p
#             }
#         )
#
#         # Extract response text
#         output_message = response.get('output', {}).get('message', {})
#         content_blocks = output_message.get('content', [])
#
#         if not content_blocks:
#             raise ValueError("Empty response from vision model")
#
#         response_text = content_blocks[0].get('text', '')
#
#         if not response_text:
#             raise ValueError("No text in vision model response")
#
#         logger.info(f"Received response from vision model ({len(response_text)} chars)")
#
#         # Parse JSON from response
#         parsed_data = _parse_vision_response(response_text)
#
#         # Add metadata
#         parsed_data['extraction_method'] = 'ministral_vision'
#         parsed_data['vision_model_used'] = model_id
#
#         logger.info(f"Successfully extracted FHIR data using vision model")
#
#         return parsed_data
#
#     except ClientError as e:
#         error_code = e.response.get('Error', {}).get('Code', 'Unknown')
#         error_msg = e.response.get('Error', {}).get('Message', str(e))
#
#         if error_code == 'AccessDeniedException':
#             logger.error(f"Access denied to vision model {model_id} - enable in AWS Bedrock console")
#             raise RuntimeError(f"Access denied - enable {model_id} in AWS Bedrock console")
#         elif error_code == 'ValidationException':
#             logger.error(f"Validation error: {error_msg}")
#             raise ValueError(f"Invalid request to vision model: {error_msg}")
#         elif error_code == 'ThrottlingException':
#             logger.error(f"Throttling error - rate limit exceeded")
#             raise RuntimeError("Vision model rate limit exceeded - try again later")
#         else:
#             logger.error(f"AWS Bedrock error ({error_code}): {error_msg}")
#             raise RuntimeError(f"Vision model error: {error_msg}")
#
#     except Exception as e:
#         logger.error(f"Vision processing failed: {str(e)}", exc_info=True)
#         raise


def _detect_image_format(image_bytes: bytes) -> str:
    """
    Detect image format from magic bytes (file signature)

    Args:
        image_bytes: Image bytes

    Returns:
        Format string: 'png', 'jpeg', 'gif', 'webp'
    """
    if len(image_bytes) < 12:
        return 'png'  # Default to PNG

    # Check magic bytes
    if image_bytes[0:8] == b'\x89PNG\r\n\x1a\n':
        return 'png'
    elif image_bytes[0:3] == b'\xff\xd8\xff':
        return 'jpeg'
    elif image_bytes[0:6] in (b'GIF87a', b'GIF89a'):
        return 'gif'
    elif image_bytes[8:12] == b'WEBP':
        return 'webp'
    else:
        # Default to PNG if unknown
        return 'png'


def _parse_vision_response(response_text: str) -> Dict[str, Any]:
    """
    Parse JSON from vision model response with robust error handling

    Reuses parsing logic from Mistral 7B text extraction

    Args:
        response_text: Raw text response from vision model

    Returns:
        Parsed dictionary

    Raises:
        ValueError: If JSON cannot be parsed
    """
    def clean_json_string(json_str: str) -> str:
        """Clean common JSON issues from LLM output"""
        # Remove markdown code blocks if present
        json_str = re.sub(r'^```json\s*', '', json_str, flags=re.MULTILINE)
        json_str = re.sub(r'^```\s*', '', json_str, flags=re.MULTILINE)
        json_str = re.sub(r'\s*```$', '', json_str, flags=re.MULTILINE)

        # Clean formatting
        json_str = json_str.replace('\n', ' ').replace('\t', ' ')
        json_str = re.sub(r',\s*}', '}', json_str)  # Remove trailing commas
        json_str = re.sub(r',\s*]', ']', json_str)
        json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)  # Remove control chars
        json_str = re.sub(r'\s+', ' ', json_str)  # Fix multiple spaces
        json_str = re.sub(r': None', ': null', json_str)  # Fix None → null

        return json_str.strip()

    # Strategy 1: Try direct JSON parse
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Clean and parse
    try:
        cleaned = clean_json_string(response_text)
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strategy 3: Find JSON object in text
    try:
        # Look for outermost { }
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}')

        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx + 1]
            cleaned = clean_json_string(json_str)
            return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strategy 4: Try regex search for nested structures
    try:
        pattern = r'\{(?:[^{}]|(?:\{[^{}]*\}))*\}'
        matches = re.finditer(pattern, response_text, re.DOTALL)

        for match in matches:
            try:
                cleaned = clean_json_string(match.group(0))
                result = json.loads(cleaned)
                # Prefer results that look like FHIR bundles
                if 'bundleType' in result or 'resourceType' in result or 'patient' in result:
                    return result
            except json.JSONDecodeError:
                continue
    except Exception:
        pass

    # If all strategies fail, raise error
    logger.error(f"Failed to parse vision model response as JSON. Response preview: {response_text[:500]}")
    raise ValueError("Vision model did not return valid JSON")


# Bedrock/boto3 inactive - is_vision_available commented out
# def is_vision_available() -> bool:
#     """
#     Check if vision processing is available
#
#     Returns:
#         True if boto3 is available and Bedrock client can be initialized
#     """
#     if not BEDROCK_AVAILABLE:
#         return False
#
#     client = get_bedrock_client()
#     return client is not None
