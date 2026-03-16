# LLM Configuration Guide

This guide explains how to configure and switch between different LLM providers and models for the Healthcare OCR Service.

## Quick Start - Switch to Qwen

### Option 1: Environment Variables (Recommended for Production)

```bash
# Switch text extraction to Qwen 2.5 7B
export TEXT_LLM_MODEL="qwen.qwen2-5-7b-instruct-v1:0"
export TEXT_LLM_NAME="Qwen 2.5 7B"

# Or use the larger Qwen model for better accuracy
export TEXT_LLM_MODEL="qwen.qwen2-5-72b-instruct-v1:0"
export TEXT_LLM_NAME="Qwen 2.5 72B"
```

### Option 2: Edit Config File Directly

Edit `config/llm_config.py`:

```python
TEXT_EXTRACTION_LLM = {
    'provider': 'aws_bedrock',
    'model_id': 'qwen.qwen2-5-7b-instruct-v1:0',  # ← Change this
    'model_name': 'Qwen 2.5 7B',                   # ← And this
    'max_tokens': 2000,
    'temperature': 0.1,
    'top_p': 0.9,
    'timeout': 120,
}
```

## Configuration Structure

The system uses **3 separate LLMs**:

1. **TEXT_EXTRACTION_LLM** - Extracts structured data from OCR text
2. **VISION_LLM** - Processes images directly (for handwritten documents)
3. **VALIDATION_LLM** - Validates if a document is medical

## Switching Models

### AWS Bedrock Models

#### Qwen (Alibaba - Recommended for Medical)

```bash
# Small & Fast
export TEXT_LLM_MODEL="qwen.qwen2-5-7b-instruct-v1:0"

# Balanced
export TEXT_LLM_MODEL="qwen.qwen2-5-14b-instruct-v1:0"

# Large & Accurate
export TEXT_LLM_MODEL="qwen.qwen2-5-72b-instruct-v1:0"
```

#### Mistral (Current Default)

```bash
# Text extraction
export TEXT_LLM_MODEL="mistral.mistral-7b-instruct-v0:2"

# Vision models
export VISION_LLM_MODEL="mistral.ministral-3-8b-instruct"
export VISION_LLM_MODEL="mistral.ministral-3-14b-instruct"  # More accurate
```

#### Claude (Anthropic - Best Quality)

```bash
# Fast & Affordable
export TEXT_LLM_MODEL="anthropic.claude-3-5-haiku-20241022-v1:0"

# Best Quality
export TEXT_LLM_MODEL="anthropic.claude-3-5-sonnet-20241022-v2:0"
```

### OpenAI Models

```bash
export LLM_PROVIDER="openai"
export OPENAI_API_KEY="your-api-key"
export TEXT_LLM_MODEL="gpt-4o"
export VISION_LLM_MODEL="gpt-4o"  # Supports vision
```

### Local Models (Ollama)

```bash
export LLM_PROVIDER="ollama"
export OLLAMA_BASE_URL="http://localhost:11434"
export TEXT_LLM_MODEL="qwen2.5:7b"
```

## Complete Configuration Examples

### Example 1: All Qwen on AWS Bedrock

```bash
# .env file or bashrc
export LLM_PROVIDER="aws_bedrock"
export AWS_DEFAULT_REGION="ap-south-1"

# Text extraction: Qwen 2.5 14B (balanced)
export TEXT_LLM_MODEL="qwen.qwen2-5-14b-instruct-v1:0"
export TEXT_LLM_NAME="Qwen 2.5 14B"
export TEXT_LLM_MAX_TOKENS=3000
export TEXT_LLM_TEMPERATURE=0.1

# Vision: Ministral 8B (Qwen doesn't have vision yet)
export VISION_LLM_MODEL="mistral.ministral-3-8b-instruct"
export VISION_LLM_NAME="Ministral 8B"

# Validation: Qwen 2.5 7B (fast)
export VALIDATION_LLM_MODEL="qwen.qwen2-5-7b-instruct-v1:0"
export VALIDATION_LLM_NAME="Qwen 2.5 7B"
```

### Example 2: Claude for Best Quality

```bash
export LLM_PROVIDER="aws_bedrock"
export AWS_DEFAULT_REGION="us-east-1"

# Use Claude Sonnet for everything
export TEXT_LLM_MODEL="anthropic.claude-3-5-sonnet-20241022-v2:0"
export VISION_LLM_MODEL="anthropic.claude-3-5-sonnet-20241022-v2:0"
export VALIDATION_LLM_MODEL="anthropic.claude-3-5-haiku-20241022-v1:0"  # Haiku for validation (cheaper)
```

### Example 3: Cost-Optimized Setup

```bash
# Use smallest/fastest models for cost savings
export TEXT_LLM_MODEL="qwen.qwen2-5-7b-instruct-v1:0"           # Cheap & fast
export VISION_LLM_MODEL="mistral.ministral-3b-instruct"         # Smallest vision model
export VALIDATION_LLM_MODEL="anthropic.claude-3-5-haiku-20241022-v1:0"  # Fast validation
```

### Example 4: Accuracy-Optimized Setup

```bash
# Use largest models for maximum accuracy
export TEXT_LLM_MODEL="qwen.qwen2-5-72b-instruct-v1:0"          # Best text extraction
export VISION_LLM_MODEL="mistral.ministral-3-14b-instruct"      # Best vision
export VALIDATION_LLM_MODEL="anthropic.claude-3-5-sonnet-20241022-v2:0"  # Best validation
```

### Example 5: Local Development (Ollama)

```bash
# Run everything locally (no cloud costs)
export LLM_PROVIDER="ollama"
export OLLAMA_BASE_URL="http://localhost:11434"

export TEXT_LLM_MODEL="qwen2.5:7b"
export VISION_LLM_MODEL="llama3.2-vision:11b"  # If available
export VALIDATION_LLM_MODEL="qwen2.5:7b"

# First pull models:
# ollama pull qwen2.5:7b
# ollama pull llama3.2-vision:11b
```

## Model Comparison

| Model | Provider | Size | Speed | Accuracy | Medical Focus | Vision | Cost (AWS) |
|-------|----------|------|-------|----------|---------------|--------|------------|
| Qwen 2.5 7B | AWS Bedrock | 7B | ⚡⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ❌ | $ |
| Qwen 2.5 14B | AWS Bedrock | 14B | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ❌ | $$ |
| Qwen 2.5 72B | AWS Bedrock | 72B | ⚡ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ❌ | $$$ |
| Mistral 7B | AWS Bedrock | 7B | ⚡⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | ❌ | $ |
| Ministral 3B | AWS Bedrock | 3B | ⚡⚡⚡⚡ | ⭐⭐ | ⭐⭐ | ✅ | $ |
| Ministral 8B | AWS Bedrock | 8B | ⚡⚡⚡ | ⭐⭐⭐ | ⭐⭐⭐ | ✅ | $$ |
| Ministral 14B | AWS Bedrock | 14B | ⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ✅ | $$$ |
| Claude Haiku | AWS Bedrock | - | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ✅ | $$ |
| Claude Sonnet | AWS Bedrock | - | ⚡⚡ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ | $$$$ |
| GPT-4o | OpenAI | - | ⚡⚡ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ✅ | $$$$ |
| GPT-4o Mini | OpenAI | - | ⚡⚡⚡ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ✅ | $$ |

## Advanced Configuration

### Per-Document-Type Models

```python
# Edit config/llm_config.py

# Use Qwen for prescriptions (better at medicine names)
PRESCRIPTION_LLM = get_model_preset('qwen-2.5-14b')

# Use Claude for lab reports (better at numbers)
LAB_REPORT_LLM = get_model_preset('claude-sonnet')
```

### Custom Prompts

```python
# Edit config/llm_config.py

LAB_REPORT_PROMPT = """
Your custom prompt here...
Focus on extracting Indian lab formats...
{text}
"""
```

### Temperature Tuning

```bash
# More creative (not recommended for medical)
export TEXT_LLM_TEMPERATURE=0.3

# More deterministic (recommended)
export TEXT_LLM_TEMPERATURE=0.05
```

## Testing Your Configuration

```bash
# Test text extraction
curl -X POST http://localhost:8000/api/smart-ai/fhir/convert \
  -H "Content-Type: application/json" \
  -d '{
    "extractedText": "Patient: John Doe. Hemoglobin: 12.5 g/dL",
    "memberId": "test-001"
  }' | jq '.extractionMethod'

# Test vision model
curl -X POST http://localhost:8000/api/smart-ai/vision/process-to-fhir \
  -F "file=@input/Image.jpg" \
  -F "memberId=patient-001" \
  | jq '.visionModel'

# Expected output: "aws-llm-qwen-14b" (if you configured Qwen 14B)
```

## Troubleshooting

### Model Not Available Error

```
Error: The provided model identifier is invalid
```

**Solution:** Check if model is enabled in AWS Bedrock console for your region.

```bash
# List available models
aws bedrock list-foundation-models --region ap-south-1 | grep qwen
```

### Different Models for Different Regions

Some models are only available in specific regions:

- **Qwen**: Available in `us-east-1`, `us-west-2`, `ap-south-1`
- **Claude**: Available in most regions
- **Ministral**: Available in most regions

Change region if needed:

```bash
export AWS_DEFAULT_REGION="us-east-1"
```

## Environment Variable Reference

```bash
# Provider
LLM_PROVIDER=aws_bedrock|openai|azure|ollama

# Text Extraction LLM
TEXT_LLM_PROVIDER=aws_bedrock
TEXT_LLM_MODEL=qwen.qwen2-5-14b-instruct-v1:0
TEXT_LLM_NAME="Qwen 2.5 14B"
TEXT_LLM_MAX_TOKENS=2000
TEXT_LLM_TEMPERATURE=0.1
TEXT_LLM_TOP_P=0.9
TEXT_LLM_TIMEOUT=120

# Vision LLM
VISION_LLM_PROVIDER=aws_bedrock
VISION_LLM_MODEL=mistral.ministral-3-8b-instruct
VISION_LLM_NAME="Ministral 8B"
VISION_LLM_MAX_TOKENS=4000
VISION_LLM_TEMPERATURE=0.1
VISION_LLM_TIMEOUT=120
VISION_LLM_PROMPT=prompt/ministral-handwriting-prompt.txt

# Validation LLM
VALIDATION_LLM_PROVIDER=aws_bedrock
VALIDATION_LLM_MODEL=qwen.qwen2-5-7b-instruct-v1:0
VALIDATION_LLM_NAME="Qwen 2.5 7B"
VALIDATION_LLM_MAX_TOKENS=500
VALIDATION_LLM_TEMPERATURE=0.1

# AWS Configuration
AWS_DEFAULT_REGION=ap-south-1
AWS_ACCESS_KEY_ID=your-key
AWS_SECRET_ACCESS_KEY=your-secret

# OpenAI Configuration
OPENAI_API_KEY=your-key

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434

# Handwriting Detection
HANDWRITING_DETECTION_ENABLED=true
HANDWRITING_THRESHOLD=30.0
USE_VISION_FOR_HANDWRITING=true
```

## Recommendations

### For Indian Medical Documents
- **Text**: Qwen 2.5 14B (best for Indian medical terminology)
- **Vision**: Ministral 8B or 14B
- **Validation**: Qwen 2.5 7B

### For Best Accuracy (Cost No Concern)
- **Text**: Qwen 2.5 72B or Claude Sonnet
- **Vision**: Claude Sonnet or Ministral 14B
- **Validation**: Claude Sonnet

### For Cost Optimization
- **Text**: Qwen 2.5 7B
- **Vision**: Ministral 3B
- **Validation**: Claude Haiku or Qwen 2.5 7B

### For Local Development
- **All**: Ollama with Qwen 2.5 7B
