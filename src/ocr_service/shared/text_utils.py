"""
Shared Text Utilities for Healthcare OCR System
================================================

Common text processing, cleaning, normalization, and formatting functions.
Consolidates duplicate text processing code from across the codebase.

Functions:
- normalize_text(): Standard text normalization
- clean_text(): Remove artifacts and unwanted characters
- format_text(): Text formatting utilities
- parse_structured_text(): Extract structured data from text

Usage:
    from ocr_service.shared.text_utils import normalize_text, clean_text

    text = normalize_text(raw_text)
    clean = clean_text(text)
"""

import re
import unicodedata
import logging
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TextStats:
    """Statistics about text content"""
    total_chars: int
    alpha_chars: int
    digit_chars: int
    space_chars: int
    special_chars: int
    word_count: int
    line_count: int
    avg_word_length: float


def normalize_text(
    text: str,
    lowercase: bool = False,
    remove_extra_spaces: bool = True,
    remove_non_printable: bool = True,
    normalize_unicode: bool = True
) -> str:
    """
    Standard text normalization.

    Consolidates 10+ normalize_text() variations from across the codebase.

    Args:
        text: Input text
        lowercase: Convert to lowercase (default: False)
        remove_extra_spaces: Collapse multiple spaces (default: True)
        remove_non_printable: Remove non-printable characters (default: True)
        normalize_unicode: Normalize Unicode to NFC form (default: True)

    Returns:
        Normalized text

    Examples:
        >>> normalize_text("  Hello    World  \\n\\n")
        "Hello World"

        >>> normalize_text("HeLLo WoRLd", lowercase=True)
        "hello world"
    """
    if not text:
        return ""

    processed = text

    # Unicode normalization
    if normalize_unicode:
        processed = unicodedata.normalize('NFC', processed)

    # Remove non-printable characters
    if remove_non_printable:
        processed = ''.join(
            char for char in processed
            if char.isprintable() or char.isspace()
        )

    # Collapse extra spaces
    if remove_extra_spaces:
        # Replace multiple spaces with single space
        processed = re.sub(r' +', ' ', processed)
        # Replace multiple newlines with single newline
        processed = re.sub(r'\n\n+', '\n\n', processed)
        # Strip leading/trailing whitespace
        processed = processed.strip()

    # Convert to lowercase if requested
    if lowercase:
        processed = processed.lower()

    return processed


def clean_text(
    text: str,
    remove_urls: bool = False,
    remove_emails: bool = False,
    remove_phone_numbers: bool = False,
    remove_special_chars: bool = False,
    allowed_special_chars: Optional[str] = None
) -> str:
    """
    Clean text by removing specific content types.

    Args:
        text: Input text
        remove_urls: Remove URLs (default: False)
        remove_emails: Remove email addresses (default: False)
        remove_phone_numbers: Remove phone numbers (default: False)
        remove_special_chars: Remove special characters (default: False)
        allowed_special_chars: Characters to keep if removing special chars

    Returns:
        Cleaned text

    Examples:
        >>> clean_text("Visit http://example.com", remove_urls=True)
        "Visit"

        >>> clean_text("Hello!!! World???", remove_special_chars=True)
        "Hello World"
    """
    if not text:
        return ""

    processed = text

    # Remove URLs
    if remove_urls:
        processed = re.sub(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',
            '',
            processed
        )

    # Remove email addresses
    if remove_emails:
        processed = re.sub(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            '',
            processed
        )

    # Remove phone numbers
    if remove_phone_numbers:
        processed = re.sub(
            r'[\+]?[(]?[0-9]{3}[)]?[-\s\.]?[0-9]{3}[-\s\.]?[0-9]{4,6}',
            '',
            processed
        )

    # Remove special characters
    if remove_special_chars:
        if allowed_special_chars:
            # Keep only alphanumeric, whitespace, and allowed special chars
            pattern = f'[^a-zA-Z0-9\\s{re.escape(allowed_special_chars)}]'
        else:
            # Keep only alphanumeric and whitespace
            pattern = r'[^a-zA-Z0-9\s]'

        processed = re.sub(pattern, '', processed)

    return processed.strip()


def format_text(
    text: str,
    capitalize_sentences: bool = False,
    fix_punctuation_spacing: bool = True,
    remove_duplicate_punctuation: bool = True
) -> str:
    """
    Format text for better readability.

    Args:
        text: Input text
        capitalize_sentences: Capitalize first letter of sentences (default: False)
        fix_punctuation_spacing: Fix spacing around punctuation (default: True)
        remove_duplicate_punctuation: Remove repeated punctuation (default: True)

    Returns:
        Formatted text

    Examples:
        >>> format_text("hello world  .  how are you")
        "hello world. how are you"

        >>> format_text("hello. world", capitalize_sentences=True)
        "Hello. World"
    """
    if not text:
        return ""

    processed = text

    # Remove duplicate punctuation
    if remove_duplicate_punctuation:
        processed = re.sub(r'([.!?])+', r'\1', processed)
        processed = re.sub(r'(,)+', r',', processed)

    # Fix punctuation spacing
    if fix_punctuation_spacing:
        # Remove space before punctuation
        processed = re.sub(r' +([.!?,;:])', r'\1', processed)
        # Add space after punctuation if missing
        processed = re.sub(r'([.!?,;:])([A-Za-z])', r'\1 \2', processed)

        # Fix parentheses spacing
        processed = re.sub(r'\(\s+', '(', processed)
        processed = re.sub(r'\s+\)', ')', processed)

        # Fix quotes spacing
        processed = re.sub(r'"\s+', '"', processed)
        processed = re.sub(r'\s+"', '"', processed)

    # Capitalize sentences
    if capitalize_sentences:
        # Capitalize first letter
        processed = processed[0].upper() + processed[1:] if len(processed) > 0 else processed

        # Capitalize after sentence-ending punctuation
        processed = re.sub(r'([.!?]\s+)([a-z])', lambda m: m.group(1) + m.group(2).upper(), processed)

    return processed.strip()


def sanitize_text(
    text: str,
    max_length: Optional[int] = None,
    allowed_chars: Optional[str] = None,
    replace_disallowed_with: str = ''
) -> str:
    """
    Sanitize text for safe storage/display.

    Args:
        text: Input text
        max_length: Maximum length (truncate if longer)
        allowed_chars: Allowed character set (regex pattern)
        replace_disallowed_with: Replacement for disallowed chars

    Returns:
        Sanitized text

    Examples:
        >>> sanitize_text("Hello<script>alert(1)</script>")
        "Hello alert(1)"

        >>> sanitize_text("Hello World", max_length=5)
        "Hello"
    """
    if not text:
        return ""

    processed = text

    # Remove HTML/XML tags
    processed = re.sub(r'<[^>]+>', '', processed)

    # Apply character whitelist if provided
    if allowed_chars:
        processed = re.sub(f'[^{allowed_chars}]', replace_disallowed_with, processed)

    # Truncate if needed
    if max_length and len(processed) > max_length:
        processed = processed[:max_length]

    return processed.strip()


def extract_lines(text: str, non_empty_only: bool = True) -> List[str]:
    """
    Extract lines from text.

    Args:
        text: Input text
        non_empty_only: Return only non-empty lines (default: True)

    Returns:
        List of lines

    Examples:
        >>> extract_lines("Line 1\\n\\nLine 2\\n")
        ["Line 1", "Line 2"]
    """
    if not text:
        return []

    lines = text.split('\n')

    if non_empty_only:
        lines = [line.strip() for line in lines if line.strip()]
    else:
        lines = [line.rstrip() for line in lines]

    return lines


def extract_words(
    text: str,
    min_length: int = 1,
    max_length: Optional[int] = None,
    lowercase: bool = False
) -> List[str]:
    """
    Extract words from text.

    Args:
        text: Input text
        min_length: Minimum word length (default: 1)
        max_length: Maximum word length (default: None)
        lowercase: Convert to lowercase (default: False)

    Returns:
        List of words

    Examples:
        >>> extract_words("Hello, world!")
        ["Hello", "world"]

        >>> extract_words("Hello, world!", lowercase=True)
        ["hello", "world"]
    """
    if not text:
        return []

    # Extract alphanumeric word sequences
    words = re.findall(r'\b[a-zA-Z0-9]+\b', text)

    # Apply filters
    words = [w for w in words if len(w) >= min_length]

    if max_length:
        words = [w for w in words if len(w) <= max_length]

    if lowercase:
        words = [w.lower() for w in words]

    return words


def get_text_stats(text: str) -> TextStats:
    """
    Get comprehensive statistics about text.

    Args:
        text: Input text

    Returns:
        TextStats object with detailed statistics

    Examples:
        >>> stats = get_text_stats("Hello World!")
        >>> print(f"Words: {stats.word_count}")
    """
    if not text:
        return TextStats(0, 0, 0, 0, 0, 0, 0, 0.0)

    total_chars = len(text)
    alpha_chars = sum(c.isalpha() for c in text)
    digit_chars = sum(c.isdigit() for c in text)
    space_chars = sum(c.isspace() for c in text)
    special_chars = total_chars - alpha_chars - digit_chars - space_chars

    words = extract_words(text)
    word_count = len(words)
    avg_word_length = sum(len(w) for w in words) / word_count if word_count > 0 else 0.0

    lines = extract_lines(text)
    line_count = len(lines)

    return TextStats(
        total_chars=total_chars,
        alpha_chars=alpha_chars,
        digit_chars=digit_chars,
        space_chars=space_chars,
        special_chars=special_chars,
        word_count=word_count,
        line_count=line_count,
        avg_word_length=avg_word_length
    )


def truncate_text(
    text: str,
    max_length: int,
    suffix: str = '...',
    word_boundary: bool = True
) -> str:
    """
    Truncate text to maximum length.

    Args:
        text: Input text
        max_length: Maximum length (including suffix)
        suffix: Suffix to add if truncated (default: '...')
        word_boundary: Truncate at word boundary (default: True)

    Returns:
        Truncated text

    Examples:
        >>> truncate_text("Hello World", 8)
        "Hello..."

        >>> truncate_text("Hello World", 8, word_boundary=False)
        "Hello Wo..."
    """
    if not text or len(text) <= max_length:
        return text

    truncate_at = max_length - len(suffix)

    if word_boundary:
        # Find last space before truncation point
        truncate_at = text.rfind(' ', 0, truncate_at)
        if truncate_at == -1:
            truncate_at = max_length - len(suffix)

    return text[:truncate_at].rstrip() + suffix


def remove_accents(text: str) -> str:
    """
    Remove accents from text (convert to ASCII).

    Args:
        text: Input text with accents

    Returns:
        Text without accents

    Examples:
        >>> remove_accents("café")
        "cafe"

        >>> remove_accents("naïve")
        "naive"
    """
    if not text:
        return ""

    # Normalize to NFD (decomposed form)
    nfd = unicodedata.normalize('NFD', text)

    # Remove combining characters (accents)
    without_accents = ''.join(
        char for char in nfd
        if unicodedata.category(char) != 'Mn'
    )

    return without_accents


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences.

    Args:
        text: Input text

    Returns:
        List of sentences

    Examples:
        >>> split_into_sentences("Hello world. How are you?")
        ["Hello world.", "How are you?"]
    """
    if not text:
        return []

    # Simple sentence splitting (can be enhanced with more sophisticated rules)
    sentences = re.split(r'([.!?]+\s+)', text)

    # Rejoin sentences with their punctuation
    result = []
    current = ""

    for part in sentences:
        current += part
        if re.match(r'[.!?]+\s+', part):
            result.append(current.strip())
            current = ""

    # Add remaining text
    if current.strip():
        result.append(current.strip())

    return result


# Export public API
__all__ = [
    'normalize_text',
    'clean_text',
    'format_text',
    'sanitize_text',
    'extract_lines',
    'extract_words',
    'get_text_stats',
    'truncate_text',
    'remove_accents',
    'split_into_sentences',
    'TextStats',
]
