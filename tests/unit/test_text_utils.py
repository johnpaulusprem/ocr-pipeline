#!/usr/bin/env python3
"""
Unit Tests for shared.text_utils Module
=========================================

Comprehensive tests for text processing, normalization, cleaning, and formatting.
Tests cover all functions and text manipulation utilities.
"""

import pytest
from ocr_service.shared.text_utils import (
    normalize_text,
    clean_text,
    format_text,
    sanitize_text,
    extract_lines,
    extract_words,
    get_text_stats,
    truncate_text,
    remove_accents,
    split_into_sentences,
    TextStats,
)


class TestNormalizeText:
    """Tests for normalize_text() function"""

    def test_normalize_basic(self):
        """Test basic normalization"""
        text = "  Hello    World  "

        normalized = normalize_text(text)

        assert normalized == "Hello World"

    def test_normalize_extra_spaces(self):
        """Test removing extra spaces"""
        text = "Hello     World     Test"

        normalized = normalize_text(text, remove_extra_spaces=True)

        assert "     " not in normalized
        assert normalized == "Hello World Test"

    def test_normalize_lowercase(self):
        """Test lowercase conversion"""
        text = "HeLLo WoRLd"

        normalized = normalize_text(text, lowercase=True)

        assert normalized == "hello world"

    def test_normalize_multiple_newlines(self):
        """Test normalizing multiple newlines"""
        text = "Line 1\n\n\n\nLine 2"

        normalized = normalize_text(text)

        assert "\n\n\n" not in normalized
        assert "Line 1\n\nLine 2" == normalized

    def test_normalize_non_printable_chars(self):
        """Test removing non-printable characters"""
        text = "Hello\x00\x01\x02World"

        normalized = normalize_text(text, remove_non_printable=True)

        assert "\x00" not in normalized
        assert "HelloWorld" in normalized

    def test_normalize_unicode(self):
        """Test Unicode normalization"""
        text = "café"  # May have combined or decomposed form

        normalized = normalize_text(text, normalize_unicode=True)

        assert isinstance(normalized, str)
        assert "caf" in normalized

    def test_normalize_preserve_case(self):
        """Test normalization without lowercase"""
        text = "  HeLLo WoRLd  "

        normalized = normalize_text(text, lowercase=False)

        assert "HeLLo WoRLd" == normalized

    def test_normalize_empty_text(self):
        """Test normalizing empty text"""
        assert normalize_text("") == ""
        assert normalize_text(None) == ""

    def test_normalize_all_options(self):
        """Test normalization with all options enabled"""
        text = "  HeLLo    WoRLd  \n\n\n  Test  "

        normalized = normalize_text(
            text,
            lowercase=True,
            remove_extra_spaces=True,
            remove_non_printable=True,
            normalize_unicode=True
        )

        assert normalized == "hello world\n\ntest"


class TestCleanText:
    """Tests for clean_text() function"""

    def test_clean_remove_urls(self):
        """Test removing URLs"""
        text = "Visit http://example.com and https://test.org"

        cleaned = clean_text(text, remove_urls=True)

        assert "http://" not in cleaned
        assert "https://" not in cleaned
        assert "Visit" in cleaned

    def test_clean_remove_emails(self):
        """Test removing email addresses"""
        text = "Contact us at info@example.com or support@test.org"

        cleaned = clean_text(text, remove_emails=True)

        assert "@" not in cleaned
        assert "Contact us at" in cleaned

    def test_clean_remove_phone_numbers(self):
        """Test removing phone numbers"""
        text = "Call 123-456-7890 or (555) 123-4567"

        cleaned = clean_text(text, remove_phone_numbers=True)

        assert "123-456-7890" not in cleaned
        assert "(555)" not in cleaned
        assert "Call" in cleaned

    def test_clean_remove_special_chars(self):
        """Test removing special characters"""
        text = "Hello!!! World??? Test###"

        cleaned = clean_text(text, remove_special_chars=True)

        assert "!" not in cleaned
        assert "?" not in cleaned
        assert "#" not in cleaned
        assert "Hello World Test" == cleaned

    def test_clean_with_allowed_special_chars(self):
        """Test removing special chars but allowing some"""
        text = "Hello!!! Test@@@  Price: $50"

        cleaned = clean_text(text, remove_special_chars=True, allowed_special_chars="$:")

        assert "!" not in cleaned
        assert "@" not in cleaned
        assert "$" in cleaned
        assert ":" in cleaned

    def test_clean_empty_text(self):
        """Test cleaning empty text"""
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_all_options(self):
        """Test cleaning with all options"""
        text = "Email: test@example.com, Call: 123-456-7890, Visit: http://test.com!!!"

        cleaned = clean_text(
            text,
            remove_urls=True,
            remove_emails=True,
            remove_phone_numbers=True,
            remove_special_chars=True
        )

        assert "@" not in cleaned
        assert "http" not in cleaned
        assert "123-456" not in cleaned
        assert "!" not in cleaned


class TestFormatText:
    """Tests for format_text() function"""

    def test_format_punctuation_spacing(self):
        """Test fixing punctuation spacing"""
        text = "Hello world  .  How are you  ?"

        formatted = format_text(text)

        assert "  ." not in formatted
        assert "  ?" not in formatted
        assert "Hello world. How are you?" == formatted

    def test_format_duplicate_punctuation(self):
        """Test removing duplicate punctuation"""
        text = "Hello!!! World??? Test..."

        formatted = format_text(text)

        assert "!!!" not in formatted
        assert "???" not in formatted
        assert "..." not in formatted

    def test_format_capitalize_sentences(self):
        """Test capitalizing sentences"""
        text = "hello world. how are you? fine thanks."

        formatted = format_text(text, capitalize_sentences=True)

        assert formatted.startswith("Hello")
        assert ". How" in formatted
        assert "? Fine" in formatted

    def test_format_fix_parentheses_spacing(self):
        """Test fixing parentheses spacing"""
        text = "Hello (  world  ) test"

        formatted = format_text(text)

        assert "(world)" in formatted

    def test_format_fix_quotes_spacing(self):
        """Test fixing quotes spacing"""
        text = '"  Hello World  "'

        formatted = format_text(text)

        assert '"Hello World"' in formatted

    def test_format_empty_text(self):
        """Test formatting empty text"""
        assert format_text("") == ""

    def test_format_all_options(self):
        """Test formatting with all options"""
        text = "hello world  .  how are you  ?  (  test  )"

        formatted = format_text(
            text,
            capitalize_sentences=True,
            fix_punctuation_spacing=True,
            remove_duplicate_punctuation=True
        )

        assert formatted.startswith("Hello")
        assert "  ." not in formatted
        assert "(test)" in formatted


class TestSanitizeText:
    """Tests for sanitize_text() function"""

    def test_sanitize_remove_html_tags(self):
        """Test removing HTML/XML tags"""
        text = "Hello<script>alert(1)</script>World"

        sanitized = sanitize_text(text)

        assert "<script>" not in sanitized
        assert "</script>" not in sanitized
        assert "HelloalertWorld" in sanitized or "Hello alert" in sanitized

    def test_sanitize_max_length(self):
        """Test truncating to max length"""
        text = "Hello World Test"

        sanitized = sanitize_text(text, max_length=5)

        assert len(sanitized) <= 5
        assert "Hello" == sanitized

    def test_sanitize_allowed_chars(self):
        """Test character whitelist"""
        text = "Hello123!@#"

        sanitized = sanitize_text(text, allowed_chars="a-zA-Z0-9")

        assert "!" not in sanitized
        assert "@" not in sanitized
        assert "Hello123" == sanitized

    def test_sanitize_replace_disallowed_chars(self):
        """Test replacing disallowed characters"""
        text = "Hello!World"

        sanitized = sanitize_text(text, allowed_chars="a-zA-Z", replace_disallowed_with="_")

        assert "!" not in sanitized
        assert "_" in sanitized

    def test_sanitize_empty_text(self):
        """Test sanitizing empty text"""
        assert sanitize_text("") == ""


class TestExtractLines:
    """Tests for extract_lines() function"""

    def test_extract_lines_basic(self):
        """Test basic line extraction"""
        text = "Line 1\nLine 2\nLine 3"

        lines = extract_lines(text)

        assert lines == ["Line 1", "Line 2", "Line 3"]

    def test_extract_lines_skip_empty(self):
        """Test skipping empty lines"""
        text = "Line 1\n\nLine 2\n\n\nLine 3"

        lines = extract_lines(text, non_empty_only=True)

        assert len(lines) == 3
        assert "" not in lines

    def test_extract_lines_include_empty(self):
        """Test including empty lines"""
        text = "Line 1\n\nLine 2"

        lines = extract_lines(text, non_empty_only=False)

        assert len(lines) == 3
        assert lines[1] == ""

    def test_extract_lines_with_whitespace(self):
        """Test extracting lines with whitespace"""
        text = "  Line 1  \n  Line 2  "

        lines = extract_lines(text)

        assert lines == ["Line 1", "Line 2"]

    def test_extract_lines_empty_text(self):
        """Test extracting from empty text"""
        assert extract_lines("") == []
        assert extract_lines(None) == []


class TestExtractWords:
    """Tests for extract_words() function"""

    def test_extract_words_basic(self):
        """Test basic word extraction"""
        text = "Hello, world!"

        words = extract_words(text)

        assert words == ["Hello", "world"]

    def test_extract_words_lowercase(self):
        """Test word extraction with lowercase"""
        text = "Hello World"

        words = extract_words(text, lowercase=True)

        assert words == ["hello", "world"]

    def test_extract_words_min_length(self):
        """Test filtering by minimum length"""
        text = "a an the hello world"

        words = extract_words(text, min_length=3)

        assert "a" not in words
        assert "an" not in words
        assert "the" in words
        assert "hello" in words

    def test_extract_words_max_length(self):
        """Test filtering by maximum length"""
        text = "cat dog elephant"

        words = extract_words(text, max_length=3)

        assert "cat" in words
        assert "dog" in words
        assert "elephant" not in words

    def test_extract_words_alphanumeric(self):
        """Test that only alphanumeric words are extracted"""
        text = "Hello123 world456 test"

        words = extract_words(text)

        assert "Hello123" in words
        assert "world456" in words

    def test_extract_words_empty_text(self):
        """Test extracting from empty text"""
        assert extract_words("") == []


class TestGetTextStats:
    """Tests for get_text_stats() function"""

    def test_get_stats_basic(self):
        """Test getting basic text statistics"""
        text = "Hello World!"

        stats = get_text_stats(text)

        assert isinstance(stats, TextStats)
        assert stats.total_chars > 0
        assert stats.word_count == 2
        assert stats.line_count == 1

    def test_get_stats_character_counts(self):
        """Test character count statistics"""
        text = "ABC 123"

        stats = get_text_stats(text)

        assert stats.alpha_chars == 3  # ABC
        assert stats.digit_chars == 3  # 123
        assert stats.space_chars == 1
        assert stats.total_chars == 7

    def test_get_stats_word_stats(self):
        """Test word statistics"""
        text = "Hello beautiful world"

        stats = get_text_stats(text)

        assert stats.word_count == 3
        # Average word length: (5 + 9 + 5) / 3 = 6.33
        assert 6.0 < stats.avg_word_length < 7.0

    def test_get_stats_multiline(self):
        """Test statistics for multiline text"""
        text = "Line 1\nLine 2\nLine 3"

        stats = get_text_stats(text)

        assert stats.line_count == 3

    def test_get_stats_empty_text(self):
        """Test statistics for empty text"""
        stats = get_text_stats("")

        assert stats.total_chars == 0
        assert stats.word_count == 0
        assert stats.avg_word_length == 0.0


class TestTruncateText:
    """Tests for truncate_text() function"""

    def test_truncate_basic(self):
        """Test basic text truncation"""
        text = "Hello World Test"

        truncated = truncate_text(text, max_length=10)

        assert len(truncated) <= 10
        assert truncated.endswith("...")

    def test_truncate_at_word_boundary(self):
        """Test truncation at word boundary"""
        text = "Hello World Test"

        truncated = truncate_text(text, max_length=10, word_boundary=True)

        assert "..." in truncated
        # Should not cut words in middle

    def test_truncate_custom_suffix(self):
        """Test truncation with custom suffix"""
        text = "Hello World"

        truncated = truncate_text(text, max_length=10, suffix="[...]")

        assert "[...]" in truncated

    def test_truncate_no_word_boundary(self):
        """Test truncation without word boundary"""
        text = "Hello World"

        truncated = truncate_text(text, max_length=8, word_boundary=False)

        assert len(truncated) <= 8

    def test_truncate_text_shorter_than_max(self):
        """Test that short text is not truncated"""
        text = "Hello"

        truncated = truncate_text(text, max_length=10)

        assert truncated == "Hello"

    def test_truncate_empty_text(self):
        """Test truncating empty text"""
        assert truncate_text("", max_length=10) == ""


class TestRemoveAccents:
    """Tests for remove_accents() function"""

    def test_remove_accents_basic(self):
        """Test basic accent removal"""
        text = "café"

        result = remove_accents(text)

        assert "cafe" == result

    def test_remove_accents_multiple(self):
        """Test removing multiple accents"""
        text = "naïve résumé"

        result = remove_accents(text)

        assert "naive resume" == result

    def test_remove_accents_various_languages(self):
        """Test accent removal from various languages"""
        text = "Zürich München"

        result = remove_accents(text)

        assert "Zurich Munchen" == result

    def test_remove_accents_preserve_ascii(self):
        """Test that ASCII characters are preserved"""
        text = "Hello World 123"

        result = remove_accents(text)

        assert result == "Hello World 123"

    def test_remove_accents_empty_text(self):
        """Test removing accents from empty text"""
        assert remove_accents("") == ""


class TestSplitIntoSentences:
    """Tests for split_into_sentences() function"""

    def test_split_sentences_basic(self):
        """Test basic sentence splitting"""
        text = "Hello world. How are you? I am fine."

        sentences = split_into_sentences(text)

        assert len(sentences) == 3
        assert "Hello world." in sentences
        assert "How are you?" in sentences

    def test_split_sentences_mixed_punctuation(self):
        """Test splitting with mixed punctuation"""
        text = "First sentence. Second sentence! Third sentence?"

        sentences = split_into_sentences(text)

        assert len(sentences) == 3

    def test_split_sentences_no_punctuation(self):
        """Test text without sentence-ending punctuation"""
        text = "Just one sentence"

        sentences = split_into_sentences(text)

        assert len(sentences) == 1
        assert sentences[0] == "Just one sentence"

    def test_split_sentences_empty_text(self):
        """Test splitting empty text"""
        assert split_into_sentences("") == []

    def test_split_sentences_preserve_punctuation(self):
        """Test that punctuation is preserved"""
        text = "Question? Answer."

        sentences = split_into_sentences(text)

        assert sentences[0].endswith("?")
        assert sentences[1].endswith(".")


# Integration tests
class TestTextUtilsIntegration:
    """Integration tests combining multiple functions"""

    def test_complete_text_processing_pipeline(self):
        """Test complete text processing workflow"""
        raw_text = "  HeLLo!!!   Visit http://example.com  .  How are you???  "

        # Step 1: Clean
        cleaned = clean_text(raw_text, remove_urls=True, remove_special_chars=True, allowed_special_chars=".")

        # Step 2: Normalize
        normalized = normalize_text(cleaned, lowercase=True, remove_extra_spaces=True)

        # Step 3: Format
        formatted = format_text(normalized, capitalize_sentences=True)

        # Step 4: Get stats
        stats = get_text_stats(formatted)

        # Assertions
        assert "http" not in formatted
        assert "!!!" not in formatted
        assert stats.word_count > 0

    def test_sanitize_and_truncate_workflow(self):
        """Test sanitization and truncation workflow"""
        text = "Hello<script>alert()</script> World Test Long Content"

        # Sanitize
        sanitized = sanitize_text(text, max_length=100)

        # Truncate
        truncated = truncate_text(sanitized, max_length=20)

        assert "<script>" not in truncated
        assert len(truncated) <= 20

    def test_extract_and_analyze_workflow(self):
        """Test extraction and analysis workflow"""
        text = """
        First line with some content
        Second line with more content
        Third line with additional content
        """

        # Extract lines
        lines = extract_lines(text)

        # Extract words from each line
        all_words = []
        for line in lines:
            words = extract_words(line, min_length=4)
            all_words.extend(words)

        # Get statistics
        stats = get_text_stats(" ".join(all_words))

        assert len(lines) == 3
        assert len(all_words) > 0
        assert stats.word_count > 0

    def test_multilingual_text_processing(self):
        """Test processing text with accents and special characters"""
        text = "  Café résumé naïve  "

        # Normalize
        normalized = normalize_text(text)

        # Remove accents
        ascii_text = remove_accents(normalized)

        # Extract words
        words = extract_words(ascii_text, lowercase=True)

        assert "café" not in ascii_text
        assert "cafe" in ascii_text or "cafe" in words


# Parameterized tests
@pytest.mark.parametrize("text,expected_word_count", [
    ("Hello World", 2),
    ("One", 1),
    ("One Two Three Four", 4),
    ("", 0),
])
def test_extract_words_parametrized(text, expected_word_count):
    """Parametrized test for word extraction"""
    words = extract_words(text)
    assert len(words) == expected_word_count


@pytest.mark.parametrize("text,max_len,should_truncate", [
    ("Short", 10, False),
    ("This is a very long text", 10, True),
    ("Hello World", 5, True),
])
def test_truncate_parametrized(text, max_len, should_truncate):
    """Parametrized test for truncation"""
    truncated = truncate_text(text, max_len)
    if should_truncate:
        assert len(truncated) <= max_len
        assert "..." in truncated
    else:
        assert truncated == text


@pytest.mark.parametrize("text,expected_result", [
    ("café", "cafe"),
    ("naïve", "naive"),
    ("résumé", "resume"),
    ("Hello", "Hello"),  # No accents
])
def test_remove_accents_parametrized(text, expected_result):
    """Parametrized test for accent removal"""
    result = remove_accents(text)
    assert result == expected_result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
