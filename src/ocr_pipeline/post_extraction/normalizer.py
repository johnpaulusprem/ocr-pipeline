"""Normalize mixed plain text + HTML into unified text."""
import re


def normalize_region(text: str, format: str) -> str:
    if format == "plain":
        return text
    if format == "html":
        return _strip_html(text)
    return text


def _strip_html(html: str) -> str:
    text = re.sub(r'<br\s*/?>', '\n', html)
    text = re.sub(r'</tr>', '\n', text)
    text = re.sub(r'</td>', ' | ', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[ \t]+', ' ', text)  # Only collapse horizontal whitespace
    lines = [line.strip() for line in text.splitlines()]
    return '\n'.join(line for line in lines if line).strip()
