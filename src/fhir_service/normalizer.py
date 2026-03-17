"""Normalize OCR output from 3 sources into unified text with page markers."""
import html as html_lib

from bs4 import BeautifulSoup


def normalize_region(text: str, fmt: str) -> str:
    """Normalize a single region's text based on its format."""
    if fmt == "html":
        return _strip_html(text)
    return text


def normalize_text(regions: list[dict]) -> str:
    """Normalize a flat list of regions into unified text."""
    parts = []
    for r in regions:
        normalized = normalize_region(r.get("text", ""), r.get("format", "plain"))
        if normalized.strip():
            parts.append(normalized)
    return "\n".join(parts)


def normalize_pages(pages: list[dict]) -> str:
    """Normalize multi-page document with page markers."""
    parts = []
    for page in sorted(pages, key=lambda p: p.get("page_num", 0)):
        page_num = page.get("page_num", 0) + 1
        parts.append(f"[PAGE {page_num}]")
        for region in page.get("regions", []):
            normalized = normalize_region(region.get("text", ""), region.get("format", "plain"))
            if normalized.strip():
                parts.append(normalized)
    return "\n".join(parts)


def _strip_html(raw_html: str) -> str:
    """Convert HTML to plain text using BeautifulSoup. Preserves table structure."""
    soup = BeautifulSoup(raw_html, "html.parser")

    # Replace <br> with newlines
    for br in soup.find_all("br"):
        br.replace_with("\n")

    # Replace table cells with pipe-separated values, rows with newlines
    for td in soup.find_all("td"):
        td.string = (td.get_text(strip=True) or "") + " | "
    for tr in soup.find_all("tr"):
        tr.append("\n")

    text = soup.get_text()
    text = html_lib.unescape(text)  # Handle &amp; &lt; etc.
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()
