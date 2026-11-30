"""
Clean extracted text before chunking: remove repeated PDF headers/footers,
page numbers and "=====" lines, fix hyphenation, join PDF line breaks,
normalize whitespace and drop (almost) empty documents.
"""

import re
import unicodedata
from collections import Counter, defaultdict

from src.loaders import Document

PAGE_NUMBER_RE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
DECORATION_RE = re.compile(r"^\s*[=\-*_~#]{3,}\s*$")
HYPHEN_BREAK_RE = re.compile(r"(\w)-\n\s*(\w)")
MIN_CHARS = 20


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    # non-breaking space, zero-width space, soft hyphen
    text = text.replace(" ", " ").replace("​", "").replace("­", "")
    return text


def fix_hyphenation(text: str) -> str:
    """'classi-\\nfication' -> 'classification'."""
    return HYPHEN_BREAK_RE.sub(r"\1\2", text)


def remove_junk_lines(text: str, repeated_lines: set[str] | None = None) -> str:
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if PAGE_NUMBER_RE.match(stripped) or DECORATION_RE.match(stripped):
            continue
        if repeated_lines and stripped in repeated_lines:
            continue
        kept.append(line.rstrip())
    return "\n".join(kept)


def join_pdf_lines(text: str) -> str:
    """Join the printed lines of a PDF page into paragraphs, keeping short lines (headings) separate."""
    lines = [ln.strip() for ln in text.splitlines()]
    paragraphs, current = [], []
    for line in lines:
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(line)
        # A short line without final punctuation is most likely a heading.
        if len(line) < 60 and not line.endswith((".", ",", ";", ":")):
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\t", "    ")
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"[ ]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_repeated_lines(docs: list[Document], min_ratio: float = 0.5) -> dict[str, set[str]]:
    """Find running headers/footers: lines repeated on at least min_ratio of a PDF's pages."""
    pages_per_file = defaultdict(list)
    for doc in docs:
        if "page" in doc.metadata:
            pages_per_file[doc.metadata["file_name"]].append(doc.text)

    repeated = {}
    for file_name, pages in pages_per_file.items():
        if len(pages) < 2:
            continue
        counts = Counter()
        for page in pages:
            counts.update({ln.strip() for ln in page.splitlines() if ln.strip()})
        # Require at least 2 pages, otherwise every line of a 2-page file would match.
        repeated[file_name] = {ln for ln, c in counts.items()
                               if c >= 2 and c / len(pages) >= min_ratio}
    return repeated


def clean_text(text: str, repeated_lines: set[str] | None = None, is_pdf: bool = False) -> str:
    text = normalize_unicode(text)
    text = fix_hyphenation(text)
    text = remove_junk_lines(text, repeated_lines)
    if is_pdf:
        text = join_pdf_lines(text)
    return normalize_whitespace(text)


def clean_documents(docs: list[Document]) -> list[Document]:
    """Clean all documents and drop the ones that end up (almost) empty."""
    repeated = find_repeated_lines(docs)
    cleaned = []
    for doc in docs:
        is_pdf = doc.metadata.get("file_type") == "pdf"
        text = clean_text(doc.text, repeated.get(doc.metadata["file_name"]), is_pdf=is_pdf)
        if len(text) >= MIN_CHARS:
            cleaned.append(Document(text=text, metadata=dict(doc.metadata)))
    return cleaned
