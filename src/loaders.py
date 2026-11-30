"""
Load PDF, DOCX, TXT and CSV files into Document objects.

Each document is one piece of text (a PDF page, a section, a CSV row) with
metadata: course, file_name, file_type and page, row or section.
"""

import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pymupdf
from docx import Document as DocxDocument

from src.config import COURSES, DATA_DIR, SUPPORTED_EXTENSIONS


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


# Loaders take a file path or the file's bytes (uploads are never written to disk).
Source = Path | bytes


def _base_metadata(file_name: str, course: str) -> dict:
    return {
        "course": course,
        "file_name": file_name,
        "file_type": Path(file_name).suffix.lower().lstrip("."),
    }


def _file_name(source: Source, file_name: str | None) -> str:
    return file_name or Path(source).name


def load_pdf(source: Source, course: str, file_name: str | None = None) -> list[Document]:
    """One document per PDF page."""
    name = _file_name(source, file_name)
    docs = []
    if isinstance(source, bytes):
        pdf_file = pymupdf.open(stream=source, filetype="pdf")
    else:
        pdf_file = pymupdf.open(source)
    with pdf_file as pdf:
        if pdf.needs_pass:
            raise ValueError("the PDF is password protected")
        for page_number, page in enumerate(pdf, start=1):
            # "blocks" keeps paragraphs apart. b[6] == 0 means a text block.
            blocks = page.get_text("blocks", sort=True)
            text = "\n\n".join(b[4].strip() for b in blocks if b[6] == 0)
            meta = _base_metadata(name, course) | {"page": page_number}
            docs.append(Document(text=text, metadata=meta))
    return docs


def load_docx(source: Source, course: str, file_name: str | None = None) -> list[Document]:
    """One document per heading section, plus one document per table."""
    name = _file_name(source, file_name)
    docx = DocxDocument(io.BytesIO(source) if isinstance(source, bytes) else str(source))
    docs = []
    section, lines = "Introduction", []

    def flush():
        if any(line.strip() for line in lines):
            meta = _base_metadata(name, course) | {"section": section}
            docs.append(Document(text="\n\n".join(lines), metadata=meta))

    for par in docx.paragraphs:
        style = par.style.name if par.style is not None else ""
        if style.startswith("Heading") or style == "Title":
            flush()
            section, lines = par.text.strip() or section, []
        elif par.text.strip():
            lines.append(par.text)
    flush()

    # Write table rows as "header: value" pairs so each row makes sense on its own.
    for t_index, table in enumerate(docx.tables, start=1):
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        if not rows:
            continue
        header, body = rows[0], rows[1:]
        row_texts = []
        for row in body:
            row_texts.append(" | ".join(f"{h}: {v}" for h, v in zip(header, row) if v))
        meta = _base_metadata(name, course) | {"section": f"Table {t_index}"}
        docs.append(Document(text="\n\n".join(row_texts), metadata=meta))
    return docs


def load_txt(source: Source, course: str, file_name: str | None = None) -> list[Document]:
    """One document per section. A section starts at a heading underlined with ---- or ====."""
    name = _file_name(source, file_name)
    if isinstance(source, bytes):
        text = source.decode("utf-8", errors="replace")
    else:
        text = source.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    docs, section, buf = [], "Introduction", []

    def flush():
        if any(line.strip() for line in buf):
            meta = _base_metadata(name, course) | {"section": section}
            docs.append(Document(text="\n".join(buf), metadata=meta))

    for i, line in enumerate(lines):
        next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
        is_heading = (line.strip() and len(next_line) >= 3
                      and set(next_line) <= {"-", "="} and i > 0)
        if is_heading:
            flush()
            section, buf = line.strip(), []
        else:
            buf.append(line)
    flush()
    return docs


def load_csv(source: Source, course: str, file_name: str | None = None,
             rows_per_doc: int = 1) -> list[Document]:
    """One document per CSV row (or per group of rows_per_doc rows).

    Rows are written as "column: value" lines. URL columns are skipped.
    """
    name = _file_name(source, file_name)
    data = io.BytesIO(source) if isinstance(source, bytes) else source
    df = pd.read_csv(data, encoding="utf-8").fillna("")
    text_columns = [c for c in df.columns if "url" not in c.lower()]
    docs = []
    for start in range(0, len(df), rows_per_doc):
        group = df.iloc[start:start + rows_per_doc]
        parts = []
        for _, row in group.iterrows():
            parts.append("\n".join(f"{col}: {row[col]}" for col in text_columns))
        # 1-based row number, header not counted
        meta = _base_metadata(name, course) | {"row": start + 1}
        docs.append(Document(text="\n\n".join(parts), metadata=meta))
    return docs


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt, ".csv": load_csv}


def load_file(path: Path, course: str) -> list[Document]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return loader(path, course)


def load_bytes(data: bytes, file_name: str, course: str) -> list[Document]:
    """Load a file that only exists in memory, such as an upload."""
    loader = LOADERS.get(Path(file_name).suffix.lower())
    if loader is None:
        raise ValueError(f"unsupported file type '{Path(file_name).suffix}'")
    return loader(data, course, file_name=file_name)


def list_course_files(data_dir: Path = DATA_DIR) -> list[tuple[str, Path]]:
    """Return (course, path) for every supported file in data/<course>/."""
    files = []
    for course in COURSES:
        course_dir = data_dir / course
        if not course_dir.exists():
            continue
        for path in sorted(course_dir.iterdir()):
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append((course, path))
    return files


def load_all_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load all course files into one list of documents."""
    docs = []
    for course, path in list_course_files(data_dir):
        docs.extend(load_file(path, course))
    return docs
