"""
Build the course files in data/ from openly licensed text (Wikipedia, CC BY-SA 4.0,
and the Python docs, PSF License) and write data/SOURCES.md.

The files are already in the repo; run this only to rebuild them:

    python scripts/prepare_data.py
"""

import csv
import re
import time
from datetime import date
from pathlib import Path

import requests
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Wikipedia asks API clients to identify themselves.
HEADERS = {"User-Agent": "CourseRAGStudentProject/1.0 (educational course project)"}
WIKI_API = "https://en.wikipedia.org/w/api.php"
CPYTHON_RAW = "https://raw.githubusercontent.com/python/cpython/3.13/Doc/"

WIKI_LICENSE = "CC BY-SA 4.0 (Wikipedia text)"
PSF_LICENSE = "PSF License Version 2 (Python documentation)"

# Filled while building, written to SOURCES.md at the end.
SOURCES = []

SKIP_SECTIONS = {"see also", "references", "external links", "notes",
                 "further reading", "bibliography", "citations", "sources"}


# Download helpers

def remove_latex(text):
    """Remove '{\\displaystyle ...}' blocks that Wikipedia leaves in plain text."""
    out, i = [], 0
    marker = "{\\displaystyle"
    while i < len(text):
        if text.startswith(marker, i):
            depth = 0
            while i < len(text):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        else:
            out.append(text[i])
            i += 1
    text = "".join(out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def fetch_wikipedia(title, intro_only=False):
    """Return (plain_text, revision_id, title) for a Wikipedia article."""
    params = {
        "action": "query", "prop": "extracts|info", "explaintext": 1,
        "titles": title, "format": "json", "formatversion": 2, "redirects": 1,
    }
    if intro_only:
        params["exintro"] = 1
    # Retry with a growing delay on HTTP 429.
    for attempt in range(6):
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
        if resp.status_code != 429:
            break
        time.sleep(5 * (attempt + 1))
    resp.raise_for_status()
    page = resp.json()["query"]["pages"][0]
    time.sleep(1.5)
    if "extract" not in page:
        raise LookupError(f"Wikipedia article not found: {title}")
    return remove_latex(page["extract"]), page["lastrevid"], page["title"]


def split_wiki_sections(text):
    """Split Wikipedia plain text into a list of (heading, body) pairs."""
    parts = re.split(r"\n(={2,4})\s*(.+?)\s*\1\n", "\n" + text)
    sections = [("Introduction", parts[0].strip())]
    for i in range(1, len(parts) - 1, 3):
        sections.append((parts[i + 1].strip(), parts[i + 2].strip()))
    return sections


def fit_paragraphs(body, budget):
    """Return the leading paragraphs of body whose total length fits in budget."""
    out, used = [], 0
    for par in body.split("\n\n"):
        if used + len(par) > budget:
            break
        out.append(par)
        used += len(par) + 2
    return "\n\n".join(out)


def wiki_sections(title, wanted=None, max_chars=12000):
    """Fetch an article and keep the intro plus the wanted sections (in order)."""
    text, revid, real_title = fetch_wikipedia(title)
    kept, total = [], 0
    for heading, body in split_wiki_sections(text):
        if heading.lower() in SKIP_SECTIONS or not body:
            continue
        if wanted is not None and heading != "Introduction" and heading not in wanted:
            continue
        if total + len(body) > max_chars:
            # Keep only the paragraphs that still fit, then stop.
            body = fit_paragraphs(body, max_chars - total)
            if body:
                kept.append((heading, body))
            break
        kept.append((heading, body))
        total += len(body)
    url = f"https://en.wikipedia.org/w/index.php?title={real_title.replace(' ', '_')}&oldid={revid}"
    return kept, url, real_title


def wiki_summary(title, sentences=2):
    """Return the first few sentences of an article's introduction."""
    text, revid, real_title = fetch_wikipedia(title, intro_only=True)
    first_par = " ".join(text.split("\n\n")[0].split())
    # Split on sentence ends, but not after initials such as "E. F. Codd".
    pieces = re.split(r"(?<=[a-z0-9)\]][.!?])\s+(?=[A-Z])", first_par)
    url = f"https://en.wikipedia.org/w/index.php?title={real_title.replace(' ', '_')}&oldid={revid}"
    return " ".join(pieces[:sentences]), url


def fetch_cpython_doc(path):
    """Download a reStructuredText file from the CPython documentation."""
    resp = requests.get(CPYTHON_RAW + path, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text, CPYTHON_RAW + path


def rst_to_text(rst):
    """Minimal reStructuredText to plain text conversion."""
    lines, skip_block = [], False
    for line in rst.splitlines():
        stripped = line.strip()
        # Drop directives like '.. index::' and their indented options.
        if stripped.startswith(".. "):
            # Keep method signatures such as 'list.append(x)'.
            sig = re.match(r"\.\. (?:method|function|class)::\s*(.+)", stripped)
            if sig:
                lines.append(sig.group(1))
                skip_block = False
            else:
                skip_block = not stripped.startswith(".. code-block")
            continue
        if skip_block:
            if stripped == "" or line.startswith("   "):
                if stripped == "":
                    skip_block = False
                continue
            skip_block = False
        if stripped and re.fullmatch(r"[=*\-~^]{3,}", stripped):
            continue
        lines.append(line.rstrip())
    text = "\n".join(lines)
    text = re.sub(r":[a-z:]+:`!?~?([^`<]+?)\s*<[^>]+>`", r"\1", text)   # :ref:`text <target>`
    text = re.sub(r":[a-z:]+:`!?~?([^`]+)`", r"\1", text)               # :func:`len`
    text = re.sub(r"``([^`]+)``", r"\1", text)                           # ``code``
    text = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", text)              # `link <url>`_
    text = re.sub(r"::\n", ":\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def rst_sections(rst_text, max_chars):
    """Split an RST file into (heading, body) pairs, up to max_chars of text."""
    sections, heading, buf = [], "Introduction", []
    raw_lines = rst_text.splitlines()
    for i, line in enumerate(raw_lines):
        nxt = raw_lines[i + 1] if i + 1 < len(raw_lines) else ""
        if line.strip() and re.fullmatch(r"[=\-~^]{3,}", nxt.strip()) and not line.startswith(" "):
            sections.append((heading, "\n".join(buf)))
            heading, buf = line.strip(), []
        else:
            buf.append(line)
    sections.append((heading, "\n".join(buf)))

    kept, total = [], 0
    for heading, body in sections:
        heading = rst_to_text(heading).strip("* ")
        body = rst_to_text(body)
        if not body:
            continue
        if total + len(body) > max_chars:
            # Keep only the paragraphs that still fit, then stop.
            body = fit_paragraphs(body, max_chars - total)
            if body:
                kept.append((heading, body))
            break
        kept.append((heading, body))
        total += len(body)
    return kept


# Writers for the four file types

def write_pdf(path, title, sections):
    """Write sections to a PDF with a running header and page-number footer."""
    styles = getSampleStyleSheet()

    def esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def header_footer(canvas, doc):
        # Repeated on every page on purpose, so the cleaning step has something to remove.
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, f"{title} - Course Reader")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    story = [Paragraph(esc(title), styles["Title"]), Spacer(1, 12)]
    for heading, body in sections:
        if heading != "Introduction":
            story.append(Paragraph(esc(heading), styles["Heading2"]))
        for par in body.split("\n\n"):
            par = " ".join(par.split())
            if par:
                story.append(Paragraph(esc(par), styles["BodyText"]))
                story.append(Spacer(1, 4))
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm)
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)


def write_docx(path, title, sections, table_rows=None, table_title=None):
    """Write sections (and an optional two-column table) to a DOCX file."""
    doc = Document()
    doc.add_heading(title, level=0)
    for heading, body in sections:
        if heading != "Introduction":
            doc.add_heading(heading, level=1)
        for par in body.split("\n\n"):
            # Keep line breaks in indented code examples.
            par = par.strip("\n")
            if par.strip():
                doc.add_paragraph(par if par.startswith("   ") else " ".join(par.split()))
    if table_rows:
        doc.add_heading(table_title or "Summary table", level=1)
        table = doc.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.rows[0].cells[0].text = "Term"
        table.rows[0].cells[1].text = "Definition"
        for term, definition in table_rows:
            cells = table.add_row().cells
            cells[0].text = term
            cells[1].text = definition
    doc.save(str(path))


def write_txt(path, title, sections):
    """Write sections to a plain UTF-8 text file."""
    parts = [title, "=" * len(title), ""]
    for heading, body in sections:
        if heading != "Introduction":
            parts += [heading, "-" * len(heading)]
        parts += [body, ""]
    path.write_text("\n".join(parts), encoding="utf-8")


def write_csv(path, header, rows):
    """Write rows to a UTF-8 CSV file."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def add_source(course, file_name, origin, url, license_name, note=""):
    SOURCES.append((course, file_name, origin, url, license_name, note))


# Course builders

def glossary_from_wikipedia(course, file_name, terms):
    """Build a term/definition CSV from Wikipedia article summaries."""
    rows = []
    for term, article in terms:
        try:
            definition, url = wiki_summary(article)
        except LookupError as err:
            print(f"Skipping glossary term: {err}")
            continue
        rows.append((term, definition, url))
    write_csv(DATA_DIR / course / file_name, ["term", "definition", "source_url"], rows)
    add_source(course, file_name, f"Introductions of {len(rows)} Wikipedia articles "
               "(first two sentences each, URL per row in the CSV)",
               "https://en.wikipedia.org", WIKI_LICENSE, "Converted to a term/definition glossary.")


def build_machine_learning():
    course = "machine_learning"
    (DATA_DIR / course).mkdir(parents=True, exist_ok=True)

    # PDF: overview of machine learning.
    secs, url, t = wiki_sections("Machine learning", wanted=[
        "History", "Relationships to other fields", "Theory", "Approaches",
        "Supervised learning", "Unsupervised learning", "Reinforcement learning",
        "Limitations", "Bias", "Overfitting"], max_chars=14000)
    write_pdf(DATA_DIR / course / "ml_foundations.pdf", "Machine Learning Foundations", secs)
    add_source(course, "ml_foundations.pdf", f"Wikipedia: {t}", url, WIKI_LICENSE,
               "Selected sections, rendered to PDF with reportlab.")

    # DOCX: lecture notes on supervised learning + overfitting, with a table.
    s1, url1, t1 = wiki_sections("Supervised learning", wanted=[
        "Steps to follow", "Algorithm choice", "Bias–variance tradeoff",
        "Function complexity and amount of training data", "Dimensionality of the input space",
        "Noise in the output values", "Other factors to consider", "Algorithms"], max_chars=8000)
    s2, url2, t2 = wiki_sections("Overfitting", wanted=[
        "Machine learning", "Consequences", "Remedy", "Underfitting"], max_chars=5000)
    table = []
    for term, article in [("Bias-variance tradeoff", "Bias–variance tradeoff"),
                          ("Cross-validation", "Cross-validation (statistics)"),
                          ("Regularization", "Regularization (mathematics)"),
                          ("Early stopping", "Early stopping")]:
        definition, _ = wiki_summary(article)
        table.append((term, definition))
    write_docx(DATA_DIR / course / "supervised_learning_lecture.docx",
               "Lecture Notes: Supervised Learning and Overfitting",
               s1 + [("Overfitting" if h == "Introduction" else h, b) for h, b in s2],
               table_rows=table, table_title="Key concepts for model evaluation")
    add_source(course, "supervised_learning_lecture.docx", f"Wikipedia: {t1}; {t2}; plus intros of "
               "Bias-variance tradeoff, Cross-validation, Regularization, Early stopping",
               f"{url1} ; {url2}", WIKI_LICENSE, "Rearranged as lecture notes with a summary table.")

    # TXT: k-means clustering notes.
    secs, url, t = wiki_sections("K-means clustering", wanted=[
        "Description", "History", "Algorithms", "Standard algorithm (naive k-means)",
        "Initialization methods", "Discussion", "Applications"], max_chars=9000)
    write_txt(DATA_DIR / course / "kmeans_clustering_notes.txt", "K-Means Clustering", secs)
    add_source(course, "kmeans_clustering_notes.txt", f"Wikipedia: {t}", url, WIKI_LICENSE,
               "Selected sections as plain text.")

    # CSV: glossary.
    glossary_from_wikipedia(course, "ml_glossary.csv", [
        ("Neural network", "Neural network (machine learning)"),
        ("Decision tree learning", "Decision tree learning"),
        ("Random forest", "Random forest"),
        ("Support vector machine", "Support vector machine"),
        ("Linear regression", "Linear regression"),
        ("Logistic regression", "Logistic regression"),
        ("k-nearest neighbors", "K-nearest neighbors algorithm"),
        ("Naive Bayes classifier", "Naive Bayes classifier"),
        ("Gradient descent", "Gradient descent"),
        ("Backpropagation", "Backpropagation"),
        ("Principal component analysis", "Principal component analysis"),
        ("Confusion matrix", "Confusion matrix"),
        ("Precision and recall", "Precision and recall"),
        ("F1 score", "F-score"),
        ("Feature engineering", "Feature engineering"),
        ("Training, validation and test sets", "Training, validation, and test data sets"),
        ("Hyperparameter", "Hyperparameter (machine learning)"),
        ("Deep learning", "Deep learning"),
        ("Transfer learning", "Transfer learning"),
        ("Ensemble learning", "Ensemble learning"),
    ])


def build_python():
    course = "python_programming"
    (DATA_DIR / course).mkdir(parents=True, exist_ok=True)

    # TXT: Python tutorial chapter "More Control Flow Tools".
    rst, url = fetch_cpython_doc("tutorial/controlflow.rst")
    secs = rst_sections(rst, max_chars=15000)
    write_txt(DATA_DIR / course / "python_control_flow.txt",
              "Python Tutorial: More Control Flow Tools", secs)
    add_source(course, "python_control_flow.txt",
               "Python 3.13 documentation, The Python Tutorial, chapter 4 'More Control Flow Tools'",
               url, PSF_LICENSE, "Converted from reStructuredText to plain text, first sections only.")

    # DOCX: Python tutorial chapter "Data Structures".
    rst, url = fetch_cpython_doc("tutorial/datastructures.rst")
    secs = rst_sections(rst, max_chars=16000)
    write_docx(DATA_DIR / course / "python_data_structures.docx",
               "Lecture Notes: Python Data Structures", secs)
    add_source(course, "python_data_structures.docx",
               "Python 3.13 documentation, The Python Tutorial, chapter 5 'Data Structures'",
               url, PSF_LICENSE, "Converted from reStructuredText to DOCX lecture notes.")

    # PDF: overview of the Python language from Wikipedia.
    secs, url, t = wiki_sections("Python (programming language)", wanted=[
        "History", "Design philosophy and features", "Syntax and semantics", "Indentation",
        "Statements and control flow", "Expressions", "Typing", "Arithmetic operations",
        "Libraries", "Development environments"], max_chars=14000)
    write_pdf(DATA_DIR / course / "python_language_overview.pdf",
              "The Python Programming Language", secs)
    add_source(course, "python_language_overview.pdf", f"Wikipedia: {t}", url, WIKI_LICENSE,
               "Selected sections, rendered to PDF with reportlab.")

    # CSV: entries from the official Python glossary.
    rst, url = fetch_cpython_doc("glossary.rst")
    wanted = ["argument", "bytecode", "class", "decorator", "dictionary",
              "dictionary comprehension", "docstring", "duck-typing", "EAFP",
              "expression", "f-string", "function", "generator", "generator expression",
              "global interpreter lock", "hashable", "immutable", "importing", "iterable",
              "iterator", "keyword argument", "lambda", "list", "list comprehension",
              "method", "module", "mutable", "namespace", "package", "parameter",
              "PEP", "positional argument", "Pythonic", "sequence", "set comprehension",
              "slice", "statement", "type hint", "virtual environment", "Zen of Python"]
    entries, term, buf = {}, None, []
    for line in rst.splitlines():
        if line.startswith("   ") and not line.startswith("    ") and line.strip():
            if term:
                entries[term] = buf
            term, buf = line.strip(), []
        elif line.startswith("      ") and term:
            buf.append(line)
        elif line.strip() == "" and term:
            buf.append("")
    if term:
        entries[term] = buf
    rows = []
    for w in wanted:
        if w in entries:
            definition = rst_to_text("\n".join(entries[w]))
            paragraphs = definition.split("\n\n")
            definition = paragraphs[0]
            # A paragraph ending with ':' introduces a list, so keep the list too.
            if definition.rstrip().endswith(":") and len(paragraphs) > 1:
                definition += " " + " ".join(paragraphs[1:3])
            definition = " ".join(definition.split())
            rows.append((w, definition))
    write_csv(DATA_DIR / course / "python_glossary.csv", ["term", "definition"], rows)
    add_source(course, "python_glossary.csv",
               f"Python 3.13 documentation, Glossary ({len(rows)} selected entries)",
               url, PSF_LICENSE, "First paragraph of each entry, converted to a CSV glossary.")


def build_databases():
    course = "databases_sql"
    (DATA_DIR / course).mkdir(parents=True, exist_ok=True)

    # PDF: overview of SQL.
    secs, url, t = wiki_sections("SQL", wanted=[
        "History", "Interoperability and standardization", "Syntax",
        "Procedural extensions", "Criticisms", "Alternatives",
        "Distributed SQL processing"], max_chars=13000)
    write_pdf(DATA_DIR / course / "sql_language_overview.pdf", "The SQL Language", secs)
    add_source(course, "sql_language_overview.pdf", f"Wikipedia: {t}", url, WIKI_LICENSE,
               "Selected sections, rendered to PDF with reportlab.")

    # DOCX: database normalization lecture notes with a table of normal forms.
    secs, url, t = wiki_sections("Database normalization", wanted=[
        "Objectives", "Minimize redesign when extending the database structure",
        "Avoid anomalies", "Normal forms"], max_chars=8000)
    table = []
    for term, article in [("First normal form (1NF)", "First normal form"),
                          ("Second normal form (2NF)", "Second normal form"),
                          ("Third normal form (3NF)", "Third normal form"),
                          ("Boyce-Codd normal form (BCNF)", "Boyce–Codd normal form"),
                          ("Denormalization", "Denormalization")]:
        definition, _ = wiki_summary(article)
        table.append((term, definition))
    write_docx(DATA_DIR / course / "database_normalization_notes.docx",
               "Lecture Notes: Database Normalization", secs,
               table_rows=table, table_title="Normal forms at a glance")
    add_source(course, "database_normalization_notes.docx",
               f"Wikipedia: {t}; plus intros of First/Second/Third normal form, BCNF, Denormalization",
               url, WIKI_LICENSE, "Rearranged as lecture notes with a summary table.")

    # TXT: ACID properties of transactions.
    secs, url, t = wiki_sections("ACID", wanted=[
        "Characteristics", "Atomicity", "Consistency", "Isolation", "Durability",
        "Examples", "Implementation", "Locking vs. multiversioning",
        "Distributed transactions"], max_chars=10000)
    write_txt(DATA_DIR / course / "acid_transactions.txt", "ACID Properties of Database Transactions", secs)
    add_source(course, "acid_transactions.txt", f"Wikipedia: {t}", url, WIKI_LICENSE,
               "Selected sections as plain text.")

    # CSV: SQL and relational database glossary.
    glossary_from_wikipedia(course, "sql_glossary.csv", [
        ("Relational database", "Relational database"),
        ("Primary key", "Primary key"),
        ("Foreign key", "Foreign key"),
        ("Candidate key", "Candidate key"),
        ("Unique key", "Unique key"),
        ("JOIN", "Join (SQL)"),
        ("SELECT", "Select (SQL)"),
        ("INSERT", "Insert (SQL)"),
        ("UPDATE", "Update (SQL)"),
        ("DELETE", "Delete (SQL)"),
        ("HAVING", "Having (SQL)"),
        ("ORDER BY", "Order by"),
        ("NULL", "Null (SQL)"),
        ("Database index", "Database index"),
        ("View", "View (SQL)"),
        ("Stored procedure", "Stored procedure"),
        ("Database trigger", "Database trigger"),
        ("Database transaction", "Database transaction"),
        ("Entity-relationship model", "Entity–relationship model"),
        ("Data definition language", "Data definition language"),
        ("Data manipulation language", "Data manipulation language"),
    ])


def write_sources_md():
    lines = [
        "# Data Sources and Licenses",
        "",
        f"All course materials were generated by `scripts/prepare_data.py` on {date.today().isoformat()}.",
        "The text comes from openly licensed sources and was trimmed to a few pages per file.",
        "",
        "- **Wikipedia** text is licensed under the Creative Commons Attribution-ShareAlike 4.0 "
        "License (CC BY-SA 4.0): https://creativecommons.org/licenses/by-sa/4.0/ . "
        "The links below point to the exact article revisions that were used. "
        "Changes made: selected sections only, math markup removed, converted to PDF/DOCX/TXT/CSV.",
        "- **Python documentation** text is Copyright (c) Python Software Foundation and licensed "
        "under the PSF License Version 2: https://docs.python.org/3/license.html . "
        "Changes made: converted from reStructuredText and trimmed.",
        "",
        "| Course | File | Source | URL | License | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for course, file_name, origin, url, license_name, note in SOURCES:
        lines.append(f"| {course} | {file_name} | {origin} | {url} | {license_name} | {note} |")
    (DATA_DIR / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_machine_learning()
    build_python()
    build_databases()
    write_sources_md()
    for f in sorted(DATA_DIR.rglob("*")):
        if f.is_file():
            print(f"{f.relative_to(PROJECT_ROOT)}  ({f.stat().st_size / 1024:.1f} KB)")
