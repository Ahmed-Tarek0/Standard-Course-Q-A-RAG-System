"""Tests for uploaded files (no Streamlit, no LLM).

    pytest tests
"""

import pandas as pd
import pymupdf
import pytest

from conftest import ROOT
from src import config
from src.embeddings import Embedder
from src.evaluation import evaluate_retrieval
from src.rag import RAGPipeline
from src.retriever import Retriever
from src.uploads import InMemoryStore, process_uploads
from src.vectorstore import VectorStore


class FakeUpload:
    """Looks like a Streamlit UploadedFile."""

    def __init__(self, name, data):
        self.name = name
        self.data = data

    def getvalue(self):
        return self.data


class CountingEmbedder:
    """Wraps the real embedder and counts how many texts are embedded."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.model_name = embedder.model_name
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return self.embedder.embed_documents(texts)

    def embed_query(self, query):
        return self.embedder.embed_query(query)


@pytest.fixture(scope="module")
def embedder():
    return Embedder(config.EMBEDDING_MODEL)


def make_pdf(text=None, password=None):
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    else:
        page.draw_rect(pymupdf.Rect(50, 50, 300, 300), fill=(0.5, 0.5, 0.5))  # an "image", no text
    if password:
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    return doc.tobytes()


def test_txt_and_csv_upload_answer_with_source(embedder, mock_llm):
    store = InMemoryStore()
    files = [FakeUpload("garden.txt", b"Tomatoes need six hours of sun a day and regular watering."),
             FakeUpload("tools.csv", b"tool,use\nTrowel,Digging small holes for planting seedlings.\n")]
    assert process_uploads(files, store, embedder) == []
    assert store.stats()["total_files"] == 2

    pipeline = RAGPipeline(Retriever(store, embedder))
    result = pipeline.answer("What is a trowel used for?", course=config.UPLOAD_COURSE)
    assert result.found and result.cited == [1]
    top = result.sources[0]["metadata"]
    assert top["file_name"] == "tools.csv" and top["row"] == 1 and top["course"] == config.UPLOAD_COURSE


def test_same_file_is_embedded_only_once(embedder):
    store, counting = InMemoryStore(), CountingEmbedder(embedder)
    file = FakeUpload("a.txt", b"Some text about rivers and lakes.")
    process_uploads([file], store, counting)
    first = counting.embedded
    process_uploads([file], store, counting)
    process_uploads([FakeUpload("copy_of_a.txt", file.data)], store, counting)
    assert counting.embedded == first and store.stats()["total_files"] == 1


def test_file_count_limit(embedder):
    store = InMemoryStore()
    files = [FakeUpload(f"f{i}.txt", f"File number {i} has a few words of text.".encode()) for i in range(7)]
    messages = process_uploads(files, store, embedder)
    assert store.stats()["total_files"] == config.MAX_UPLOAD_FILES
    assert len(messages) == 2 and all("at most" in m for m in messages)


def test_file_size_limit(embedder):
    store = InMemoryStore()
    big = FakeUpload("big.txt", b"word " * (config.MAX_UPLOAD_MB * 1024 * 1024 // 5 + 10))
    messages = process_uploads([big], store, embedder)
    assert store.count() == 0 and f"larger than {config.MAX_UPLOAD_MB} MB" in messages[0]


def test_chunk_limit(embedder, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_CHUNKS", 3)
    store = InMemoryStore()
    rows = "term,definition\n" + "".join(f"t{i},definition number {i}\n" for i in range(5))
    messages = process_uploads([FakeUpload("terms.csv", rows.encode())], store, embedder)
    assert store.count() == 0 and "limit of 3 chunks" in messages[0]


@pytest.mark.parametrize("name, data, expected", [
    ("empty.txt", b"", "empty"),
    ("blank.txt", b"   \n\n  ", "empty"),
    ("broken.pdf", b"%PDF-1.4 this is not really a pdf", "could not be read"),
    ("broken.docx", b"not a zip file", "could not be read"),
    ("table.xlsx", b"whatever", "unsupported file type"),
])
def test_bad_files_give_a_message(embedder, name, data, expected):
    store = InMemoryStore()
    messages = process_uploads([FakeUpload(name, data)], store, embedder)
    assert store.count() == 0 and expected in messages[0]


def test_scanned_pdf_without_text(embedder):
    messages = process_uploads([FakeUpload("scan.pdf", make_pdf())], InMemoryStore(), embedder)
    assert "no text found" in messages[0] and "Scanned PDFs" in messages[0]


def test_password_protected_pdf(embedder):
    data = make_pdf("Secret notes", password="1234")
    messages = process_uploads([FakeUpload("locked.pdf", data)], InMemoryStore(), embedder)
    assert "password protected" in messages[0]


def test_pdf_upload_has_page_numbers(embedder):
    store = InMemoryStore()
    process_uploads([FakeUpload("lecture.pdf", make_pdf("Mitochondria produce energy for the cell."))],
                    store, embedder)
    assert store.metadatas[0]["page"] == 1 and store.metadatas[0]["file_type"] == "pdf"


def test_uploads_do_not_touch_the_course_index(embedder):
    course_store = VectorStore()
    before = course_store.count()
    process_uploads([FakeUpload("x.txt", b"Some uploaded text about volcanoes.")], InMemoryStore(), embedder)
    assert course_store.count() == before


def test_builtin_retrieval_results_unchanged(embedder):
    """The built-in courses must give the same retrieval results as the saved evaluation."""
    saved = pd.read_csv(ROOT / "evaluation" / "retrieval_results.csv")
    current = evaluate_retrieval(Retriever(VectorStore(), embedder))
    assert list(current["top1_file"]) == list(saved["top1_file"])
    assert list(current["rank"].fillna(0)) == list(saved["rank"].fillna(0))
    assert (current["top1_score"] - saved["top1_score"]).abs().max() < 1e-3
