"""
RAG pipeline: retrieve, build the prompt, generate.

The LLM only sees the retrieved chunks, must cite them as [1], [2], ... and
must say it could not find the answer when the chunks do not contain it.
"""

import re
from dataclasses import dataclass, field

from src import config
from src.config import NOT_FOUND_MESSAGE, TOP_K, course_name
from src.llm import LLMError, LLMRouter
from src.retriever import Retriever

SYSTEM_PROMPT = f"""You are a helpful teaching assistant for university courses.
Answer the student's question using ONLY the numbered context passages taken from the course materials.

Rules:
1. Use only information that is stated in the context passages. Do NOT use outside knowledge, even if you know the answer.
2. After every sentence that uses a passage, cite it with its number in square brackets, for example [1] or [2][3].
3. If the context does not contain the answer, reply with exactly this sentence and nothing else: "{NOT_FOUND_MESSAGE}"
4. If the context only answers part of the question, answer that part and say that the rest is not covered in the course materials.
5. Write clear, concise English (at most about 150 words). Use short bullet points when listing several items."""


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list = field(default_factory=list)   # retrieved chunks, numbered from 1
    cited: list = field(default_factory=list)     # source numbers cited in the answer
    provider: str | None = None
    found: bool = True                            # False if nothing relevant was found
    error: str | None = None
    error_kind: str | None = None                 # "no_key", "quota" or "unavailable"


def format_location(meta: dict) -> str:
    """'page 2', 'row 14' or the DOCX section name."""
    if "page" in meta:
        return f"page {meta['page']}"
    if "row" in meta:
        return f"row {meta['row']}"
    if "section" in meta:
        return f"section '{meta['section']}'"
    return "whole file"


def format_source_label(meta: dict) -> str:
    course = course_name(meta.get("course"))
    return f"{course} / {meta.get('file_name')} ({format_location(meta)})"


def build_prompt(question: str, sources: list[dict]) -> str:
    """Build the user prompt from the numbered passages and the question."""
    blocks = []
    for i, src in enumerate(sources, start=1):
        blocks.append(f"[{i}] Source: {format_source_label(src['metadata'])}\n{src['text']}")
    context = "\n\n---\n\n".join(blocks)
    return (f"Context passages from the course materials:\n\n{context}\n\n"
            f"---\n\nStudent question: {question}\n\n"
            f"Answer (only from the context, with [n] citations):")


def extract_citations(answer: str, n_sources: int) -> list[int]:
    """Return the valid [n] source numbers used in the answer."""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in numbers if 1 <= n <= n_sources)


def friendly_error(kind: str) -> str:
    """Message shown to the user when the LLM cannot answer (never a stack trace)."""
    if kind == "no_key":
        if config.running_on_streamlit_cloud():
            return config.NOT_CONFIGURED_MESSAGE
        return ("No language model is configured. Set GEMINI_API_KEY (see the README) "
                "or start a local model.")
    if kind == "quota":
        return config.QUOTA_MESSAGE
    return config.UNAVAILABLE_MESSAGE


def is_not_found(answer: str) -> bool:
    return "could not find this in the course materials" in answer.lower()


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLMRouter | None = None):
        self.retriever = retriever
        self.llm = llm or LLMRouter()

    def answer(self, question: str, k: int = TOP_K, course: str | None = None) -> RAGAnswer:
        question = (question or "").strip()
        if not question:
            return RAGAnswer(question, "Please type a question first.", found=False,
                             error="empty question")

        sources = self.retriever.retrieve(question, k=k, course=course)
        if not sources:
            # Nothing relevant, so skip the LLM call.
            return RAGAnswer(question, NOT_FOUND_MESSAGE, found=False)

        prompt = build_prompt(question, sources)

        try:
            text = self.llm.generate(prompt, SYSTEM_PROMPT)
        except LLMError as error:
            return RAGAnswer(question, friendly_error(error.kind), sources=sources, found=True,
                             error=str(error), error_kind=error.kind)

        not_found = is_not_found(text)
        return RAGAnswer(question, text, sources=sources,
                         cited=[] if not_found else extract_citations(text, len(sources)),
                         provider=self.llm.last_provider, found=not not_found)
