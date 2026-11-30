"""
Evaluation.

Retrieval: hit rate @ k (is the expected file in the top-k, searching all
courses) and MRR. Generation: answerable questions should be answered and cite
the expected file, the others should be refused. The support score (share of
answer words found in the retrieved text) is a rough groundedness check.

    python -m src.evaluation
"""

import re
import time

import pandas as pd

from src.config import TOP_K

# expected_files = None means the answer is not in the course materials.
EVAL_QUESTIONS = [
    # Machine Learning
    {"course": "machine_learning", "question": "What is overfitting in machine learning?",
     "expected_files": ["supervised_learning_lecture.docx", "ml_foundations.pdf"]},
    {"course": "machine_learning",
     "question": "How does the standard k-means algorithm assign points and update the centroids?",
     "expected_files": ["kmeans_clustering_notes.txt"]},
    {"course": "machine_learning", "question": "What is a random forest?",
     "expected_files": ["ml_glossary.csv"]},
    {"course": "machine_learning",
     "question": "What are the three broad categories of machine learning approaches?",
     "expected_files": ["ml_foundations.pdf"]},
    {"course": "machine_learning",
     "question": "What is the default learning rate of the Adam optimizer?",
     "expected_files": None},
    # Python Programming
    {"course": "python_programming", "question": "What does the range() function return?",
     "expected_files": ["python_control_flow.txt"]},
    {"course": "python_programming", "question": "How can I use a list as a queue efficiently?",
     "expected_files": ["python_data_structures.docx"]},
    {"course": "python_programming", "question": "What is a generator in Python?",
     "expected_files": ["python_glossary.csv"]},
    {"course": "python_programming",
     "question": "Who created Python and when was Python 3.0 released?",
     "expected_files": ["python_language_overview.pdf"]},
    {"course": "python_programming",
     "question": "How does the asyncio event loop schedule coroutines?",
     "expected_files": None},
    # Databases & SQL
    {"course": "databases_sql",
     "question": "What does the isolation property of ACID transactions guarantee?",
     "expected_files": ["acid_transactions.txt"]},
    {"course": "databases_sql", "question": "What is the third normal form (3NF)?",
     "expected_files": ["database_normalization_notes.docx"]},
    {"course": "databases_sql", "question": "What is a foreign key?",
     "expected_files": ["sql_glossary.csv"]},
    {"course": "databases_sql",
     "question": "When did SQL become an ANSI and ISO standard?",
     "expected_files": ["sql_language_overview.pdf"]},
    {"course": "databases_sql",
     "question": "What is the default port number of a PostgreSQL server?",
     "expected_files": None},
    # Off-topic
    {"course": None, "question": "Who won the FIFA World Cup in 2018?", "expected_files": None},
]

STOPWORDS = set("""a an the and or of to in on for is are was were be been by with as at from that
this these those it its into than then which who whom what when where why how can could do does
did not no yes also such their there they them he she his her we you your our i if so but about
over more most other some any each all both only very may might will would should has have had""".split())


def evaluate_retrieval(retriever, ks=(1, 3, 4, 5), questions=EVAL_QUESTIONS) -> pd.DataFrame:
    """One row per question with the rank of the first chunk from an expected file."""
    rows = []
    max_k = max(ks)
    for q in questions:
        hits = retriever.retrieve(q["question"], k=max_k, course=None, min_score=0.0)
        files = [h["metadata"]["file_name"] for h in hits]
        rank = None
        if q["expected_files"]:
            for i, f in enumerate(files, start=1):
                if f in q["expected_files"]:
                    rank = i
                    break
        row = {"course": q["course"] or "off-topic", "question": q["question"],
               "answerable": q["expected_files"] is not None,
               "expected": ", ".join(q["expected_files"] or ["(not in materials)"]),
               "top1_file": files[0] if files else "", "top1_score": hits[0]["score"] if hits else 0.0,
               "rank": rank}
        for k in ks:
            row[f"hit@{k}"] = bool(rank is not None and rank <= k)
        rows.append(row)
    return pd.DataFrame(rows)


def retrieval_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Hit rate @ k and MRR over the answerable questions."""
    answerable = df[df["answerable"]]
    summary = {c: answerable[c].mean() for c in df.columns if c.startswith("hit@")}
    summary["MRR"] = answerable["rank"].apply(lambda r: 1.0 / r if r else 0.0).mean()
    return pd.DataFrame([summary]).round(3)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_\-]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 2}


def support_score(answer: str, sources: list[dict]) -> float:
    """Share of the answer's content words that also occur in the retrieved context."""
    answer_words = _content_words(re.sub(r"\[\d+\]", " ", answer))
    if not answer_words:
        return 1.0
    context_words = _content_words(" ".join(s["text"] for s in sources))
    return len(answer_words & context_words) / len(answer_words)


def evaluate_generation(pipeline, k: int = TOP_K, delay: float = 4.0,
                        questions=EVAL_QUESTIONS, use_course_filter: bool = True) -> pd.DataFrame:
    """Run every question end to end, waiting `delay` seconds between API calls."""
    rows = []
    for i, q in enumerate(questions):
        if i > 0:
            time.sleep(delay)
        course = q["course"] if use_course_filter else None
        result = pipeline.answer(q["question"], k=k, course=course)
        answerable = q["expected_files"] is not None
        refused = not result.found
        cited_files = {result.sources[n - 1]["metadata"]["file_name"] for n in result.cited}
        if answerable:
            correct_behaviour = (not refused) and bool(result.cited)
            cites_expected = bool(cited_files & set(q["expected_files"]))
        else:
            correct_behaviour = refused
            cites_expected = None
        rows.append({
            "course": q["course"] or "off-topic", "question": q["question"],
            "answerable": answerable, "refused": refused,
            "correct_behaviour": correct_behaviour, "cites_expected_file": cites_expected,
            "n_citations": len(result.cited),
            "support": round(support_score(result.answer, result.sources), 2) if result.sources else None,
            "provider": result.provider, "error": result.error, "answer": result.answer,
        })
    return pd.DataFrame(rows)


def generation_summary(df: pd.DataFrame) -> pd.DataFrame:
    ans, unans = df[df["answerable"]], df[~df["answerable"]]
    return pd.DataFrame([{
        "answered (answerable)": f"{(~ans['refused']).sum()}/{len(ans)}",
        "cites expected file": f"{ans['cites_expected_file'].sum()}/{len(ans)}",
        "refused (not in materials)": f"{unans['refused'].sum()}/{len(unans)}",
        "overall correct behaviour": f"{df['correct_behaviour'].sum()}/{len(df)}",
        "mean support (answered)": round(ans.loc[~ans["refused"], "support"].mean(), 2),
        "LLM errors": int(df["error"].notna().sum()),
    }])


if __name__ == "__main__":
    from src.embeddings import Embedder
    from src.rag import RAGPipeline
    from src.retriever import Retriever
    from src.vectorstore import VectorStore

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    retriever = Retriever(VectorStore(), Embedder())
    ret = evaluate_retrieval(retriever)
    print(ret[["course", "question", "expected", "top1_file", "top1_score", "rank"]])
    print(retrieval_summary(ret))
    gen = evaluate_generation(RAGPipeline(retriever))
    print(gen[["course", "question", "refused", "correct_behaviour", "cites_expected_file",
               "support", "provider"]])
    print(generation_summary(gen).T)
    for _, r in gen.iterrows():
        print(f"\nQ: {r['question']}\nA: {r['answer']}")
