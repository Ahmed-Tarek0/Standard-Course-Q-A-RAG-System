# Standard Course Q&A RAG System

## Live demo

https://standard-course-q-a-rag-system.streamlit.app/

No setup or API key is needed to use the demo.

![App screenshot](docs/app_screenshot.jpg)

## Overview

A Retrieval-Augmented Generation (RAG) system that answers student questions using only course materials,
and shows the sources for every answer.

- Three built-in courses: Machine Learning, Python Programming, Databases & SQL.
- Each course has PDF, DOCX, TXT and CSV files.
- Upload your own files: add up to 5 PDF, DOCX, TXT or CSV files (5 MB each, 300 chunks in total) and ask
  questions about them under the course "My files". Uploads are processed in memory for your session only and
  are never stored. Scanned PDFs (images of text) are not supported.
- Every answer cites its sources as [1], [2], ... with the file name, page or row, similarity score and a snippet.
- If the materials do not contain the answer, the app says "I could not find this in the course materials."

| Part | Choice |
|---|---|
| Text extraction | PyMuPDF (per page), python-docx (sections and tables), pandas (per row) |
| Chunking | Recursive character splitting, 800 characters, 150 overlap |
| Embeddings | `BAAI/bge-small-en-v1.5` (local, CPU) |
| Vector database | ChromaDB in `chroma_db/` for the courses, an in-memory matrix for uploads |
| Retriever | Cosine top-k (default 4), course filter, minimum similarity 0.60 |
| LLM | Google Gemini `gemini-3.5-flash-lite` (backup model `gemini-3.5-flash`) |

## How to use

1. Choose a course in the sidebar, or "All courses" to search the three built-in courses.
2. Type a question in the chat box.
3. Read the answer and open "Sources" under it to see the file, page or row, and the matching text.

Example questions that the course materials answer:

- What is a foreign key? (Databases & SQL)
- What does the range() function return? (Python Programming)
- What are the three broad categories of machine learning approaches? (Machine Learning)

A question that is not in the materials, such as "What is the default port number of a PostgreSQL server?",
gets the answer "I could not find this in the course materials."

To ask about your own files, add them with the uploader in the sidebar, pick "My files" in the course
selector, and then ask your questions.

## Architecture

```
Indexing (built-in courses, runs once or when data/ changes)
  data/<course>/*.pdf|docx|txt|csv
    -> loaders.py      text + metadata (course, file_name, file_type, page/row/section)
    -> cleaning.py     remove headers, footers and page numbers, fix hyphenation
    -> chunking.py     800 characters, 150 overlap
    -> embeddings.py   bge-small-en-v1.5, 384-d vectors
    -> vectorstore.py  ChromaDB (chroma_db/)

Uploads (per browser session)
  uploaded files -> same loaders, cleaning, chunking and embeddings
                 -> uploads.py (in-memory store, never written to disk)

Query (every question)
  question -> embed -> retriever.py (top-k, selected course, min score)
           -> rag.py (prompt with numbered passages [1]..[k])
           -> llm.py (Gemini, with retry)
           -> answer with [n] citations + sources
```

"All courses" searches the three built-in courses. "My files" searches only your uploads.

## Project structure

```
app.py                  Streamlit app
rag_pipeline.ipynb      Notebook: walkthrough and evaluation
src/
  config.py             Settings and limits
  loaders.py            PDF, DOCX, TXT and CSV loaders (from a path or from memory)
  cleaning.py           Text cleaning
  chunking.py           Recursive chunking with overlap
  embeddings.py         sentence-transformers wrapper
  vectorstore.py        ChromaDB wrapper
  uploads.py            In-memory store for uploaded files
  ingest.py             Builds the index (python -m src.ingest)
  retriever.py          Top-k search
  llm.py                Gemini, Ollama and Hugging Face providers
  rag.py                Prompt, generation and citations
  evaluation.py         Test questions and metrics
data/                   3 courses x 4 file types, plus SOURCES.md
scripts/prepare_data.py Rebuilds the course files
evaluation/             Evaluation results (CSV)
tests/                  pytest tests (the LLM is mocked)
docs/                   Screenshot
```

## Course materials

| Course | PDF | DOCX | TXT | CSV |
|---|---|---|---|---|
| Machine Learning | `ml_foundations.pdf` | `supervised_learning_lecture.docx` | `kmeans_clustering_notes.txt` | `ml_glossary.csv` |
| Python Programming | `python_language_overview.pdf` | `python_data_structures.docx` | `python_control_flow.txt` | `python_glossary.csv` |
| Databases & SQL | `sql_language_overview.pdf` | `database_normalization_notes.docx` | `acid_transactions.txt` | `sql_glossary.csv` |

The text comes from Wikipedia (CC BY-SA 4.0) and the Python documentation (PSF License v2). All sources are
listed in [data/SOURCES.md](data/SOURCES.md). The 12 files give 256 chunks.

## Evaluation results

16 test questions (`src/evaluation.py`): per course 4 answerable questions and 1 whose answer is not in the
materials, plus 1 off-topic question. Details are in the notebook and in `evaluation/`.

Retrieval (12 answerable questions, searching all courses):

| hit@1 | hit@3 | hit@4 | hit@5 | MRR |
|---|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Generation (top-k = 4, course filter on):

| Metric | Result |
|---|---|
| Answerable questions answered | 12 / 12 |
| Answers citing the expected file | 12 / 12 |
| Not-in-materials questions refused | 4 / 4 |
| Overall correct | 16 / 16 |
| Mean support score | 0.82 |

The support score is the share of answer words that also appear in the retrieved text. It is a rough check
that the answers stay close to the sources.

<details><summary>All 16 test questions</summary>

| Course | Question | Expected source | Result |
|---|---|---|---|
| Machine Learning | What is overfitting in machine learning? | supervised_learning_lecture.docx | answered, cited |
| Machine Learning | How does standard k-means assign points and update centroids? | kmeans_clustering_notes.txt | answered, cited |
| Machine Learning | What is a random forest? | ml_glossary.csv | answered, cited |
| Machine Learning | What are the three broad categories of ML approaches? | ml_foundations.pdf | answered, cited |
| Machine Learning | What is the default learning rate of the Adam optimizer? | not in materials | refused |
| Python | What does the range() function return? | python_control_flow.txt | answered, cited |
| Python | How can I use a list as a queue efficiently? | python_data_structures.docx | answered, cited |
| Python | What is a generator in Python? | python_glossary.csv | answered, cited |
| Python | Who created Python and when was Python 3.0 released? | python_language_overview.pdf | answered, cited |
| Python | How does the asyncio event loop schedule coroutines? | not in materials | refused |
| Databases & SQL | What does the isolation property of ACID guarantee? | acid_transactions.txt | answered, cited |
| Databases & SQL | What is the third normal form (3NF)? | database_normalization_notes.docx | answered, cited |
| Databases & SQL | What is a foreign key? | sql_glossary.csv | answered, cited |
| Databases & SQL | When did SQL become an ANSI and ISO standard? | sql_language_overview.pdf | answered, cited |
| Databases & SQL | What is the default port number of a PostgreSQL server? | not in materials | refused |
| Off-topic | Who won the FIFA World Cup in 2018? | not in materials | refused (below threshold) |

</details>

The test set has only 16 questions, so these scores show that the pipeline works on these materials, not
that it does well on a broad benchmark.

Limitations: the test set is small; on-topic questions that are not covered pass the similarity threshold, so
refusing them depends on the LLM; a long list can be split across two chunks. Possible improvements are hybrid
search (BM25 + vectors), reranking, structure-aware chunking and automatic citation checks.

## Run locally

Python 3.11 or 3.12. No GPU needed.

```bash
git clone https://github.com/Ahmed-Tarek0/Standard-Course-Q-A-RAG-System.git
cd Standard-Course-Q-A-RAG-System
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The app needs a Gemini API key (free at https://aistudio.google.com/apikey). It is read in this order:

1. `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`)
2. the environment variable `GEMINI_API_KEY`
3. a `.env` file (copy `.env.example`)

`.env` and `.streamlit/secrets.toml` are git-ignored. `LLM_PROVIDER` and `LLM_FALLBACKS` are read the same way.
The key is free to create. Without a key, the app tries a local model if one is installed, which is slower
and gives weaker answers.

```bash
streamlit run app.py
```

The first run downloads the embedding model and builds `chroma_db/`. After that the index is reused and only
rebuilt when the data or settings change.

Other commands:

```bash
pytest tests                       # tests (no API key needed, the LLM is mocked)
python -m src.ingest --rebuild     # rebuild the index
python -m src.evaluation           # run the evaluation
python -m nbconvert --to notebook --execute --inplace rag_pipeline.ipynb
python scripts/prepare_data.py     # rebuild the course files (optional)
```

On Windows, set `PYTHONUTF8=1` if your terminal does not use UTF-8.

Docker is also possible:

```bash
docker build -t course-rag .
docker run -p 8501:8501 -e GEMINI_API_KEY=your-key course-rag
```

## Deploy on Streamlit Cloud

1. Push the repo to GitHub. `chroma_db/` is not committed; the app builds it on the first run.
2. On https://share.streamlit.io click Create app, pick the repo, branch `main` and file `app.py`.
   Choose Python 3.12 under Advanced settings.
3. Under Advanced settings > Secrets add:

   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   LLM_FALLBACKS = ""
   ```

4. Deploy. The first start takes a few minutes.

## License

Code: MIT (see `LICENSE`). Course materials: CC BY-SA 4.0 (Wikipedia) and PSF License v2 (Python docs),
see `data/SOURCES.md`.
