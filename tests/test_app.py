"""Streamlit app tests with a mocked LLM.

    pytest tests
"""

from streamlit.testing.v1 import AppTest

from conftest import ROOT
from src import config
from src.llm import LLMError, LLMRouter

APP = str(ROOT / "app.py")

TXT_FILE = ("plant_notes.txt", b"Photosynthesis Notes\n====================\n\n"
            b"Photosynthesis is the process plants use to turn light, water and carbon dioxide "
            b"into glucose and oxygen. It takes place in the chloroplasts of the leaf cells.\n",
            "text/plain")
CSV_FILE = ("plant_terms.csv", b"term,definition\n"
            b"Chlorophyll,The green pigment in chloroplasts that absorbs light for photosynthesis.\n"
            b"Stomata,Small pores on the leaf surface that let carbon dioxide in and oxygen out.\n",
            "text/csv")


def run_app():
    return AppTest.from_file(APP, default_timeout=300).run()


def ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at.chat_message[1]


def sources_text(at):
    return " ".join(m.value for e in at.expander if e.label.startswith("Sources") for m in e.markdown)


def test_builtin_course_answer_with_sources(fresh_app, mock_llm):
    at = run_app()
    assert not at.exception, at.exception
    assert at.title[0].value.endswith("Course Q&A Assistant")
    assert at.selectbox[0].options == ["All courses", "Machine Learning", "Python Programming",
                                       "Databases & SQL"]
    assert at.slider[0].value == 4
    assert len(at.file_uploader) == 1

    reply = ask(at, "What is a primary key?")
    assert "mock answer" in reply.markdown[0].value
    assert "sql_glossary.csv" in sources_text(at)
    assert len(mock_llm) == 1


def test_out_of_scope_question_is_refused_without_llm(fresh_app, mock_llm):
    at = run_app()
    at.selectbox[0].select("Python Programming").run()
    reply = ask(at, "Who won the football World Cup in 2018?")
    assert config.NOT_FOUND_MESSAGE in reply.markdown[0].value
    assert mock_llm == []


def test_upload_txt_and_csv_and_ask(fresh_app, mock_llm):
    at = run_app()
    at.file_uploader[0].set_value([TXT_FILE, CSV_FILE]).run()
    assert not at.exception, at.exception
    assert not at.warning, [w.value for w in at.warning]
    assert config.UPLOAD_COURSE_NAME in at.selectbox[0].options

    upload_store = at.session_state["upload_store"]
    assert upload_store.stats()["total_files"] == 2

    at.selectbox[0].select(config.UPLOAD_COURSE_NAME).run()
    reply = ask(at, "What is chlorophyll?")
    assert "mock answer" in reply.markdown[0].value
    sources = sources_text(at)
    assert "plant_terms.csv" in sources and "row 1" in sources and "My files" in sources
    assert "My files / plant_terms.csv (row 1)" in mock_llm[0]


def test_all_courses_does_not_search_uploads(fresh_app, mock_llm):
    at = run_app()
    at.file_uploader[0].set_value([CSV_FILE]).run()
    reply = ask(at, "What is chlorophyll?")
    # "All courses" means the three built-in courses only.
    assert "plant_terms.csv" not in sources_text(at)
    assert reply is not None


def test_remove_my_files(fresh_app, mock_llm):
    at = run_app()
    at.file_uploader[0].set_value([TXT_FILE]).run()
    assert at.session_state["upload_store"].count() > 0

    remove = [b for b in at.button if b.label == "Remove my files"]
    assert remove
    remove[0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["upload_store"].count() == 0
    assert config.UPLOAD_COURSE_NAME not in at.selectbox[0].options
    assert not [b for b in at.button if b.label == "Remove my files"]


def test_upload_limit_message(fresh_app, mock_llm):
    at = run_app()
    files = [(f"note_{i}.txt", f"Note number {i} about topic {i} in some detail.".encode(), "text/plain")
             for i in range(config.MAX_UPLOAD_FILES + 1)]
    at.file_uploader[0].set_value(files).run()
    assert not at.exception, at.exception
    assert at.session_state["upload_store"].stats()["total_files"] == config.MAX_UPLOAD_FILES
    assert any(f"at most {config.MAX_UPLOAD_FILES} files" in w.value for w in at.warning)


def test_missing_key_on_cloud_shows_friendly_message(fresh_app, no_api_key, monkeypatch):
    monkeypatch.setattr(config, "running_on_streamlit_cloud", lambda: True)
    at = run_app()
    assert not at.exception, at.exception
    sidebar_text = " ".join(e.value for e in at.sidebar.error)
    assert config.NOT_CONFIGURED_MESSAGE in sidebar_text
    assert "Ollama" not in sidebar_text

    reply = ask(at, "What is a primary key?")
    assert reply.warning[0].value == config.NOT_CONFIGURED_MESSAGE


def test_quota_error_shows_friendly_message(fresh_app, monkeypatch):
    def quota_error(self, prompt, system):
        raise LLMError("daily limit", kind="quota")

    monkeypatch.setattr(LLMRouter, "generate", quota_error)
    at = run_app()
    reply = ask(at, "What is a primary key?")
    assert reply.warning[0].value == config.QUOTA_MESSAGE
    # The retrieved passages are still shown.
    assert "sql_glossary.csv" in sources_text(at)
