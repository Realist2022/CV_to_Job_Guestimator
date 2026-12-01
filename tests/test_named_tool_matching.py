"""Deterministic backstop for long requirements whose tools the CV names."""

from src.services.agents import _cv_names_required_tools, _named_terms

CV = (
    "Skills: Python, FastAPI, vLLM, Ollama, Docker, Kubernetes, "
    "RAG Pipelines, Hybrid Search (Vector + BM25)."
)


def test_choice_needs_one_named_tool():
    assert _cv_names_required_tools(
        CV, "serve models in production with vLLM or Ollama, behind FastAPI services"
    )


def test_and_needs_every_named_tool():
    assert _cv_names_required_tools(CV, "Docker and Kubernetes")
    assert not _cv_names_required_tools(CV, "PyTorch and Hugging Face Transformers")


def test_tools_missing_from_cv_stay_missing():
    assert not _cv_names_required_tools(CV, "vector databases (Qdrant, Pinecone or similar)")
    assert not _cv_names_required_tools(
        CV, "build agent workflows with LangChain, LangGraph or CrewAI"
    )


def test_generic_words_are_not_tools():
    assert _named_terms("A portfolio of shipped AI projects") == []
    assert not _cv_names_required_tools("AI engineer", "A portfolio of shipped AI projects")
    assert _named_terms("prompt and context engineering") == []


def test_java_is_not_javascript():
    assert not _cv_names_required_tools("JavaScript, TypeScript", "Java")
