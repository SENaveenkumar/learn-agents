"""Lesson 2 — RAG with a free local embedding model."""

from learn_agents.rag.ask import ask
from learn_agents.rag.loaders import PROJECT_DOCS_DIR, load_file
from learn_agents.rag.store import build_vector_store, retrieve

__all__ = ["PROJECT_DOCS_DIR", "ask", "build_vector_store", "load_file", "retrieve"]

