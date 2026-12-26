"""Load docs → chunk → embed → InMemoryVectorStore."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from learn_agents.rag.embeddings import get_embeddings
from learn_agents.rag.loaders import (
    PROJECT_DOCS_DIR,
    SAMPLE_DATA_DIR,
    load_documents_from_paths,
    resolve_doc_paths,
)

# Back-compat aliases used by older imports / CLI messaging.
DATA_DIR = SAMPLE_DATA_DIR
DOCS_DIR = PROJECT_DOCS_DIR


def load_documents(
    data_dir: Path | None = None,
    *,
    paths: list[str | Path] | None = None,
    include_samples: bool = True,
    include_project_docs: bool = True,
) -> list[Document]:
    """Load documents from explicit paths and/or default folders."""
    if data_dir is not None:
        # Legacy: treat as a single docs directory.
        extra = [data_dir]
        if paths:
            extra.extend(paths)
        paths = extra

    file_paths = resolve_doc_paths(
        paths,
        include_samples=include_samples,
        include_project_docs=include_project_docs,
    )
    return load_documents_from_paths(file_paths)


def build_vector_store(
    data_dir: Path | None = None,
    *,
    paths: list[str | Path] | None = None,
    include_samples: bool = True,
    include_project_docs: bool = True,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> tuple[InMemoryVectorStore, list[Path]]:
    """
    Index docs with the free MiniLM embedding model.

    Returns (store, indexed_file_paths) so the CLI can show what was loaded.
    """
    file_paths = resolve_doc_paths(
        ([data_dir] if data_dir is not None else []) + (paths or []),
        include_samples=include_samples,
        include_project_docs=include_project_docs,
    )
    documents = load_documents_from_paths(file_paths)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(chunks)
    return store, file_paths


def retrieve(
    store: InMemoryVectorStore,
    query: str,
    *,
    k: int = 3,
) -> list[Document]:
    return store.similarity_search(query, k=k)
