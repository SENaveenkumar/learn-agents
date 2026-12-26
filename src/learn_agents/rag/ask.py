"""Retrieve relevant chunks, then ask Gemini to answer from that context."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from learn_agents.rag.store import retrieve

RAG_PROMPT = """Answer the question using ONLY the context below.
If the context does not contain the answer, say you don't know from the docs.

Context:
{context}

Question: {question}
"""


def format_context(docs: list[Document]) -> str:
    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[{i}] ({source})\n{doc.page_content}")
    return "\n\n".join(parts)


def ask(
    store: InMemoryVectorStore,
    question: str,
    llm: Any,
    *,
    k: int = 3,
    verbose: bool = True,
) -> str:
    """Classic RAG: retrieve → stuff context into prompt → generate."""
    docs = retrieve(store, question, k=k)
    if verbose:
        print("\n--- Retrieved ---")
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "?")
            preview = doc.page_content.replace("\n", " ")[:120]
            print(f"{i}. [{source}] {preview}...")

    prompt = RAG_PROMPT.format(context=format_context(docs), question=question)
    response = llm.invoke(prompt)
    content = response.content
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
        return "".join(text_parts).strip()
    return str(content).strip()
