"""Load user-uploaded and sample docs (.md, .txt, .pdf)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

# Built-in lesson samples (always available).
SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "data"

# Drop your own files here later (project root / docs).
PROJECT_DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"--- page {i + 1} ---\n{text}")
    return "\n\n".join(pages)


def load_file(path: Path) -> list[Document]:
    """Load one file into Document(s). PDFs become one doc with page markers."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported type {suffix!r} for {path.name}. "
            f"Use: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )

    if suffix == ".pdf":
        content = _read_pdf(path)
    else:
        content = _read_text_file(path)

    if not content.strip():
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": path.name,
                "path": str(path),
                "suffix": suffix,
            },
        )
    ]


def _iter_files(root: Path) -> list[Path]:
    """Recursively find supported files under a directory."""
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            # Skip docs/README.md instructional file if present
            if path.name.lower() == "readme.md" and path.parent.name == "docs":
                continue
            files.append(path)
    return files


def resolve_doc_paths(
    paths: list[str | Path] | None = None,
    *,
    include_samples: bool = True,
    include_project_docs: bool = True,
) -> list[Path]:
    """
    Collect files to index.

    Priority sources:
    1. Explicit paths (files or folders) — from CLI --docs
    2. Project ./docs folder (for uploads) if it exists and has files
    3. Built-in sample data (lesson markdown)
    """
    collected: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        collected.append(resolved)

    if paths:
        for raw in paths:
            p = Path(raw).expanduser().resolve()
            if p.is_file():
                if p.suffix.lower() not in SUPPORTED_SUFFIXES:
                    raise ValueError(
                        f"Unsupported file type: {p}. "
                        f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
                    )
                add(p)
            elif p.is_dir():
                for f in _iter_files(p):
                    add(f)
            else:
                raise FileNotFoundError(f"Docs path not found: {p}")

    if include_project_docs and PROJECT_DOCS_DIR.is_dir():
        for f in _iter_files(PROJECT_DOCS_DIR):
            add(f)

    if include_samples and SAMPLE_DATA_DIR.is_dir():
        for f in _iter_files(SAMPLE_DATA_DIR):
            add(f)

    return collected


def load_documents_from_paths(paths: list[Path]) -> list[Document]:
    docs: list[Document] = []
    for path in paths:
        docs.extend(load_file(path))
    if not docs:
        raise FileNotFoundError(
            "No documents loaded. Drop .md / .txt / .pdf into ./docs "
            "or pass --docs PATH"
        )
    return docs
