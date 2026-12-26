"""CLI: uv run learn-rag "What is RAG?" """

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from learn_agents.agent import build_model
from learn_agents.rag.ask import ask
from learn_agents.rag.loaders import PROJECT_DOCS_DIR, SAMPLE_DATA_DIR
from learn_agents.rag.store import build_vector_store, retrieve


def load_llm_settings() -> tuple[str, str, str, str | None]:
    load_dotenv()
    provider = (os.getenv("LLM_PROVIDER") or "google").strip().lower()

    if provider in {"google", "gemini", "ai_studio"}:
        api_key = (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("LLM_API_KEY")
        )
        default_model = "gemini-3.5-flash-lite"
        key_hint = "GOOGLE_API_KEY or GEMINI_API_KEY"
    else:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        default_model = "gpt-4o-mini"
        key_hint = "OPENAI_API_KEY"

    if not api_key:
        print(
            f"Missing API key for provider={provider}. Set {key_hint} in .env",
            file=sys.stderr,
        )
        sys.exit(1)

    model = os.getenv("LLM_MODEL", default_model)
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or None
    return provider, api_key, model, base_url


def _docs_from_env_and_args(args: argparse.Namespace) -> list[str]:
    paths: list[str] = list(args.docs or [])
    env_dir = os.getenv("RAG_DOCS_DIR")
    if env_dir:
        paths.append(env_dir)
    return paths


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Lesson 2 — RAG over sample + uploaded docs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Upload later: drop .md / .txt / .pdf into ./docs\n"
            "Or pass:  --docs path/to/file_or_folder\n"
            "Or set:   RAG_DOCS_DIR=path/to/folder"
        ),
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="What is RAG and which free embedding model do we use?",
        help="Question to answer from the docs",
    )
    parser.add_argument(
        "--docs",
        action="append",
        default=[],
        metavar="PATH",
        help="Extra file or folder to index (repeatable). Also reads ./docs",
    )
    parser.add_argument(
        "--no-samples",
        action="store_true",
        help="Skip built-in sample markdown under rag/data",
    )
    parser.add_argument(
        "--samples-only",
        action="store_true",
        help="Use only built-in samples (ignore ./docs and --docs)",
    )
    parser.add_argument("--k", type=int, default=3, help="Chunks to retrieve")
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Only show retrieved chunks (no LLM call)",
    )
    args = parser.parse_args()

    if args.samples_only:
        include_samples = True
        include_project_docs = False
        extra_paths: list[str] = []
    else:
        include_samples = not args.no_samples
        include_project_docs = True
        extra_paths = _docs_from_env_and_args(args)

    print("Embedding model: sentence-transformers/all-MiniLM-L6-v2 (local, free)")
    print(f"Upload folder: {PROJECT_DOCS_DIR}")
    if include_samples:
        print(f"Samples: {SAMPLE_DATA_DIR}")

    store, indexed = build_vector_store(
        paths=extra_paths or None,
        include_samples=include_samples,
        include_project_docs=include_project_docs and not args.samples_only,
    )
    print(f"Indexed {len(indexed)} file(s):")
    for path in indexed:
        try:
            rel = path.relative_to(Path.cwd())
        except ValueError:
            rel = path
        print(f"  - {rel}")

    print(f"Question: {args.question}")

    if args.retrieve_only:
        docs = retrieve(store, args.question, k=args.k)
        print("\n--- Retrieved ---")
        for i, doc in enumerate(docs, start=1):
            print(f"\n[{i}] {doc.metadata.get('source')}\n{doc.page_content}")
        return

    provider, api_key, model_name, base_url = load_llm_settings()
    llm = build_model(
        provider=provider,
        model=model_name,
        api_key=api_key,
        base_url=base_url,
    )
    print(f"Generator: {provider} / {model_name}")
    answer = ask(store, args.question, llm, k=args.k)
    print("\n====")
    print(answer)


if __name__ == "__main__":
    main()
