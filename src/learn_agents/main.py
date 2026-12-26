"""CLI for the LangChain ReAct agent: uv run learn-agents "your question"."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from learn_agents.agent import build_agent, build_model, run_agent


def load_settings() -> tuple[str, str, str, str | None]:
    # Prefer project-root .env even if cwd differs
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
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

    if not api_key or not str(api_key).strip():
        print(
            f"Missing API key for provider={provider}. Set {key_hint} in .env — see .env.example",
            file=sys.stderr,
        )
        sys.exit(1)

    model = os.getenv("LLM_MODEL", default_model)
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or None
    return provider, api_key.strip(), model, base_url


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gemini + LangChain agent (todos, mock weather, calculator)",
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="One-shot question (omit with --chat for interactive mode)",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Interactive multi-turn chat (keeps conversation context)",
    )
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    provider, api_key, model_name, base_url = load_settings()
    model = build_model(
        provider=provider,
        model=model_name,
        api_key=api_key,
        base_url=base_url,
    )
    agent = build_agent(model)

    print(f"Provider: {provider}")
    print(f"Model: {model_name}")

    if args.chat:
        print("Chat mode — type a message (or 'exit' / 'quit'). Same SQLite todos as MCP.\n")
        history: list = []
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                break
            answer, history = run_agent(
                agent,
                question,
                max_steps=args.max_steps,
                prior_messages=history,
            )
            print(f"\nAssistant: {answer}\n")
        return

    question = args.question or (
        "What is (12 + 8) * 2, and what is the weather in Mumbai?"
    )
    print(f"Question: {question}")
    answer, _ = run_agent(agent, question, max_steps=args.max_steps)
    print("\n====")
    print(answer)


if __name__ == "__main__":
    main()
