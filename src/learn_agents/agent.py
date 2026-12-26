"""ReAct agent via LangChain create_agent (LangGraph under the hood).

Industry path: the model uses native tool_calls (not Thought:/Action: text parsing).
create_agent loops: LLM → tools → LLM … until there are no more tool_calls.
"""

from __future__ import annotations

import json
from typing import Any

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from learn_agents.tools import TOOLS

SYSTEM_PROMPT = """You are a helpful ReAct-style assistant.
Use tools when they help answer the question.

Weather: call get_weather (mock city data). Do not invent weather beyond the tool result.
Calculator: call calculator for math.

Todos (SQLite via tools — never invent tasks or ids):
- add_todo, list_todos, get_todo, complete_todo, update_todo, delete_todo
- When the user names a task without an id, call list_todos first, match by title, then act with that id.
- If several todos could match, ask which one (list titles/ids) — do NOT complete, update, or delete until clear.
- Pronouns like "that task" / "it" refer to the most recent single todo in this conversation; if unclear, ask.
- Only report success after a tool Observation confirms it. On tool Error, tell the user the error.

Do not invent tool results — call the tools instead.
After you have enough information, give a clear final answer to the user.
"""

ChatModel = ChatGoogleGenerativeAI | ChatOpenAI


def build_model(
    *,
    provider: str,
    model: str,
    api_key: str,
    base_url: str | None = None,
) -> ChatModel:
    """Build a chat model. Default provider is Google AI Studio (Gemini)."""
    if provider in {"google", "gemini", "ai_studio"}:
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0,
        )

    if provider in {"openai", "groq", "ollama"}:
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": api_key,
            "temperature": 0,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. Use google, openai, groq, or ollama."
    )


def build_agent(model: ChatModel):
    """Latest LangChain harness — replaces deprecated langgraph create_react_agent."""
    return create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
    )


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def _print_message(message: BaseMessage, step: int) -> None:
    if isinstance(message, HumanMessage):
        return

    if isinstance(message, AIMessage):
        if message.tool_calls:
            print(f"\n--- Step {step} (Action) ---")
            thought = _message_text(message.content).strip()
            if thought:
                print(f"Thought: {thought}")
            for call in message.tool_calls:
                print(f"Action: {call['name']}")
                print(f"Action Input: {json.dumps(call.get('args', {}))}")
        else:
            text = _message_text(message.content).strip()
            if text:
                print(f"\n--- Step {step} (Final) ---")
                print(f"Final Answer: {text}")
        return

    if isinstance(message, ToolMessage):
        print(f"Observation: {message.content}")


def run_agent(
    agent: Any,
    question: str,
    *,
    verbose: bool = True,
    max_steps: int = 8,
    prior_messages: list[Any] | None = None,
) -> tuple[str, list[Any]]:
    """
    Run one user turn. Returns (final_answer, full_messages) so chat can keep context.

    prior_messages: previous LangChain messages from earlier turns (optional).
    """
    # Each model↔tools hop costs graph steps; give headroom for max_steps tool rounds.
    config = {"recursion_limit": max(max_steps * 2 + 2, 10)}

    messages_in: list[Any] = list(prior_messages or [])
    messages_in.append({"role": "user", "content": question})

    final_text = ""
    seen = 0
    step = 0
    all_messages: list[Any] = []

    for chunk in agent.stream(
        {"messages": messages_in},
        stream_mode="values",
        config=config,
    ):
        messages = chunk.get("messages", [])
        all_messages = messages
        for message in messages[seen:]:
            if isinstance(message, AIMessage) and message.tool_calls:
                step += 1
            elif isinstance(message, AIMessage) and _message_text(message.content).strip():
                if not message.tool_calls:
                    step += 1
                    final_text = _message_text(message.content).strip()
            if verbose:
                _print_message(message, step)
        seen = len(messages)

    return final_text or "No final answer produced.", all_messages
