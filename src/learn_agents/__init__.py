"""Learn Agents — ReAct, MCP, and RAG tutorials."""

__all__ = ["main"]


def __getattr__(name: str):
    if name == "main":
        from learn_agents.main import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
