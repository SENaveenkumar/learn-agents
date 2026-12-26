"""Todo List MCP server (FastMCP) — SQLite-backed tools over stdio."""

from __future__ import annotations

from fastmcp import FastMCP

from learn_agents.todo import service

mcp = FastMCP(
    name="todo",
    instructions=(
        "Todo list tools backed by a local SQLite database. "
        "Always call these tools for task changes — never invent task results."
    ),
)


@mcp.tool
def add_todo(title: str, description: str = "") -> str:
    """Add a new todo. Default status is pending. Returns the created task with id."""
    try:
        return service.to_json(service.add_todo(title, description))
    except service.TodoError as exc:
        return service.format_error(exc)


@mcp.tool
def list_todos(status: str = "all") -> str:
    """
    List todos. status: 'pending', 'completed', or 'all' (default).
    """
    try:
        items = service.list_todos(status)  # type: ignore[arg-type]
        return service.to_json({"count": len(items), "todos": items})
    except service.TodoError as exc:
        return service.format_error(exc)


@mcp.tool
def get_todo(todo_id: str) -> str:
    """Retrieve one todo by its id."""
    try:
        return service.to_json(service.get_todo(todo_id))
    except service.TodoError as exc:
        return service.format_error(exc)


@mcp.tool
def complete_todo(todo_id: str) -> str:
    """Mark a todo as completed by id."""
    try:
        return service.to_json(service.complete_todo(todo_id))
    except service.TodoError as exc:
        return service.format_error(exc)


@mcp.tool
def delete_todo(todo_id: str) -> str:
    """Delete a todo by id."""
    try:
        return service.to_json(service.delete_todo(todo_id))
    except service.TodoError as exc:
        return service.format_error(exc)


@mcp.tool
def update_todo(
    todo_id: str,
    title: str | None = None,
    description: str | None = None,
) -> str:
    """Update a todo's title and/or description by id."""
    try:
        return service.to_json(
            service.update_todo(todo_id, title=title, description=description)
        )
    except service.TodoError as exc:
        return service.format_error(exc)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
