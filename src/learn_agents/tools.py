"""Tools for the LangChain ReAct agent (Action → Observation).

- calculator: local
- get_weather: original hardcoded mock (preserved)
- todo_*: shared SQLite service (same logic as Todo FastMCP server)
"""

from __future__ import annotations

import ast
import operator

from langchain.tools import tool

from learn_agents.todo import service

# Safe arithmetic only — no eval() of arbitrary code.
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Only numbers and + - * / ** are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression with + - * / **. Example: '(12 + 8) * 2'."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_eval_node(tree))
    except Exception as exc:  # noqa: BLE001 - return as observation for the agent
        return f"Error: {exc}"


# --- Original hardcoded weather (preserved; independent of Todo MCP) ---

_FAKE_WEATHER: dict[str, str] = {
    "mumbai": "31°C, humidity 70%, partly cloudy",
    "delhi": "28°C, humidity 45%, clear skies",
    "bangalore": "24°C, humidity 65%, light rain",
    "chennai": "33°C, humidity 80%, humid",
    "london": "12°C, humidity 78%, overcast",
    "new york": "18°C, humidity 55%, sunny",
}


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city (mock data). Known: Mumbai, Delhi, Bangalore, etc."""
    key = city.strip().lower()
    if key in _FAKE_WEATHER:
        return _FAKE_WEATHER[key]
    known = ", ".join(sorted(_FAKE_WEATHER))
    return f"Unknown city '{city}'. Known cities: {known}"


# --- Todo tools (same service as FastMCP; real SQLite, not simulated) ---


@tool
def add_todo(title: str, description: str = "") -> str:
    """Add a new todo task (pending). Optional description. Returns the created task JSON."""
    try:
        return service.to_json(service.add_todo(title, description))
    except service.TodoError as exc:
        return service.format_error(exc)


@tool
def list_todos(status: str = "all") -> str:
    """List todos. Filter status: pending, completed, or all."""
    try:
        items = service.list_todos(status)  # type: ignore[arg-type]
        return service.to_json({"count": len(items), "todos": items})
    except service.TodoError as exc:
        return service.format_error(exc)


@tool
def get_todo(todo_id: str) -> str:
    """Get one todo by its id."""
    try:
        return service.to_json(service.get_todo(todo_id))
    except service.TodoError as exc:
        return service.format_error(exc)


@tool
def complete_todo(todo_id: str) -> str:
    """Mark a todo as completed by id."""
    try:
        return service.to_json(service.complete_todo(todo_id))
    except service.TodoError as exc:
        return service.format_error(exc)


@tool
def delete_todo(todo_id: str) -> str:
    """Delete a todo by id."""
    try:
        return service.to_json(service.delete_todo(todo_id))
    except service.TodoError as exc:
        return service.format_error(exc)


@tool
def update_todo(
    todo_id: str,
    title: str | None = None,
    description: str | None = None,
) -> str:
    """Update a todo title and/or description by id."""
    try:
        return service.to_json(
            service.update_todo(todo_id, title=title, description=description)
        )
    except service.TodoError as exc:
        return service.format_error(exc)


TOOLS = [
    calculator,
    get_weather,
    add_todo,
    list_todos,
    get_todo,
    complete_todo,
    delete_todo,
    update_todo,
]
