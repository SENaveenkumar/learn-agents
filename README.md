# Learn Agents

**ReAct agent** + **RAG** + **Todo MCP (SQLite)** — with original mock weather preserved.

## Setup

```bash
uv sync
cp .env.example .env
# set GOOGLE_API_KEY for the CLI agent / RAG (todos + mock weather need no weather API key)
```

---

## Lesson 1 — Gemini + LangChain ReAct agent

Uses **Google Gemini** (`GOOGLE_API_KEY` in `.env`) with LangChain `create_agent`.  
Todo tools call the **same** `todo/service.py` + `data/todos.db` as the Todo MCP server.

```bash
# one-shot
uv run learn-agents "Add a task to complete my Python assignment"
uv run learn-agents "Show all my pending tasks"
uv run learn-agents "What is the weather in Delhi?"

# multi-turn (context for “mark that as completed”)
uv run learn-agents --chat
```

Requires in `.env`:

```env
LLM_PROVIDER=google
GOOGLE_API_KEY=your-ai-studio-key
LLM_MODEL=gemini-3.5-flash-lite
```

---

## Lesson 2 — RAG

```bash
uv run learn-rag --retrieve-only "What is MCP?"
uv run learn-rag "What free embedding model do we use?"
```

Drop `.md` / `.txt` / `.pdf` into `./docs`.

---

## Lesson 3 — Todo MCP (FastMCP + SQLite)

Shared service → FastMCP (Cursor) and LangChain `@tool`s (CLI). DB: `data/todos.db`.

### MCP tools

| Tool | Purpose |
|------|---------|
| `add_todo` | Create pending task (+ optional description) |
| `list_todos` | Filter: `pending` / `completed` / `all` |
| `get_todo` | By id |
| `complete_todo` | Mark completed |
| `update_todo` | Title / description |
| `delete_todo` | By id |

### Run MCP server

```bash
uv run learn-todo-mcp
```

### Cursor Chat (no Gemini key)

Configured in `.cursor/mcp.json` as server **`todo`**.

1. **Settings → MCP** (or reload MCP servers) and confirm **todo** is green/connected.
2. In **Cursor Chat** (Agent mode with MCP tools enabled), say things like:
   - “Add a todo to finish my Python assignment”
   - “Show my pending tasks”
   - “Mark … as completed” / “Delete …”
3. Cursor’s built-in model calls the MCP tools; data goes to **`data/todos.db`** (same DB as the CLI).

**No `GOOGLE_API_KEY` is required** for Cursor Chat → Todo MCP.

| Interface | NL model | Todo path | Needs Gemini? |
|-----------|----------|-----------|----------------|
| Cursor Chat + MCP | Cursor built-in | FastMCP → `todo/service.py` → SQLite | **No** |
| `uv run learn-agents` | Gemini via LangChain | LangChain `@tool` → same `service.py` → same SQLite | **Yes** |
| Mock weather / calculator in CLI | Gemini | local tools | Yes (for NL CLI only) |

### Direct service smoke test (no LLM)

```bash
uv run python -c "from learn_agents.todo.service import add_todo, list_todos; print(add_todo('demo')); print(list_todos())"
```
