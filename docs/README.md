# Your documents (upload here)

Drop files into this folder anytime. RAG will pick them up on the next run.

**Supported:** `.md` · `.txt` · `.pdf`  
Subfolders are scanned too.

Examples:

```text
docs/
  handbook.pdf
  policies/
    leave.txt
  notes.md
```

Then:

```bash
uv run learn-rag "What does the handbook say about leave?"
```

Other options:

```bash
# Explicit path (file or folder)
uv run learn-rag --docs C:\path\to\my.pdf "Summarize this"

# Env var
# RAG_DOCS_DIR=C:\path\to\folder

# Only your uploads (skip lesson samples)
uv run learn-rag --no-samples "..."
```
