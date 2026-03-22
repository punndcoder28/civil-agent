# Coding Conventions

Conventions used throughout this codebase. Follow these when adding or modifying code.

## Python Style

### File Header
Every module starts with:
```python
"""
Module docstring explaining what this module does and any important design decisions.
"""
from __future__ import annotations
```

`from __future__ import annotations` is used in any file with forward type references or complex type hints.

### Section Separators
Long files use section separators for visual grouping:
```python
# ── Setup ─────────────────────────────────────────────────────────────
# ── Core helpers ──────────────────────────────────────────────────────
# ── Public API ────────────────────────────────────────────────────────
```

### Naming
| Construct | Convention | Example |
|---|---|---|
| Modules | `snake_case` | `ingest.py`, `retriever.py` |
| Classes | `PascalCase` | `SQLiteChatHistory`, `Settings` |
| Public functions | `snake_case`, verb-object | `build_agent()`, `ingest_general()` |
| Private helpers | `_snake_case` | `_pdf_files()`, `_get_conn()` |
| Constants (module-level) | `UPPER_SNAKE_CASE` | `LLM_MODEL`, `CHUNK_SIZE` |
| Local variables | `snake_case` | `project_id`, `session_id` |

### Type Hints
- Use type hints on all function signatures
- Use `List`, `Dict`, `Optional` from `typing` for Python < 3.10 compatibility
- Use `|` union syntax only where Python ≥ 3.10 is guaranteed
- Generic return types should be explicit: `-> List[Document]` not just `-> list`

## Patterns

### Factory Functions
Constructing complex LangChain or config-dependent objects is done via dedicated factory functions, never inline:
```python
# Good
retriever = build_general_retriever()
agent = build_agent(project_id)

# Bad — don't construct inline in calling code
retriever = CachedGeneralRetriever(chroma=Chroma(...), ...)
```

### Singleton Config
Import the module-level constants, never re-instantiate `Settings`:
```python
# Good
from civil_agent.config import LLM_MODEL, VECTORSTORE_DIR

# Bad
settings = Settings()  # never do this outside config.py
```

### SQLite Connections
Always use as a context manager via `_get_conn()`:
```python
with _get_conn() as conn:
    conn.execute("INSERT INTO ...", (...))
    # auto-commits on exit, rolls back on exception
```

### LangChain Tools
Define agent tools with `@tool` decorator and explicit docstrings (the LLM reads the docstring to decide when to call):
```python
@tool
def search_general_kb(query: str) -> str:
    """Search the general civil engineering knowledge base for standards,
    textbook content, and reference material."""
    docs = retriever.get_relevant_documents(query)
    return _format_docs(docs)
```

### Callbacks for Progress
Ingest functions accept an optional `on_file` callback rather than printing directly. This keeps business logic decoupled from CLI presentation:
```python
def ingest_general(
    data_dir: Path,
    force: bool = False,
    on_file: Callable[[str, str], None] | None = None,
) -> None:
    ...
    if on_file:
        on_file(filename, "ingesting")
```

## Terminal Output (Rich)

All terminal output uses the shared `console` (Rich `Console` instance, typically defined at top of `cli.py`). Never use bare `print()` for user-facing output — use `console.print()`.

### Color Conventions
| Color / Style | Used For |
|---|---|
| `[bold]` | Emphasis, section headers |
| `[cyan]` | File paths, project IDs, identifiers |
| `[green]` | Success messages, confirmed actions |
| `[red]` | Errors |
| `[dim]` | Secondary info (skipped, counts, hints) |
| `[dim italic]` | Tool call status during agent streaming |
| `[bold blue]` | Input prompts |
| `[bold green]` | Agent response prefix |

### Streaming
Agent responses are streamed token-by-token:
```python
print(chunk.content, end="", flush=True)
```
Followed by `print()` for a trailing newline after the stream ends.

## Configuration Additions

When adding a new configurable value:
1. Add to `Settings` class in `config.py` as a `Field` with default and description
2. Export module-level constant at bottom of `config.py`
3. Add commented-out example line to `.env.example`
4. Use the module-level constant in code (not `settings.field_name`)

## Testing Approach

(No tests exist yet.) When adding tests:
- Use `pytest`
- Do not mock ChromaDB or SQLite — use real instances pointed at temp directories
- Config should be overridden via env vars in test fixtures, not by patching

## What NOT to Do

- Do not use `print()` for user output — use `console.print()` with Rich markup
- Do not instantiate `Settings` outside `config.py`
- Do not put business logic in `cli.py` — CLI functions delegate to module functions
- Do not use bare `except:` — catch specific exceptions
- Do not store `project_id` in the agent's system prompt or LLM context — pass at runtime
- Do not add upper version bounds to dependencies in `pyproject.toml` unless necessary
