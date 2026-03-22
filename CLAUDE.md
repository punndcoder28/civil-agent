# Civil Agent — Agent Context

This file is the primary context document for AI agents working on this codebase. Read this before making any changes.

## What This Project Is

**Civil Agent** is a domain-specific RAG (Retrieval-Augmented Generation) CLI tool for civil and structural engineers. It lets engineers query project drawings, beam schedules, steel schedules, and specifications, alongside general civil engineering reference material, using natural language.

**It is not a web app.** It is a Python CLI tool that runs in a terminal, backed by local vector stores and SQLite databases.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (uv package manager) |
| LLM | OpenAI `gpt-4o-mini` via LangChain |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | ChromaDB (local, file-based) |
| Agent Framework | LangGraph `create_react_agent` (ReAct) |
| PDF Parsing | PyMuPDF via LangChain community loader |
| Web Search | Tavily API |
| CLI | Typer + Rich |
| Config | Pydantic `BaseSettings` |
| State / History | SQLite (built-in Python) |

## Project Structure

```
civil-agent/
├── src/civil_agent/          # All application source code
│   ├── config.py             # Pydantic settings, env vars, path management
│   ├── cli.py                # Typer CLI — all user-facing commands
│   ├── agent.py              # LangGraph ReAct agent, tools, system prompt
│   ├── ingest.py             # PDF ingestion pipeline (load → split → embed → store)
│   ├── retriever.py          # RAG retrieval (3 retrievers + web result caching)
│   ├── history.py            # SQLite conversation history + token compaction
│   └── cache.py              # Semantic retrieval cache (cosine-similarity based)
├── data/
│   ├── general/              # Shared reference PDFs (textbooks, standards)
│   └── projects/<id>/        # Per-project PDFs (drawings, schedules)
├── vectorstore/              # ChromaDB stores (git-ignored)
│   ├── general/              # Collection: general_kb
│   ├── projects/             # Collection: project_kb (filtered by project_id)
│   └── web_cache/            # Collection: web_cache_kb
├── .civil-agent/             # Runtime state (git-ignored)
│   ├── sessions.db           # SQLite: sessions + messages tables
│   ├── retrieval_cache.db    # SQLite: semantic cache for general KB
│   ├── ingested.json         # Mtime tracking for change detection
│   └── embeddings_cache/     # LocalFileStore for CacheBackedEmbeddings
├── pyproject.toml            # uv/Poetry manifest, entry point definition
└── .env.example              # All supported env vars with comments
```

## Architecture — The Three Knowledge Bases

The agent has three tools, each backed by a distinct knowledge source:

1. **`search_general_kb`** — Shared across all projects. Contains textbooks, standards, reference material. Uses a semantic cache (`GeneralKBCache`) to skip ChromaDB on semantically similar repeated queries (cosine similarity ≥ 0.92).

2. **`search_project_kb`** — Project-isolated. Same ChromaDB collection (`project_kb`) but always filtered by `project_id` metadata. Engineers' drawings/schedules live here.

3. **`search_web`** — Tavily web search as last resort. Results are persisted to `web_cache_kb` ChromaDB collection to avoid redundant API calls for similar future queries.

The agent's system prompt instructs it: try local docs first, use web search last.

## Three Levels of Caching

1. **Embedding cache** (`LocalFileStore`): Wraps OpenAI embeddings. Identical text is never re-embedded via API.
2. **Semantic retrieval cache** (`GeneralKBCache` in `cache.py`): For general KB only. Stores query embeddings + results in SQLite. Lookup scans all cached rows for cosine similarity ≥ 0.92; hit returns stored results, no ChromaDB call.
3. **Web results cache** (`web_cache_kb` ChromaDB): Tavily results stored as documents. Future semantically similar queries can hit this instead of calling Tavily again.

## Conversation History & Token Compaction

- All messages stored in `.civil-agent/sessions.db` with token counts per message.
- When total session tokens exceed `COMPACTION_THRESHOLD_TOKENS` (default 6000), the LLM is called to summarize the history, replacing all but the last human message with a compact summary.
- Sessions are scoped by `(session_id, project_id)` pair.

## Configuration System

All config lives in `config.py` as a Pydantic `BaseSettings` class (`Settings`). Loaded from `.env` with prefix `CIVIL_AGENT_`. A singleton `settings` object is created at import time.

Module-level convenience constants are re-exported from `config.py`:
```python
from civil_agent.config import LLM_MODEL, EMBEDDING_MODEL, CHUNK_SIZE, ...
```

**Key settings** (all overridable via env):
- `LLM_MODEL` — default `gpt-4o-mini`
- `EMBEDDING_MODEL` — default `text-embedding-3-small`
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — default 1000 / 200
- `RETRIEVER_TOP_K` — default 5
- `COMPACTION_THRESHOLD_TOKENS` — default 6000
- `DATA_DIR`, `VECTORSTORE_DIR`, `STATE_DIR` — derived from project root

## CLI Commands

Entry point: `civil-agent` (defined in `pyproject.toml`)

```
civil-agent ingest general [--dir PATH] [--force]
civil-agent ingest project --project <id> [--dir PATH] [--force]
civil-agent query --project <id> [--session <id>] [--question "..."]
civil-agent sessions [--project <id>]
```

- `ingest` — loads PDFs, splits into chunks, embeds, stores in ChromaDB. Skips unchanged files (mtime tracking). `--force` re-ingests all.
- `query` — starts interactive REPL or runs a single question (with `--question`). Streams agent responses token-by-token.
- `sessions` — lists sessions as a Rich table.

## Coding Conventions

### Naming
- Modules: `snake_case` (`ingest.py`, `retriever.py`)
- Classes: `PascalCase` (`SQLiteChatHistory`, `CachedGeneralRetriever`, `Settings`)
- Functions: `snake_case`, verb-object pattern (`build_agent()`, `ingest_general()`)
- Private helpers: prefixed with `_` (`_pdf_files()`, `_format_docs()`, `_get_conn()`)
- Constants: `UPPER_SNAKE_CASE` at module level

### Patterns Used
- **Factory functions** for constructing LangChain objects: `build_agent()`, `build_tools()`, `build_general_retriever()`, `build_project_retriever()`
- **Singleton config**: `settings` in `config.py` — import and use, don't instantiate again
- **Context managers** for all SQLite connections: `with _get_conn() as conn:`
- **`@tool` decorator** for LangGraph agent tools in `agent.py`
- **`on_file` callback** pattern in ingest functions for progress reporting to CLI
- **`from __future__ import annotations`** at top of files using forward type references

### Style
- Module-level docstrings explaining purpose and design decisions
- Section separator comments: `# ── Section Name ──────────────────────────────────────────────`
- Type hints used throughout
- Rich markup for all terminal output: `[bold]`, `[cyan]`, `[green]`, `[red]`, `[dim]`

### Error Handling
- Config validation raises `ValueError` with clear messages (e.g., placeholder API key detected)
- Retrieval failures are handled gracefully; empty results returned rather than crashing
- No bare `except:` clauses; exceptions are specific

## Key Implementation Details

### Adding a New Tool to the Agent
1. Define a function in `agent.py` decorated with `@tool`
2. Add a label string to `TOOL_LABELS` dict in `agent.py` (maps tool name → display message)
3. Add it to the list returned by `build_tools()`

### Adding a New CLI Command
1. Add a Typer command function in `cli.py`
2. Attach it to the correct Typer `app` or sub-`app` (e.g., `ingest_app`)

### Adding New Configuration
1. Add a field to the `Settings` class in `config.py` with type, default, and description
2. Export a module-level constant at the bottom of `config.py`
3. Document in `.env.example`

### Ingestion Change Detection
Tracked in `.civil-agent/ingested.json`. Structure:
```json
{
  "general": {"filename.pdf": <mtime_float>},
  "projects": {"project-id": {"filename.pdf": <mtime_float>}}
}
```
Functions `_mark_ingested()` and `_is_ingested()` manage this file.

## Data Flow Summary

```
User types query
  → SQLiteChatHistory records it
  → LangGraph ReAct agent reasons about which tool(s) to call
  → Tools retrieve from ChromaDB / Tavily (with caching at each layer)
  → LLM synthesizes retrieved docs into an answer
  → Response streamed token-by-token to terminal
  → SQLiteChatHistory records AI response + token count
  → If total tokens > threshold → LLM compacts history
```

## Environment Setup

```bash
# Install uv if not present
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Copy and fill env file
cp .env.example .env
# Set OPENAI_API_KEY and TAVILY_API_KEY

# Ingest documents
civil-agent ingest general
civil-agent ingest project --project my-project

# Query
civil-agent query --project my-project
```
