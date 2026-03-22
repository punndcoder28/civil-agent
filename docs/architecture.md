# Architecture Reference

Deep-dive into Civil Agent's internal architecture. Read `CLAUDE.md` first for the overview.

## Module Responsibilities

### `config.py`
Single source of truth for all configuration. Uses Pydantic `BaseSettings` with `CIVIL_AGENT_` env prefix.

- `Settings` class validates all config on startup
- `model_post_init()` derives filesystem paths from `STATE_DIR`, `DATA_DIR`, `VECTORSTORE_DIR`
- Module-level constants re-exported for convenience: importing `from civil_agent.config import LLM_MODEL` is the correct pattern — do not instantiate `Settings` elsewhere
- API keys validated against placeholder values (raises `ValueError` if not set)

### `cli.py`
All user-facing CLI logic. Typer-based with a sub-command group (`ingest_app`) nested under the main `app`.

- Constructs progress bars / Rich display; passes `on_file` callbacks into ingest functions
- Does NOT contain business logic — delegates everything to `ingest`, `agent`, `history`
- Streaming handled here: iterates `agent.stream()` output and prints chunk-by-chunk

### `agent.py`
Assembles the LangGraph ReAct agent. Stateless — receives `project_id` at call time.

Key components:
- `SYSTEM_PROMPT`: Instructs agent to prefer local docs, use web as last resort, cite sources
- `TOOL_LABELS`: Dict mapping tool name → display string shown in terminal during tool calls
- `build_tools(project_id)`: Returns the three `@tool`-decorated functions with `project_id` bound via closure
- `build_agent(project_id)`: Calls `create_react_agent(llm, tools, prompt)` from LangGraph
- Tools are closures over `project_id` — the LLM never sees the project ID directly

Tool functions:
```python
@tool
def search_general_kb(query: str) -> str: ...

@tool
def search_project_kb(query: str) -> str: ...

@tool
def search_web(query: str) -> str: ...
```

Each tool returns a formatted string of retrieved document chunks with source metadata.

### `ingest.py`
PDF ingestion pipeline. Two public functions: `ingest_general()` and `ingest_project()`.

Pipeline per file:
1. `PyMuPDFLoader` loads PDF pages
2. `RecursiveCharacterTextSplitter` splits into chunks (default 1000 chars / 200 overlap)
3. Metadata added: `doc_type` (`general` or `project`), `filename`, optionally `project_id`
4. `Chroma.add_documents()` embeds and stores
5. `_mark_ingested()` records mtime in `ingested.json`

Change detection: `_is_ingested(path)` compares current mtime vs stored mtime. Files are skipped unless mtime changed or `--force` is passed.

`on_file(filename, action)` callback: called with `action="ingesting"` or `action="skipped"` for each file — used by CLI to update progress display.

### `retriever.py`
Three retriever builders and a web result storer.

**`build_general_retriever()`**
Returns a `CachedGeneralRetriever` instance. This is a `BaseRetriever` subclass that:
1. Embeds the query (via `CacheBackedEmbeddings` — hits `LocalFileStore` before OpenAI)
2. Looks up in `GeneralKBCache` (cosine sim ≥ 0.92 → return cached results)
3. On cache miss: queries ChromaDB `general_kb`, stores results in cache
4. Returns `List[Document]`

**`build_project_retriever(project_id)`**
Creates a standard ChromaDB retriever with metadata filter `{"project_id": project_id}`. No semantic cache (project docs queried less frequently, diversity of projects makes caching less valuable).

**`store_web_results(query, results)`**
Called by `search_web` tool after getting Tavily results. Checks if similar query already in `web_cache_kb` (cosine sim check). If new, stores all result documents with `source_url` metadata.

**`_format_docs(docs)`**
Shared helper that formats a list of LangChain `Document` objects into a string block with source citations.

### `history.py`
Conversation persistence and token-budget management.

**`SQLiteChatHistory`** — main class:
- `add_user_message(content)` / `add_ai_message(content)`: persist messages, count tokens via tiktoken
- `get_messages()`: returns all messages as `List[BaseMessage]` (LangChain type) for agent input
- `should_compact()`: returns `True` if total token count exceeds threshold
- `compact(llm)`: summarizes history using LLM, replaces all but last human message with a `SystemMessage` summary
- `total_tokens` property: sums token counts from DB

**`get_or_create_session(project_id, session_id)`**: Creates session record in `sessions` table if not present. Returns `session_id` (generates UUID if not provided).

**`list_sessions(project_id)`**: Returns list of session dicts for display. Filters by `project_id` if provided.

**DB Schema:**
```sql
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    created_at TEXT,
    last_active TEXT,
    is_compacted INTEGER DEFAULT 0
);

CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,           -- 'human', 'ai', 'system'
    content TEXT NOT NULL,
    token_count INTEGER DEFAULT 0,
    created_at TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE INDEX idx_messages_session ON messages(session_id, id);
```

### `cache.py`
Semantic cache for the general knowledge base.

**`GeneralKBCache`** — SQLite-backed:
- `lookup(query_embedding)`: scans all rows, computes cosine similarity, returns results if best match ≥ threshold
- `store(query_text, query_embedding, results)`: saves query embedding (numpy float32 bytes) and serialized results (JSON)
- `_cosine_similarity(a, b)`: numpy dot product / (norm * norm)
- Embeddings stored as raw bytes (`numpy.ndarray.tobytes()` / `numpy.frombuffer()`)
- Results stored as JSON-serialized list of `{page_content, metadata}` dicts

**Why only for general KB?** Project-specific queries vary too much by project context to benefit from cross-session caching. Web results have their own ChromaDB-based cache.

## ChromaDB Collections

| Collection | `vectorstore/` path | Metadata fields | Used by |
|---|---|---|---|
| `general_kb` | `vectorstore/general/` | `doc_type`, `filename` | `search_general_kb` tool |
| `project_kb` | `vectorstore/projects/` | `doc_type`, `filename`, `project_id` | `search_project_kb` tool |
| `web_cache_kb` | `vectorstore/web_cache/` | `source_url`, `query`, `fetched_at` | `search_web` tool |

## Query Flow Detail

```
cli.py: query command
  │
  ├── get_or_create_session(project_id, session_id)  [history.py]
  ├── SQLiteChatHistory(session_id, project_id)       [history.py]
  ├── build_agent(project_id)                         [agent.py]
  │     └── build_tools(project_id)
  │           ├── search_general_kb  ─→  CachedGeneralRetriever  [retriever.py]
  │           │                                └── GeneralKBCache [cache.py]
  │           │                                └── Chroma general_kb
  │           ├── search_project_kb  ─→  Chroma project_kb (filtered)
  │           └── search_web         ─→  TavilyClient
  │                                       └── store_web_results() → Chroma web_cache_kb
  │
  ├── history.get_messages() → prepend to agent input
  ├── agent.stream({"messages": [...]})
  │     └── LangGraph ReAct loop:
  │           ├── LLM decides: AIMessage with tool_calls
  │           ├── Tool executes → ToolMessage with results
  │           └── LLM generates final answer
  │
  ├── Print streamed tokens (cli.py)
  ├── history.add_ai_message(full_response)
  └── if history.should_compact(): history.compact(llm)
```

## Ingest Flow Detail

```
cli.py: ingest command
  │
  ├── Discover PDF files in data dir  [ingest.py: _pdf_files()]
  ├── For each file:
  │     ├── _is_ingested(path)?  ─→ skip (call on_file(..., "skipped"))
  │     └── if not ingested or --force:
  │           ├── PyMuPDFLoader(path).load()   → List[Document]
  │           ├── RecursiveCharacterTextSplitter.split_documents()
  │           ├── Add metadata to each chunk
  │           ├── Chroma.from_documents() or .add_documents()
  │           └── _mark_ingested(path)         → update ingested.json
  └── Rich progress bar updated throughout
```

## Extension Points

### New Tool
```python
# In agent.py

@tool
def my_new_tool(query: str) -> str:
    """Description the LLM uses to decide when to call this tool."""
    # implementation
    return formatted_string_result

TOOL_LABELS = {
    ...
    "my_new_tool": "Searching new source...",
}

def build_tools(project_id: str):
    return [..., my_new_tool]
```

### New Retriever
Follow the `CachedGeneralRetriever` pattern: subclass `BaseRetriever`, implement `_get_relevant_documents()`, return `List[Document]`.

### New CLI Command
```python
# In cli.py
@app.command()
def my_command(
    project: str = typer.Option(..., "--project", help="Project ID"),
) -> None:
    """Short help description."""
    # use Rich console for output
    console.print("[bold]Doing thing...[/bold]")
```

### New Config Setting
```python
# In config.py Settings class
my_setting: int = Field(default=42, description="What this does")

# At module level
MY_SETTING: int = settings.my_setting

# In .env.example
# CIVIL_AGENT_MY_SETTING=42
```
