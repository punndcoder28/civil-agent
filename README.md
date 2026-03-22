# Civil Agent

A RAG-powered CLI assistant for civil and structural engineers. Ask natural language questions against your project drawings, beam schedules, steel schedules, and specifications — alongside general civil engineering reference material.

## How It Works

Civil Agent uses a **ReAct agent** (LangGraph) backed by three knowledge sources:

1. **General KB** — shared reference material: textbooks, standards, guides. Ingested once and reused across all projects.
2. **Project KB** — project-specific documents: drawings, schedules, specs. Isolated per project ID.
3. **Web search** — Tavily web search as a last resort when local documents don't have the answer.

The agent decides which sources to query based on your question, retrieves relevant chunks, and synthesizes a cited answer. Responses stream token-by-token to the terminal.

All state (conversation history, vector stores, caches) is stored locally — nothing is sent to external services except OpenAI API calls and Tavily searches.

---

## Prerequisites

- Python 3.11 or higher
- [`uv`](https://docs.astral.sh/uv/) package manager
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [Tavily API key](https://app.tavily.com) (free tier available)

---

## First-Time Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd civil-agent
```

### 2. Install `uv` (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Install dependencies

```bash
uv sync
```

This installs all dependencies into a local virtual environment managed by `uv`.

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set your API keys:

```env
OPENAI_API_KEY=sk-your-actual-key-here
TAVILY_API_KEY=tvly-your-actual-key-here
```

These two keys are **required**. The project will refuse to start if they are missing or left as placeholders. See the [Environment Variables](#environment-variables) section for all available options.

### 5. Add your documents

Place PDFs into the appropriate directories:

```
data/
├── general/          ← textbooks, standards, reference guides (shared across all projects)
└── projects/
    └── <project-id>/ ← drawings, schedules, specs for a specific project
```

For example:
```
data/general/civil_fundamentals.pdf
data/projects/bridge-001/steel_schedule.pdf
data/projects/bridge-001/beam_layout_B1.pdf
```

### 6. Ingest documents

```bash
# Ingest shared reference material
civil-agent ingest general

# Ingest project-specific documents
civil-agent ingest project --project bridge-001
```

Ingestion parses each PDF, splits it into chunks, embeds them with OpenAI, and stores them in a local ChromaDB vector store. Unchanged files are skipped on subsequent runs (tracked by file modification time).

### 7. Start querying

```bash
# Interactive REPL
civil-agent query --project bridge-001

# Single question (non-interactive)
civil-agent query --project bridge-001 --question "What is the maximum span for beam B1?"
```

---

## Environment Variables

### Required

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key. Used for the LLM (`gpt-4o-mini`) and embeddings (`text-embedding-3-small`). |
| `TAVILY_API_KEY` | Tavily API key. Used for web search fallback. Free tier available at [app.tavily.com](https://app.tavily.com). |

### Optional

All optional variables have sensible defaults and do not need to be set.

| Variable | Default | Description |
|---|---|---|
| `CIVIL_AGENT_LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model used for answering questions. Can be changed to `gpt-4o` for higher quality. |
| `CIVIL_AGENT_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI model used to embed document chunks and queries. |
| `CIVIL_AGENT_CHUNK_SIZE` | `1000` | Number of characters per document chunk when ingesting PDFs. |
| `CIVIL_AGENT_CHUNK_OVERLAP` | `200` | Character overlap between consecutive chunks to preserve context across boundaries. |
| `CIVIL_AGENT_RETRIEVER_TOP_K` | `5` | Number of document chunks retrieved per query from each knowledge base. |
| `CIVIL_AGENT_COMPACTION_THRESHOLD` | `6000` | Token count at which conversation history is summarised to stay within context limits. |
| `CIVIL_AGENT_TAVILY_MAX_RESULTS` | `5` | Maximum number of results returned per Tavily web search. |
| `CIVIL_AGENT_WEB_CACHE_SIMILARITY` | `0.92` | Cosine similarity threshold for reusing cached web search results instead of calling Tavily again. |
| `CIVIL_AGENT_DATA_DIR` | `./data` | Root directory for source PDFs. |
| `CIVIL_AGENT_VECTORSTORE_DIR` | `./vectorstore` | Root directory for ChromaDB vector stores. |
| `CIVIL_AGENT_STATE_DIR` | `./.civil-agent` | Directory for runtime state: SQLite databases, embedding cache, ingest tracking. |

---

## CLI Reference

### `ingest general`

Ingests PDFs from `data/general/` into the shared knowledge base.

```bash
civil-agent ingest general [--dir PATH] [--force]
```

| Flag | Description |
|---|---|
| `--dir PATH` | Override the source directory (default: `data/general/`). |
| `--force` | Re-ingest all files even if unchanged. |

### `ingest project`

Ingests PDFs from `data/projects/<project-id>/` into a project-scoped knowledge base.

```bash
civil-agent ingest project --project <id> [--dir PATH] [--force]
```

| Flag | Description |
|---|---|
| `--project` | **Required.** Project identifier (e.g. `bridge-001`). |
| `--dir PATH` | Override the source directory (default: `data/projects/<project-id>/`). |
| `--force` | Re-ingest all files even if unchanged. |

### `query`

Start an interactive Q&A session or ask a single question.

```bash
civil-agent query --project <id> [--session <id>] [--question "..."]
```

| Flag | Description |
|---|---|
| `--project` | **Required.** Project identifier to scope document retrieval. |
| `--session` | Resume a specific session by ID. If omitted, a new session is created. |
| `--question` | Ask a single question and exit (non-interactive mode). |

In interactive mode, type your question at the `You:` prompt. Press `Ctrl+C` or `Ctrl+D` to exit.

### `sessions`

List all past sessions.

```bash
civil-agent sessions [--project <id>]
```

| Flag | Description |
|---|---|
| `--project` | Filter sessions by project ID. |

---

## Re-ingesting After Document Changes

If you add, replace, or update a PDF, re-run the relevant ingest command. Civil Agent tracks file modification times and only re-processes changed files:

```bash
# Only changed files will be re-ingested
civil-agent ingest project --project bridge-001

# Force re-ingest everything (e.g. after changing chunk size)
civil-agent ingest project --project bridge-001 --force
```

---

## Local State

All runtime state is stored under `.civil-agent/` (git-ignored):

| Path | Contents |
|---|---|
| `.civil-agent/sessions.db` | Conversation history (all sessions, all projects) |
| `.civil-agent/retrieval_cache.db` | Semantic cache for general KB queries |
| `.civil-agent/ingested.json` | File modification time tracking for ingest deduplication |
| `.civil-agent/embeddings_cache/` | Cached OpenAI embedding outputs (avoids re-calling the API) |

Vector stores are stored under `vectorstore/` (also git-ignored).

To fully reset all state:
```bash
rm -rf .civil-agent/ vectorstore/
```

Then re-run ingest before querying.

---

## Project Structure

```
civil-agent/
├── src/civil_agent/       # Application source
│   ├── config.py          # Settings and path management
│   ├── cli.py             # CLI commands (Typer)
│   ├── agent.py           # ReAct agent and tools (LangGraph)
│   ├── ingest.py          # PDF ingestion pipeline
│   ├── retriever.py       # RAG retrieval layer
│   ├── history.py         # Conversation history and compaction
│   └── cache.py           # Semantic retrieval cache
├── data/                  # Source PDFs
├── vectorstore/           # ChromaDB stores (git-ignored)
├── .civil-agent/          # Runtime state (git-ignored)
├── .env.example           # Environment variable template
└── pyproject.toml         # Dependencies and entry point
```

For a deeper understanding of the architecture, see [`docs/architecture.md`](docs/architecture.md).
