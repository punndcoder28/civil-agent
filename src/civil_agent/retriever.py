"""Retrieval layer for the civil engineering RAG agent.

Three retrievers are exposed:
  - build_general_retriever()  → general textbook KB, wrapped with semantic cache
  - build_project_retriever()  → project-scoped drawings KB, filtered by project_id
  - build_web_cache_retriever() → cached Tavily web search results

Plus:
  - store_web_results()  → persists Tavily results into the web cache KB
"""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from civil_agent import config
from civil_agent.cache import GeneralKBCache
from civil_agent.ingest import _build_embeddings


# ---------------------------------------------------------------------------
# Shared helper — open a ChromaDB collection
# ---------------------------------------------------------------------------

def _open_chroma(collection_name: str, persist_dir) -> Chroma:
    embeddings = _build_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )


# ---------------------------------------------------------------------------
# 1. General KB retriever (with semantic cache)
# ---------------------------------------------------------------------------

class CachedGeneralRetriever(BaseRetriever):
    """
    Retriever for the shared general knowledge base.

    Before hitting ChromaDB it checks the SQLite semantic cache.  If a
    previous query had cosine similarity ≥ threshold with the current one,
    the cached documents are returned immediately — no embedding API call, no
    ChromaDB round-trip.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _chroma: Any        # Chroma instance
    _embeddings: Any    # CacheBackedEmbeddings
    _cache: GeneralKBCache
    _k: int

    def __init__(self, **data):
        super().__init__(**data)
        self._embeddings = _build_embeddings()
        self._chroma = _open_chroma("general_kb", config.GENERAL_VECTORSTORE_DIR)
        self._cache = GeneralKBCache()
        self._k = config.RETRIEVER_TOP_K

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        # 1. Embed the query (CacheBackedEmbeddings avoids an API call if seen before)
        query_embedding = self._embeddings.embed_query(query)

        # 2. Check semantic retrieval cache
        cached = self._cache.get(query_embedding)
        if cached is not None:
            return cached

        # 3. Query ChromaDB
        docs = self._chroma.similarity_search(query, k=self._k)

        # 4. Persist in cache for future similar queries
        self._cache.set(query, query_embedding, docs)

        return docs

    @property
    def cache(self) -> GeneralKBCache:
        return self._cache


def build_general_retriever() -> CachedGeneralRetriever:
    """Return a general KB retriever backed by the semantic cache."""
    return CachedGeneralRetriever()


# ---------------------------------------------------------------------------
# 2. Project-scoped retriever
# ---------------------------------------------------------------------------

def build_project_retriever(project_id: str):
    """
    Return a retriever scoped to a single project.

    Uses ChromaDB metadata filtering so chunks from other projects are never
    included in results.
    """
    db = _open_chroma("project_kb", config.PROJECTS_VECTORSTORE_DIR)
    return db.as_retriever(
        search_kwargs={
            "k": config.RETRIEVER_TOP_K,
            "filter": {"project_id": project_id},
        }
    )


# ---------------------------------------------------------------------------
# 3. Web cache retriever + writer
# ---------------------------------------------------------------------------

def build_web_cache_retriever():
    """
    Return a retriever over previously cached Tavily web search results.

    Results are stored here by store_web_results() after every live Tavily
    call, so future semantically similar queries skip the web entirely.
    """
    config.WEB_CACHE_VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    db = _open_chroma("web_cache_kb", config.WEB_CACHE_VECTORSTORE_DIR)
    return db.as_retriever(search_kwargs={"k": config.RETRIEVER_TOP_K})


def store_web_results(query: str, tavily_results: list[dict]) -> None:
    """
    Embed and store Tavily search results in the web cache KB.

    Each result dict is expected to have at least: title, url, content.
    Call this immediately after a live Tavily search so the next similar
    query can be served from local storage.

    Args:
        query:          The original search query string.
        tavily_results: List of result dicts returned by the Tavily client.
    """
    if not tavily_results:
        return

    config.WEB_CACHE_VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    db = _open_chroma("web_cache_kb", config.WEB_CACHE_VECTORSTORE_DIR)

    docs = [
        Document(
            page_content=r.get("content", ""),
            metadata={
                "source": r.get("url", ""),
                "title": r.get("title", ""),
                "doc_type": "web_cache",
                "original_query": query,
            },
        )
        for r in tavily_results
        if r.get("content")
    ]

    if docs:
        db.add_documents(docs)
