"""PDF ingestion pipeline for civil engineering documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore

from civil_agent import config

# ---------------------------------------------------------------------------
# Embeddings (shared, cached)
# ---------------------------------------------------------------------------

def _build_embeddings() -> CacheBackedEmbeddings:
    """OpenAI embeddings backed by a local disk cache."""
    underlying = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        api_key=config.OPENAI_API_KEY,
    )
    store = LocalFileStore(str(config.STATE_DIR / "embeddings_cache"))
    return CacheBackedEmbeddings.from_bytes_store(
        underlying, store, namespace=config.EMBEDDING_MODEL
    )


# ---------------------------------------------------------------------------
# Deduplication tracker
# ---------------------------------------------------------------------------

_TRACKER_PATH = config.STATE_DIR / "ingested.json"


def _load_tracker() -> dict:
    if _TRACKER_PATH.exists():
        return json.loads(_TRACKER_PATH.read_text())
    return {"general": {}, "projects": {}}


def _save_tracker(tracker: dict) -> None:
    _TRACKER_PATH.write_text(json.dumps(tracker, indent=2))


def _is_stale(tracker: dict, scope: str, path: Path, project_id: str | None = None) -> bool:
    """Return True if the file hasn't been ingested yet or has changed since."""
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    if scope == "general":
        return tracker["general"].get(key) != mtime
    else:
        projects = tracker.setdefault("projects", {})
        return projects.setdefault(project_id, {}).get(key) != mtime


def _mark_ingested(tracker: dict, scope: str, path: Path, project_id: str | None = None) -> None:
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    if scope == "general":
        tracker["general"][key] = mtime
    else:
        tracker.setdefault("projects", {}).setdefault(project_id, {})[key] = mtime


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def _pdf_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.pdf"))


def _load_pdf(path: Path) -> list[Document]:
    return PyMuPDFLoader(str(path)).load()


def _split(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_general(
    directory: Path,
    force: bool = False,
    on_file: Callable[[str, bool], None] | None = None,
) -> dict:
    """
    Ingest general civil engineering textbooks into the shared KB.

    Args:
        directory: Folder containing PDF files.
        force:     Re-ingest even if file is unchanged.
        on_file:   Callback(filename, skipped) called for each PDF found.

    Returns:
        {"ingested": int, "skipped": int, "chunks": int}
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pdf_files = _pdf_files(directory)
    if not pdf_files:
        return {"ingested": 0, "skipped": 0, "chunks": 0}

    tracker = _load_tracker()
    embeddings = _build_embeddings()
    config.GENERAL_VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    db = Chroma(
        collection_name="general_kb",
        embedding_function=embeddings,
        persist_directory=str(config.GENERAL_VECTORSTORE_DIR),
    )

    ingested = skipped = total_chunks = 0

    for pdf_path in pdf_files:
        if not force and not _is_stale(tracker, "general", pdf_path):
            skipped += 1
            if on_file:
                on_file(pdf_path.name, True)
            continue

        docs = _load_pdf(pdf_path)
        chunks = _split(docs)

        for chunk in chunks:
            chunk.metadata["doc_type"] = "general"
            chunk.metadata["filename"] = pdf_path.name

        db.add_documents(chunks)
        _mark_ingested(tracker, "general", pdf_path)
        total_chunks += len(chunks)
        ingested += 1

        if on_file:
            on_file(pdf_path.name, False)

    _save_tracker(tracker)
    return {"ingested": ingested, "skipped": skipped, "chunks": total_chunks}


def ingest_project(
    project_id: str,
    directory: Path,
    force: bool = False,
    on_file: Callable[[str, bool], None] | None = None,
) -> dict:
    """
    Ingest project-specific drawings and documents.

    Args:
        project_id: Identifier for the project (used as metadata filter key).
        directory:  Folder containing PDF files.
        force:      Re-ingest even if file is unchanged.
        on_file:    Callback(filename, skipped) called for each PDF found.

    Returns:
        {"ingested": int, "skipped": int, "chunks": int}
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    pdf_files = _pdf_files(directory)
    if not pdf_files:
        return {"ingested": 0, "skipped": 0, "chunks": 0}

    tracker = _load_tracker()
    embeddings = _build_embeddings()
    config.PROJECTS_VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    db = Chroma(
        collection_name="project_kb",
        embedding_function=embeddings,
        persist_directory=str(config.PROJECTS_VECTORSTORE_DIR),
    )

    ingested = skipped = total_chunks = 0

    for pdf_path in pdf_files:
        if not force and not _is_stale(tracker, "project", pdf_path, project_id):
            skipped += 1
            if on_file:
                on_file(pdf_path.name, True)
            continue

        docs = _load_pdf(pdf_path)
        chunks = _split(docs)

        for chunk in chunks:
            chunk.metadata["doc_type"] = "project"
            chunk.metadata["project_id"] = project_id
            chunk.metadata["filename"] = pdf_path.name

        db.add_documents(chunks)
        _mark_ingested(tracker, "project", pdf_path, project_id)
        total_chunks += len(chunks)
        ingested += 1

        if on_file:
            on_file(pdf_path.name, False)

    _save_tracker(tracker)
    return {"ingested": ingested, "skipped": skipped, "chunks": total_chunks}
