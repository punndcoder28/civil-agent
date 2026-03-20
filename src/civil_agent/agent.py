"""ReAct agent for civil engineering RAG queries.

Assembles three LangChain tools (general KB, project KB, web search) into a
LangGraph ReAct agent that streams responses token-by-token and falls back to
Tavily web search only when local documents are insufficient.
"""

from __future__ import annotations

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tavily import TavilyClient

from civil_agent import config
from civil_agent.retriever import (
    build_general_retriever,
    build_project_retriever,
    store_web_results,
)

SYSTEM_PROMPT = """\
You are an expert civil and structural engineering AI assistant.

You help engineers answer questions about project-specific drawings, beam \
schedules, steel schedules, and specifications, as well as general civil \
engineering theory, formulas, and standards.

You have access to three search tools:
- search_general_kb: searches civil engineering textbooks and reference standards
- search_project_kb: searches project-specific drawings and schedules
- search_web: searches the web (use only when local documents are insufficient)

Rules:
- Always search local documents (search_general_kb and search_project_kb) first.
- Only call search_web if local results do not contain enough information.
- Cite the source document or drawing number whenever possible.
- Be precise with technical values: dimensions, section sizes, grades, spacings.
- Never guess or invent technical values — only state what documents confirm.
- If information is unavailable, say so clearly.\
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_docs(docs) -> str:
    if not docs:
        return "No relevant documents found in this knowledge base."
    parts = []
    for d in docs:
        source = d.metadata.get("filename") or d.metadata.get("source", "unknown")
        parts.append(f"[Source: {source}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def _format_web(results: list[dict]) -> str:
    if not results:
        return "No web results found."
    parts = []
    for r in results:
        parts.append(
            f"[{r.get('title', 'Untitled')}]({r.get('url', '')})\n"
            f"{r.get('content', '')}"
        )
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Tool factory (project_id is bound at runtime, not exposed to the LLM)
# ---------------------------------------------------------------------------

def build_tools(project_id: str) -> list:
    """Return the three agent tools bound to the given project."""
    general_retriever = build_general_retriever()

    @tool
    def search_general_kb(query: str) -> str:
        """Search civil engineering textbooks for theory, formulas, and standards."""
        docs = general_retriever.invoke(query)
        return _format_docs(docs)

    @tool
    def search_project_kb(query: str) -> str:
        """Search project-specific drawings, beam schedules, and specifications."""
        project_retriever = build_project_retriever(project_id)
        docs = project_retriever.invoke(query)
        return _format_docs(docs)

    @tool
    def search_web(query: str) -> str:
        """Search the web for civil engineering information not in local documents. Use as a last resort."""
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        response = client.search(query, max_results=config.TAVILY_MAX_RESULTS)
        results = response.get("results", [])
        store_web_results(query, results)
        return _format_web(results)

    return [search_general_kb, search_project_kb, search_web]


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def build_agent(project_id: str) -> tuple:
    """
    Build and return (agent, llm) for the given project.

    The agent is a LangGraph ReAct agent that:
    - Decides which tools to call based on the question
    - Streams tokens as they are generated
    - Stores Tavily web results locally for future cache hits

    Returns:
        (compiled_agent, ChatOpenAI_llm)
    """
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        api_key=config.OPENAI_API_KEY,
        streaming=True,
    )
    tools = build_tools(project_id)
    agent = create_react_agent(model=llm, tools=tools, prompt=SYSTEM_PROMPT)
    return agent, llm


# ---------------------------------------------------------------------------
# Tool label map (for CLI display)
# ---------------------------------------------------------------------------

TOOL_LABELS: dict[str, str] = {
    "search_general_kb": "Searching general knowledge base",
    "search_project_kb": "Searching project documents",
    "search_web": "Searching the web",
}
