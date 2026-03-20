import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn
from rich.table import Table

app = typer.Typer(
    name="civil-agent",
    help="RAG agent for civil engineering documents (beam layouts, steel drawings, etc.)",
    no_args_is_help=True,
)
console = Console()

# ---------------------------------------------------------------------------
# Ingest command group
# ---------------------------------------------------------------------------

ingest_app = typer.Typer(help="Ingest PDF documents into the vector store.")
app.add_typer(ingest_app, name="ingest")


@ingest_app.command("general")
def ingest_general(
    dir: Optional[str] = typer.Option(
        None, "--dir", "-d",
        help="Directory containing general PDF documents (textbooks). Defaults to data/general/",
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-ingest files even if they haven't changed.",
    ),
):
    """Ingest general civil engineering textbooks (shared across all projects)."""
    from civil_agent import config
    from civil_agent.ingest import ingest_general as _ingest

    directory = Path(dir) if dir else config.GENERAL_DATA_DIR

    console.print(f"\n[bold]Ingesting general documents[/bold] from [cyan]{directory}[/cyan]\n")

    pdf_files = sorted(directory.glob("*.pdf")) if directory.exists() else []
    if not pdf_files:
        console.print("[yellow]No PDF files found in directory.[/yellow]")
        raise typer.Exit(1)

    results: dict = {}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing PDFs...", total=len(pdf_files))

        def on_file(filename: str, skipped: bool) -> None:
            label = "[dim]skipped[/dim]" if skipped else "[green]ingested[/green]"
            progress.console.print(f"  {label} {filename}")
            progress.advance(task)

        try:
            results = _ingest(directory=directory, force=force, on_file=on_file)
        except FileNotFoundError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)

    _print_summary(results)


@ingest_app.command("project")
def ingest_project(
    project: str = typer.Option(..., "--project", "-p", help="Project ID to associate documents with."),
    dir: Optional[str] = typer.Option(
        None, "--dir", "-d",
        help="Directory containing project PDF documents. Defaults to data/projects/<project>/",
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-ingest files even if they haven't changed.",
    ),
):
    """Ingest project-specific drawings and documents."""
    from civil_agent import config
    from civil_agent.ingest import ingest_project as _ingest

    directory = Path(dir) if dir else config.PROJECTS_DATA_DIR / project

    console.print(f"\n[bold]Ingesting project documents[/bold] for project [cyan]{project}[/cyan] from [cyan]{directory}[/cyan]\n")

    pdf_files = sorted(directory.glob("*.pdf")) if directory.exists() else []
    if not pdf_files:
        console.print("[yellow]No PDF files found in directory.[/yellow]")
        raise typer.Exit(1)

    results: dict = {}

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing PDFs...", total=len(pdf_files))

        def on_file(filename: str, skipped: bool) -> None:
            label = "[dim]skipped[/dim]" if skipped else "[green]ingested[/green]"
            progress.console.print(f"  {label} {filename}")
            progress.advance(task)

        try:
            results = _ingest(project_id=project, directory=directory, force=force, on_file=on_file)
        except FileNotFoundError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)

    _print_summary(results)


def _print_summary(results: dict) -> None:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("Files ingested:", str(results["ingested"]))
    table.add_row("Files skipped:", str(results["skipped"]))
    table.add_row("Chunks stored:", str(results["chunks"]))
    console.print()
    console.print(table)
    console.print()


# ---------------------------------------------------------------------------
# Query command
# ---------------------------------------------------------------------------

@app.command()
def query(
    project: str = typer.Option(..., "--project", "-p", help="Project ID to query against."),
    session: Optional[str] = typer.Option(
        None, "--session", "-s",
        help="Session ID for conversation history. Auto-generated if omitted.",
    ),
    question: Optional[str] = typer.Option(
        None, "--question", "-q",
        help="Single question (non-interactive). Omit for interactive REPL.",
    ),
):
    """Query the RAG agent for a project. Starts an interactive REPL if --question is omitted."""
    from civil_agent.agent import build_agent, TOOL_LABELS
    from civil_agent.history import SQLiteChatHistory, get_or_create_session
    from langchain_core.messages import AIMessageChunk

    session_id = get_or_create_session(project, session)
    history = SQLiteChatHistory(session_id=session_id, project_id=project)
    agent, llm = build_agent(project)

    console.print(
        f"\n[bold]Civil Agent[/bold] — "
        f"Project: [cyan]{project}[/cyan]  "
        f"Session: [dim]{session_id[:8]}...[/dim]\n"
    )

    if question:
        _ask(question, agent, llm, history, console)
    else:
        console.print("Type [bold]exit[/bold] or [bold]quit[/bold] to end.\n")
        while True:
            try:
                q = console.input("[bold blue]You:[/bold blue] ").strip()
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Session ended.[/dim]")
                break
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                console.print("[dim]Session ended.[/dim]")
                break
            _ask(q, agent, llm, history, console)


def _ask(question: str, agent, llm, history, con) -> None:
    """Send one question to the agent, stream the response, update history."""
    from langchain_core.messages import AIMessageChunk
    from civil_agent.agent import TOOL_LABELS

    history.add_user_message(question)
    input_messages = history.messages  # includes the just-added HumanMessage

    con.print("\n[bold green]Agent:[/bold green] ", end="")

    full_response = ""
    tools_shown: set[str] = set()

    for chunk in agent.stream({"messages": input_messages}, stream_mode="messages"):
        # stream_mode="messages" yields (message_chunk, metadata) tuples
        msg, metadata = chunk
        node = metadata.get("langgraph_node", "")

        if node == "agent" and isinstance(msg, AIMessageChunk):
            # Show a one-time label when a tool call starts
            for tc in getattr(msg, "tool_calls", []):
                name = tc.get("name", "")
                if name and name not in tools_shown:
                    label = TOOL_LABELS.get(name, f"Using: {name}")
                    con.print(f"\n[dim italic][{label}...][/dim italic]")
                    tools_shown.add(name)

            # Stream text content
            if msg.content:
                print(msg.content, end="", flush=True)
                full_response += msg.content

    print()  # trailing newline after streamed response
    con.print()

    history.add_ai_message(full_response)

    if history.should_compact():
        con.print("[dim]Compacting conversation history...[/dim]")
        history.compact(llm)
        con.print("[dim]Done.[/dim]\n")


# ---------------------------------------------------------------------------
# Sessions command
# ---------------------------------------------------------------------------

@app.command()
def sessions(
    project: Optional[str] = typer.Option(None, "--project", "-p", help="Filter sessions by project ID."),
):
    """List conversation sessions and their message counts."""
    from datetime import datetime
    from rich.table import Table
    from civil_agent.history import list_sessions

    rows = list_sessions(project_id=project)

    if not rows:
        msg = f"No sessions found for project [cyan]{project}[/cyan]." if project else "No sessions found."
        console.print(msg)
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Session ID", style="dim", max_width=38)
    table.add_column("Project")
    table.add_column("Messages", justify="right")
    table.add_column("Last Active")
    table.add_column("Compacted", justify="center")

    for r in rows:
        last_active = datetime.fromtimestamp(r["last_active"]).strftime("%Y-%m-%d %H:%M")
        compacted = "[green]yes[/green]" if r["is_compacted"] else "no"
        table.add_row(
            r["session_id"],
            r["project_id"],
            str(r["message_count"]),
            last_active,
            compacted,
        )

    console.print(table)


if __name__ == "__main__":
    app()
