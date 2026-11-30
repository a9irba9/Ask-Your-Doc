"""Interactive Rich CLI for Ask Your Doc."""

from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.config import settings
from src.ingestion import DocumentStore
from src.rag import RAGEngine
from src.watcher import FolderWatcher

console = Console()


def _print_docs(store: DocumentStore) -> None:
    docs = store.list_documents()
    if not docs:
        console.print(
            f"[yellow]No PDFs indexed yet. Drop PDFs into:[/yellow] {settings.documents_dir.resolve()}"
        )
        return

    table = Table(title="Indexed PDFs", show_lines=False)
    table.add_column("File", style="cyan")
    table.add_column("Pages", justify="right")
    table.add_column("Chunks", justify="right")
    for doc in docs:
        table.add_row(doc["source"], str(doc["pages"]), str(doc["chunks"]))
    console.print(table)


def run_cli() -> None:
    """Start the folder watcher and interactive Q&A loop."""
    store = DocumentStore()
    rag = RAGEngine(store)
    watcher = FolderWatcher(
        store,
        on_event=lambda msg: console.print(f"\n[green]● {msg}[/green]"),
    )
    watcher.start()

    console.print(
        Panel.fit(
            f"[bold cyan]Ask Your Doc[/bold cyan]  |  Model: [green]{settings.groq_model}[/green]\n"
            f"Drop PDFs into: [yellow]{settings.documents_dir.resolve()}[/yellow]\n"
            "Commands: [bold]/docs[/bold] (list PDFs), [bold]/reindex[/bold], [bold]/clear[/bold], [bold]/exit[/bold]",
            border_style="cyan",
        )
    )
    _print_docs(store)

    history: list[dict[str, str]] = []

    try:
        while True:
            try:
                question = console.input("\n[bold blue]You>[/bold blue] ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not question:
                continue
            if question.lower() in {"/exit", "/quit", "exit", "quit"}:
                break
            if question.lower() == "/docs":
                _print_docs(store)
                continue
            if question.lower() == "/reindex":
                res = store.sync_all(force=True)
                console.print(f"[green]Re-indexed {len(res['indexed'])} PDF(s).[/green]")
                continue
            if question.lower() == "/clear":
                history.clear()
                console.print("[dim]Conversation history cleared.[/dim]")
                continue

            with console.status("[cyan]Thinking...[/cyan]", spinner="dots"):
                result = rag.ask(question, history=history)

            console.print("\n[bold green]Assistant>[/bold green]")
            console.print(Markdown(result.answer))

            if result.sources:
                unique_sources = sorted({f"{s.source} (p. {s.page})" for s in result.sources})
                console.print(f"[dim]Sources: {', '.join(unique_sources)}[/dim]")

            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": result.answer})
    finally:
        watcher.stop()
        console.print("[dim]Goodbye![/dim]")
