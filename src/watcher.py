"""Background folder watcher that automatically indexes dropped PDFs."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from src.config import settings
from src.ingestion import DocumentStore

logger = logging.getLogger(__name__)


class _PDFEventHandler(FileSystemEventHandler):
    """Debounced watchdog handler for PDF creation, modification, and deletion."""

    def __init__(
        self,
        store: DocumentStore,
        on_event: Callable[[str], None] | None = None,
        debounce_seconds: float = 1.0,
    ) -> None:
        self._store = store
        self._on_event = on_event
        self._debounce_seconds = debounce_seconds
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def _is_pdf(self, path_str: str) -> bool:
        return Path(path_str).suffix.lower() == ".pdf"

    def _schedule(self, path_str: str, action: str) -> None:
        with self._lock:
            existing = self._timers.pop(path_str, None)
            if existing:
                existing.cancel()
            timer = threading.Timer(
                self._debounce_seconds,
                self._execute,
                args=(Path(path_str), action),
            )
            timer.daemon = True
            self._timers[path_str] = timer
            timer.start()

    def _execute(self, path: Path, action: str) -> None:
        with self._lock:
            self._timers.pop(str(path), None)

        try:
            if action == "delete":
                if self._store.remove_file(path):
                    self._notify(f"Removed from knowledge base: {path.name}")
            else:
                # Wait briefly if file is still being written
                for _ in range(5):
                    try:
                        res = self._store.ingest_file(path)
                        if res.get("status") == "indexed":
                            self._notify(
                                f"Learned new PDF: {res['source']} "
                                f"({res['pages']} pages, {res['chunks']} chunks)"
                            )
                        break
                    except PermissionError:
                        time.sleep(0.5)
        except Exception as exc:
            logger.exception("Watcher error for %s: %s", path, exc)

    def _notify(self, message: str) -> None:
        logger.info(message)
        if self._on_event:
            self._on_event(message)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._is_pdf(event.src_path):
            self._schedule(event.src_path, "upsert")

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._is_pdf(event.src_path):
            self._schedule(event.src_path, "upsert")

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._is_pdf(event.src_path):
            self._schedule(event.src_path, "delete")

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            if self._is_pdf(event.src_path):
                self._schedule(event.src_path, "delete")
            if self._is_pdf(event.dest_path):
                self._schedule(event.dest_path, "upsert")


class FolderWatcher:
    """Manages the background watchdog observer for the documents directory."""

    def __init__(
        self,
        store: DocumentStore,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self._store = store
        self._handler = _PDFEventHandler(store, on_event=on_event)
        self._observer = Observer()

    def start(self) -> None:
        """Perform initial sync and start watching the documents folder."""
        settings.ensure_directories()
        self._store.sync_all()
        self._observer.schedule(
            self._handler,
            str(settings.documents_dir),
            recursive=True,
        )
        self._observer.start()
        logger.info("Watching folder for PDFs: %s", settings.documents_dir.resolve())

    def stop(self) -> None:
        """Stop the background observer."""
        self._observer.stop()
        self._observer.join(timeout=5)
