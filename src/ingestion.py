"""PDF parsing, chunking, and ChromaDB vector store management."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import pymupdf  # PyMuPDF

from src.config import settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "ask_your_doc"
BATCH_SIZE = 100


def _compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _normalize_text(text: str) -> str:
    """Clean extracted PDF text while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Try to break at a paragraph, newline, or sentence boundary
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


_ocr_engine = None


def _get_ocr():
    """Lazy-load RapidOCR only when a scanned PDF page is encountered."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _ocr_page(page: pymupdf.Page) -> str:
    """Render a PDF page to an image and extract text using RapidOCR."""
    pix = page.get_pixmap(dpi=120)
    img_bytes = pix.tobytes("png")
    ocr = _get_ocr()
    result, _ = ocr(img_bytes)
    if not result:
        return ""
    lines = [entry[1] for entry in result if len(entry) >= 2 and entry[1]]
    return _normalize_text("\n".join(lines))


def extract_pdf_pages(
    pdf_path: Path,
    on_progress: Any | None = None,
) -> list[tuple[int, str]]:
    """Extract (1-based page_number, cleaned_text) pairs from a PDF, with parallel OCR fallback."""
    pages: list[tuple[int, str]] = []
    ocr_needed: list[tuple[int, bytes]] = []

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            cleaned = _normalize_text(raw_text)
            if cleaned:
                pages.append((idx, cleaned))
            else:
                pix = page.get_pixmap(dpi=120)
                ocr_needed.append((idx, pix.tobytes("png")))
            if on_progress and (idx % 5 == 0 or idx == total_pages):
                on_progress("extracting", idx, total_pages)

    if ocr_needed:
        logger.info(
            "Running parallel OCR on %d/%d scanned pages of %s...",
            len(ocr_needed),
            total_pages,
            pdf_path.name,
        )
        if on_progress:
            on_progress("ocr", 0, len(ocr_needed))
        ocr = _get_ocr()
        max_workers = min(4, os.cpu_count() or 2)

        def _run_ocr(item: tuple[int, bytes]) -> tuple[int, str]:
            page_idx, img_bytes = item
            result, _ = ocr(img_bytes)
            if not result:
                return page_idx, ""
            lines = [entry[1] for entry in result if len(entry) >= 2 and entry[1]]
            return page_idx, _normalize_text("\n".join(lines))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for done_count, (page_idx, text) in enumerate(pool.map(_run_ocr, ocr_needed), start=1):
                if text:
                    pages.append((page_idx, text))
                if on_progress:
                    on_progress("ocr", done_count, len(ocr_needed))
                if done_count % 20 == 0 or done_count == len(ocr_needed):
                    logger.info("OCR progress (%s): %d/%d pages", pdf_path.name, done_count, len(ocr_needed))

        pages.sort(key=lambda x: x[0])

    return pages


class DocumentStore:
    """Thread-safe manager for PDF ingestion and ChromaDB persistence."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._manifest: dict[str, dict[str, Any]] = self._load_manifest()
        self._progress: dict[str, Any] = {
            "active": False,
            "file": "",
            "stage": "idle",
            "current": 0,
            "total": 0,
            "percent": 0,
        }

    def get_progress(self) -> dict[str, Any]:
        """Return a snapshot of the current indexing progress."""
        return dict(self._progress)

    def _set_progress(
        self,
        active: bool,
        file: str = "",
        stage: str = "idle",
        current: int = 0,
        total: int = 0,
    ) -> None:
        percent = int((current / total) * 100) if total > 0 else 0
        self._progress = {
            "active": active,
            "file": file,
            "stage": stage,
            "current": current,
            "total": total,
            "percent": min(percent, 100),
        }

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if settings.manifest_path.exists():
            try:
                return json.loads(settings.manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to load manifest, starting fresh: %s", exc)
        return {}

    def _save_manifest(self) -> None:
        settings.manifest_path.write_text(
            json.dumps(self._manifest, indent=2),
            encoding="utf-8",
        )

    def _source_key(self, pdf_path: Path) -> str:
        try:
            return str(pdf_path.resolve().relative_to(settings.documents_dir.resolve())).replace("\\", "/")
        except ValueError:
            return pdf_path.name

    @property
    def collection(self) -> chromadb.Collection:
        return self._collection

    def ingest_file(self, pdf_path: Path, force: bool = False) -> dict[str, Any]:
        """Parse, chunk, and index a single PDF file if new or modified."""
        if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
            return {"status": "skipped", "reason": "not a pdf"}

        source = self._source_key(pdf_path)
        file_hash = _compute_sha256(pdf_path)

        with self._lock:
            existing = self._manifest.get(source)
            if not force and existing and existing.get("hash") == file_hash:
                return {"status": "unchanged", "source": source}

            logger.info("Indexing PDF: %s", source)
            self._set_progress(True, source, "extracting", 0, 1)
            pages = extract_pdf_pages(
                pdf_path,
                on_progress=lambda stage, cur, tot: self._set_progress(True, source, stage, cur, tot),
            )
            if not pages:
                logger.warning("No extractable text found in %s", source)
                self._set_progress(False)
                return {"status": "empty", "source": source}

            # Remove any stale chunks for this source before upserting
            self._collection.delete(where={"source": source})

            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []

            for page_num, page_text in pages:
                chunks = chunk_text(page_text, settings.chunk_size, settings.chunk_overlap)
                for chunk_idx, chunk in enumerate(chunks):
                    chunk_id = f"{file_hash[:12]}_p{page_num}_c{chunk_idx}"
                    ids.append(chunk_id)
                    documents.append(chunk)
                    metadatas.append(
                        {
                            "source": source,
                            "page": page_num,
                            "chunk": chunk_idx,
                        }
                    )

            total_batches = max(1, (len(ids) + BATCH_SIZE - 1) // BATCH_SIZE)
            for batch_idx, i in enumerate(range(0, len(ids), BATCH_SIZE), start=1):
                self._set_progress(True, source, "embedding", batch_idx, total_batches)
                self._collection.upsert(
                    ids=ids[i : i + BATCH_SIZE],
                    documents=documents[i : i + BATCH_SIZE],
                    metadatas=metadatas[i : i + BATCH_SIZE],
                )

            self._manifest[source] = {
                "hash": file_hash,
                "pages": len(pages),
                "chunks": len(ids),
                "indexed_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_manifest()
            self._set_progress(False)
            logger.info("Indexed %s (%d pages, %d chunks)", source, len(pages), len(ids))
            return {"status": "indexed", "source": source, "pages": len(pages), "chunks": len(ids)}

    def remove_file(self, pdf_path: Path) -> bool:
        """Remove a deleted PDF's chunks from ChromaDB and manifest."""
        source = self._source_key(pdf_path)
        with self._lock:
            if source not in self._manifest:
                return False
            self._collection.delete(where={"source": source})
            del self._manifest[source]
            self._save_manifest()
            logger.info("Removed deleted PDF from index: %s", source)
            return True

    def sync_all(self, force: bool = False) -> dict[str, Any]:
        """Synchronize the documents folder with the vector store."""
        settings.ensure_directories()
        pdf_files = sorted(settings.documents_dir.rglob("*.pdf"))
        current_sources = {self._source_key(p) for p in pdf_files}

        removed: list[str] = []
        with self._lock:
            stale_sources = [s for s in self._manifest if s not in current_sources]
        for source in stale_sources:
            if self.remove_file(settings.documents_dir / source):
                removed.append(source)

        indexed: list[str] = []
        unchanged: list[str] = []
        errors: list[dict[str, str]] = []

        for pdf_path in pdf_files:
            try:
                res = self.ingest_file(pdf_path, force=force)
                if res["status"] == "indexed":
                    indexed.append(res["source"])
                elif res["status"] == "unchanged":
                    unchanged.append(res["source"])
            except Exception as exc:
                logger.exception("Failed to ingest %s", pdf_path)
                errors.append({"source": str(pdf_path), "error": str(exc)})

        return {
            "indexed": indexed,
            "unchanged": unchanged,
            "removed": removed,
            "errors": errors,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata for all currently indexed documents."""
        with self._lock:
            return [
                {"source": source, **meta}
                for source, meta in sorted(self._manifest.items())
            ]

    def total_chunks(self) -> int:
        """Return total number of chunks in the vector store."""
        return self._collection.count()
