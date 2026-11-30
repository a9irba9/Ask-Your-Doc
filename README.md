# Ask Your Doc

A local-first, production-grade **Retrieval-Augmented Generation (RAG)** system for querying PDF documents. Drop any PDF into the `documents/` folder and it is automatically parsed, embedded locally into ChromaDB, and made available for grounded Q&A via **Groq** (`openai/gpt-oss-120b`).

---

## Architecture & Workflow

```
documents/*.pdf
   │
   ▼  (1. Watchdog detects new / modified / deleted PDFs)
src/watcher.py (FolderWatcher)
   │
   ▼  (2. Parse text via PyMuPDF; parallel RapidOCR fallback for scanned PDFs)
src/ingestion.py (DocumentStore)
   │
   ▼  (3. Chunk & embed locally with all-MiniLM-L6-v2 -> ChromaDB + manifest.json)
data/chroma_db/
   │
   ▼  (4. On user question: embed query locally, retrieve top-K relevant chunks)
src/rag.py (RAGEngine)
   │
   ▼  (5. Send only top-K chunks + question to Groq -> grounded answer with citations)
CLI (src/cli.py)  |  Web UI & REST API (src/api.py)
```

### Step-by-Step Flow
1. **Folder Watching**: `FolderWatcher` ([src/watcher.py](src/watcher.py)) monitors `documents/` recursively with a 1-second debounce so large files finish copying before indexing begins.
2. **Parsing & OCR**: `DocumentStore` ([src/ingestion.py](src/ingestion.py)) extracts embedded text page-by-page using PyMuPDF (`pymupdf`). If a page has no embedded text (e.g., scanned or rasterized PDFs), it automatically falls back to parallel `RapidOCR` (`ThreadPoolExecutor`, 120 DPI).
3. **Chunking & Local Vector Storage**: Text is split into overlapping chunks (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`) and embedded **locally** using ChromaDB's `all-MiniLM-L6-v2` ONNX model. A SHA-256 manifest (`data/manifest.json`) tracks indexed files so unchanged PDFs are skipped on restart.
4. **Retrieval**: When you ask a question, `RAGEngine.retrieve()` ([src/rag.py](src/rag.py)) embeds the question locally and fetches the top `TOP_K=5` most relevant chunks within `MAX_DISTANCE=1.5`.
5. **Generation**: Only the deduplicated top-K chunks (capped at `MAX_CONTEXT_CHARS=12000`) and recent chat history (`MAX_HISTORY_TURNS=4`) are sent to Groq (`openai/gpt-oss-120b`), which answers with inline `[filename, p. X]` citations.

---

## Pros & Limitations

### Pros
- **Zero-effort ingestion**: Just drop PDFs into `documents/`—no manual upload step required.
- **Privacy-friendly indexing**: All parsing, OCR, chunking, and vector embeddings run 100% locally. Only the top-K relevant excerpts for a given question are sent to Groq.
- **Handles scanned/image PDFs**: Automatic parallel OCR fallback extracts text from image-only PDFs without requiring external Tesseract installation.
- **Incremental & idempotent**: SHA-256 tracking avoids re-indexing unchanged files; modifying or deleting a PDF automatically updates or removes its vectors.
- **Token-budgeted for Groq**: Context capping (`12,000` chars) and history trimming prevent hitting Groq TPM/request-size limits even on 100+ page documents.
- **Dual interface**: Includes both a Rich terminal CLI and a FastAPI web UI + REST API.

### Limitations
- **PDF-only**: Currently indexes `.pdf` files only (`.docx`, `.txt`, `.md`, etc. are not supported yet).
- **CPU OCR speed on huge scanned PDFs**: While parallelized, OCR on 100+ page image-only PDFs still takes noticeable CPU time on the first index.
- **No table/layout-aware chunking**: Complex multi-column layouts or dense financial tables are flattened to plain text, which can occasionally split related cells across chunks.
- **Requires internet & Groq API key**: Generation depends on the Groq API (`GROQ_API_KEY`).

---

## User Guide

### 1. Prerequisites
- Python 3.10+ (already configured in `venv/`)
- A [Groq API key](https://console.groq.com/)

### 2. Configure `.env`
Open `.env` in the project root and add your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

### 3. Add Your PDFs
Drop any `.pdf` files (including into subfolders) inside:
```
documents/
```
They will be indexed automatically on startup and whenever new files are added while running.

### 4. Run the Application

**Option A — Interactive Terminal CLI:**
```powershell
.\venv\Scripts\python.exe main.py
```
CLI Commands:
- `/docs` — List all indexed PDFs, page counts, and chunk counts
- `/reindex` — Force a full re-index of `documents/`
- `/clear` — Clear conversation history
- `/exit` — Quit

**Option B — Web UI & REST API:**
```powershell
.\venv\Scripts\python.exe main.py --serve
```
Open `http://127.0.0.1:8000` in your browser to chat with your PDFs.

REST API Endpoints:
- `GET /health` — Server status, active model, document & chunk counts
- `GET /documents` — List indexed PDFs
- `POST /upload` — Upload a `.pdf` file (`multipart/form-data`) directly into `documents/` and index it
- `POST /reindex?force=false` — Trigger folder sync
- `POST /ask` — JSON body: `{"question": "...", "source_filter": null, "history": []}`

### 5. Configuration Reference (`.env`)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model |
| `DOCUMENTS_DIR` | `documents` | Folder watched for PDFs |
| `CHROMA_DIR` | `data/chroma_db` | Persistent vector database path |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between adjacent chunks |
| `TOP_K` | `5` | Number of chunks retrieved per query |
| `MAX_CONTEXT_CHARS` | `12000` | Max context characters sent to Groq |
| `MAX_HISTORY_TURNS` | `4` | Max prior messages kept in context |
| `MAX_TOKENS` | `1024` | Max output tokens per Groq response |
