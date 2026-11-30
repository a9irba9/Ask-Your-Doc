"""FastAPI server and minimal web UI for Ask Your Doc."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.config import settings
from src.ingestion import DocumentStore
from src.rag import RAGEngine
from src.watcher import FolderWatcher

store = DocumentStore()
rag = RAGEngine(store)
watcher = FolderWatcher(store)


@asynccontextmanager
async def lifespan(_: FastAPI):
    watcher.start()
    try:
        yield
    finally:
        watcher.stop()


app = FastAPI(title="Ask Your Doc", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    source_filter: str | None = None
    history: list[dict[str, str]] | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": settings.groq_model,
        "documents": len(store.list_documents()),
        "chunks": store.total_chunks(),
    }


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    return {"documents": store.list_documents()}


@app.get("/progress")
def progress() -> dict[str, Any]:
    return store.get_progress()


@app.post("/reindex")
def reindex(force: bool = False) -> dict[str, Any]:
    return store.sync_all(force=force)


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    safe_name = Path(file.filename).name
    dest = settings.documents_dir / safe_name
    content = await file.read()
    dest.write_bytes(content)

    result = await asyncio.to_thread(store.ingest_file, dest, True)
    return {"filename": safe_name, **result}


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    result = rag.ask(req.question, history=req.history, source_filter=req.source_filter)
    return {
        "answer": result.answer,
        "sources": [
            {
                "source": s.source,
                "page": s.page,
                "distance": round(s.distance, 4),
                "excerpt": s.text[:250],
            }
            for s in result.sources
        ],
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Ask Your Doc</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }
    h1 { color: #38bdf8; margin-bottom: 0.25rem; }
    .sub { color: #94a3b8; font-size: 0.9rem; margin-bottom: 1.5rem; }
    #chat { background: #1e293b; border-radius: 10px; padding: 1rem; min-height: 360px; max-height: 60vh; overflow-y: auto; margin-bottom: 1rem; }
    .msg { margin-bottom: 1rem; line-height: 1.5; white-space: pre-wrap; }
    .user { color: #93c5fd; font-weight: 600; }
    .bot { color: #f1f5f9; }
    .sources { font-size: 0.8rem; color: #94a3b8; margin-top: 0.25rem; }
    form { display: flex; gap: 0.5rem; }
    .upload-bar { display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.75rem; }
    .upload-status { font-size: 0.85rem; color: #94a3b8; }
    #progressWrap { display: none; margin-bottom: 1rem; }
    .progress-label { font-size: 0.8rem; color: #38bdf8; margin-bottom: 0.25rem; }
    .progress-track { width: 100%; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; border: 1px solid #334155; }
    .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.25s ease; }
    input { flex: 1; padding: 0.75rem; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 1rem; }
    button { padding: 0.75rem 1.25rem; border-radius: 8px; border: none; background: #0284c7; color: white; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
  </style>
</head>
<body>
  <h1>Ask Your Doc</h1>
  <div class="sub">Upload PDFs below or drop them into <code>documents/</code>, then ask anything.</div>
  <div class="upload-bar">
    <input id="fileInput" type="file" accept=".pdf" />
    <button id="uploadBtn" type="button">Upload PDF</button>
    <span id="uploadStatus" class="upload-status"></span>
  </div>
  <div id="progressWrap">
    <div id="progressLabel" class="progress-label">Indexing...</div>
    <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
  </div>
  <div id="chat"></div>
  <form id="form">
    <input id="q" type="text" placeholder="Ask a question about your PDFs..." autocomplete="off" required />
    <button id="btn" type="submit">Ask</button>
  </form>
  <script>
    const chat = document.getElementById('chat');
    const form = document.getElementById('form');
    const qInput = document.getElementById('q');
    const btn = document.getElementById('btn');
    const fileInput = document.getElementById('fileInput');
    const uploadBtn = document.getElementById('uploadBtn');
    const uploadStatus = document.getElementById('uploadStatus');
    const progressWrap = document.getElementById('progressWrap');
    const progressLabel = document.getElementById('progressLabel');
    const progressFill = document.getElementById('progressFill');
    const history = [];

    let pollTimer = null;
    async function pollProgress() {
      try {
        const res = await fetch('/progress');
        const p = await res.json();
        if (p.active) {
          progressWrap.style.display = 'block';
          progressFill.style.width = p.percent + '%';
          progressLabel.textContent = `${p.stage.toUpperCase()}: ${p.file} (${p.percent}%)`;
          if (!pollTimer) pollTimer = setInterval(pollProgress, 500);
        } else {
          progressWrap.style.display = 'none';
          if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
        }
      } catch (_) {}
    }
    pollProgress();

    uploadBtn.addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) {
        uploadStatus.style.color = '#f87171';
        uploadStatus.textContent = '* Select a PDF first.';
        return;
      }
      uploadStatus.style.color = '#94a3b8';
      uploadBtn.disabled = true;
      uploadStatus.textContent = 'Uploading & indexing...';
      progressWrap.style.display = 'block';
      progressFill.style.width = '5%';
      progressLabel.style.color = '#38bdf8';
      progressLabel.textContent = `UPLOADING: ${file.name}...`;
      if (!pollTimer) pollTimer = setInterval(pollProgress, 300);
      try {
        const fd = new FormData();
        fd.append('file', file);
        const res = await fetch('/upload', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Upload failed');
        progressFill.style.width = '100%';
        progressLabel.style.color = '#4ade80';
        progressLabel.textContent = `DONE: ${data.filename} (100%)`;
        uploadStatus.textContent = `Indexed ${data.filename} (${data.pages || 0} pages, ${data.chunks || 0} chunks)`;
        fileInput.value = '';
      } catch (err) {
        progressWrap.style.display = 'none';
        uploadStatus.style.color = '#f87171';
        uploadStatus.textContent = 'Error: ' + err.message;
      } finally {
        if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
        uploadBtn.disabled = false;
      }
    });

    function append(cls, text, sources) {
      const div = document.createElement('div');
      div.className = 'msg ' + cls;
      div.textContent = text;
      if (sources && sources.length) {
        const s = document.createElement('div');
        s.className = 'sources';
        const uniq = [...new Set(sources.map(x => `${x.source} (p. ${x.page})`))];
        s.textContent = 'Sources: ' + uniq.join(', ');
        div.appendChild(s);
      }
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
    }

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const q = qInput.value.trim();
      if (!q) return;
      qInput.value = '';
      append('user', 'You: ' + q);
      btn.disabled = true;
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, history })
        });
        const data = await res.json();
        append('bot', data.answer, data.sources);
        history.push({ role: 'user', content: q }, { role: 'assistant', content: data.answer });
      } catch (err) {
        append('bot', 'Error: ' + err.message);
      } finally {
        btn.disabled = false;
        qInput.focus();
      }
    });
  </script>
</body>
</html>"""
