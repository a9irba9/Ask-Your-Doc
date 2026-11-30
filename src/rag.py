"""Retrieval-Augmented Generation (RAG) engine backed by ChromaDB and Groq."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from groq import Groq

from src.config import settings
from src.ingestion import DocumentStore

SYSTEM_PROMPT = """You are a precise, helpful document assistant.
Answer the user's question using ONLY the provided context excerpts from their PDF documents.
Always cite your sources inline using the format [filename, p. X].
If the provided context does not contain enough information to answer the question, say so clearly instead of guessing or making things up."""


@dataclass
class RetrievedChunk:
    """A single retrieved document chunk with metadata and similarity distance."""

    text: str
    source: str
    page: int
    distance: float


@dataclass
class AnswerResult:
    """Structured RAG response with answer text and cited chunks."""

    answer: str
    sources: list[RetrievedChunk]


class RAGEngine:
    """Coordinates semantic retrieval from DocumentStore and generation via Groq."""

    def __init__(self, store: DocumentStore) -> None:
        self._store = store
        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add your Groq API key to the .env file."
            )
        self._client = Groq(api_key=settings.groq_api_key)

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks from ChromaDB."""
        total = self._store.total_chunks()
        if total == 0:
            return []

        k = min(top_k or settings.top_k, total)
        where = {"source": source_filter} if source_filter else None

        results = self._store.collection.query(
            query_texts=[question],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist <= settings.max_distance:
                chunks.append(
                    RetrievedChunk(
                        text=doc,
                        source=str(meta.get("source", "unknown")),
                        page=int(meta.get("page", 0)),
                        distance=float(dist),
                    )
                )
        return chunks

    def _build_messages(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        context_blocks: list[str] = []
        used_chars = 0
        seen_texts: set[str] = set()

        for c in chunks:
            if c.text in seen_texts:
                continue
            seen_texts.add(c.text)
            block = f"[{c.source}, p. {c.page}]\n{c.text}"
            if used_chars + len(block) > settings.max_context_chars and context_blocks:
                break
            context_blocks.append(block)
            used_chars += len(block)

        context_str = "\n\n---\n\n".join(context_blocks)

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            for msg in history[-settings.max_history_turns :]:
                messages.append(
                    {
                        "role": msg["role"],
                        "content": msg["content"][:1500],
                    }
                )

        user_prompt = (
            f"Context from documents:\n{context_str}\n\n"
            f"Question: {question}"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        source_filter: str | None = None,
    ) -> AnswerResult:
        """Answer a question synchronously using retrieved PDF context."""
        chunks = self.retrieve(question, source_filter=source_filter)
        if not chunks:
            return AnswerResult(
                answer="I couldn't find any relevant information in the indexed PDFs. "
                "Make sure you've dropped your PDF files into the `documents/` folder.",
                sources=[],
            )

        messages = self._build_messages(question, chunks, history=history)
        response = self._client.chat.completions.create(
            model=settings.groq_model,
            messages=messages,
            max_tokens=settings.max_tokens,
            temperature=0.2,
        )
        answer = response.choices[0].message.content or ""
        return AnswerResult(answer=answer, sources=chunks)

    def ask_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        source_filter: str | None = None,
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        """Stream the answer tokens from Groq along with the retrieved chunks."""
        chunks = self.retrieve(question, source_filter=source_filter)
        if not chunks:
            def _empty() -> Iterator[str]:
                yield (
                    "I couldn't find any relevant information in the indexed PDFs. "
                    "Make sure you've dropped your PDF files into the `documents/` folder."
                )

            return _empty(), []

        messages = self._build_messages(question, chunks, history=history)
        stream = self._client.chat.completions.create(
            model=settings.groq_model,
            messages=messages,
            max_tokens=settings.max_tokens,
            temperature=0.2,
            stream=True,
        )

        def _token_gen() -> Iterator[str]:
            for part in stream:
                token = part.choices[0].delta.content or ""
                if token:
                    yield token

        return _token_gen(), chunks
