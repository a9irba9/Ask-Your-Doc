"""Unified entry point for Ask Your Doc."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from src.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Your Doc — Local Ollama RAG System")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the FastAPI web UI and REST API instead of the interactive CLI.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Quiet noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)

    if args.serve:
        uvicorn.run("src.api:app", host=settings.host, port=settings.port, reload=False)
    else:
        from src.cli import run_cli

        run_cli()


if __name__ == "__main__":
    main()
