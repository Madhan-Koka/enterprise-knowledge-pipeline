"""Command-line interface for initializing schema, ingesting docs, querying, and stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from knowledge_pipeline.config import Settings
from knowledge_pipeline.db import create_repository
from knowledge_pipeline.embeddings import create_embedder
from knowledge_pipeline.pipeline import IngestionPipeline
from knowledge_pipeline.retrieval import RetrievalService


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ekp",
        description="Enterprise Data Ingestion & Knowledge Pipeline CLI",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to a .env file.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize database schema and indexes.")

    ingest_cmd = sub.add_parser("ingest", help="Ingest all supported documents in a directory.")
    ingest_cmd.add_argument("directory", help="Path to directory containing documents.")
    ingest_cmd.add_argument("--source", default="enterprise-docs", help="Logical source name.")
    ingest_cmd.add_argument("--no-recursive", action="store_true", help="Do not scan subdirectories.")
    ingest_cmd.add_argument("--no-redact-pii", action="store_true", help="Disable PII redaction.")

    query_cmd = sub.add_parser("query", help="Run a source-grounded retrieval query.")
    query_cmd.add_argument("text", help="Search query text.")
    query_cmd.add_argument("--mode", choices=["vector", "keyword", "hybrid"], default="hybrid")
    query_cmd.add_argument("--top-k", type=int, default=5)
    query_cmd.add_argument("--source", default=None, help="Filter by source name.")
    query_cmd.add_argument("--ext", default=None, help="Filter by file extension (e.g. .md).")
    query_cmd.add_argument("--json", action="store_true", help="Output raw JSON.")

    sub.add_parser("stats", help="Display analytics overview as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env(args.env_file)
    repo = create_repository(settings)
    repo.init_schema()

    try:
        if args.command == "init-db":
            print(json.dumps({"status": "initialized", "backend": repo.backend_name}, indent=2))
            return 0

        embedder = create_embedder(settings)

        if args.command == "ingest":
            pipeline = IngestionPipeline(repository=repo, embedder=embedder, settings=settings)
            run = pipeline.ingest_directory(
                directory_path=Path(args.directory),
                source_name=args.source,
                recursive=not args.no_recursive,
                redact_pii=not args.no_redact_pii,
            )
            print(json.dumps(run, indent=2))
            return 0 if run["status"] != "failed" else 1

        if args.command == "query":
            retriever = RetrievalService(repository=repo, embedder=embedder)
            result = retriever.query(
                query_text=args.text,
                mode=args.mode,
                top_k=args.top_k,
                source_name=args.source,
                file_extension=args.ext,
            )
            if args.json:
                print(result.model_dump_json(indent=2))
            else:
                print(f"\nQuery ({result.mode}, {result.latency_ms:.2f} ms):\n")
                print(result.answer)
                print()
            return 0

        if args.command == "stats":
            print(json.dumps(repo.get_analytics_overview(), indent=2))
            return 0

        return 1
    finally:
        repo.close()


if __name__ == "__main__":
    sys.exit(main())
