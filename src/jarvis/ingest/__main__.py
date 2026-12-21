"""Command-line ingestion for Offline JARVIS.

Usage:
    python -m jarvis.ingest samples/corpus_200
    python -m jarvis.ingest path/to/file.pdf --db /path/to/jarvis.db
    python -m jarvis.ingest samples/corpus_200 --recursive
"""
import argparse
import logging
import sys
from pathlib import Path

from .. import config
from ..audit import AuditLogger, configure_logging
from .pipeline import IngestionPipeline
from .store import DocumentStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m jarvis.ingest",
        description="Ingest a file or a folder of documents into the local SQLite registry.",
    )
    parser.add_argument("path", help="File or folder to ingest")
    parser.add_argument(
        "--db",
        default=None,
        help=f"SQLite registry path (default: {config.DB_PATH})",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also ingest files in subfolders",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()
    log = logging.getLogger("jarvis.ingest")
    target = Path(args.path)
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 2

    db_path = Path(args.db) if args.db else config.DB_PATH
    # With an explicit --db, keep the audit trail beside that database.
    audit = AuditLogger(db_path.parent / "audit.jsonl") if args.db else AuditLogger()
    log.info("cli ingest start source=%s db=%s audit_log=%s", target, db_path, audit.path)
    store = DocumentStore(db_path)
    pipeline = IngestionPipeline(store=store)

    if target.is_dir():
        report = pipeline.ingest_directory(target, recursive=args.recursive)
    else:
        report = pipeline.ingest_batch([target])

    print(f"Source: {target}")
    print(f"Database: {db_path}")
    print(f"Total: {report.total}")
    print(f"Ingested: {report.ingested}")
    print(f"Duplicates: {report.skipped_duplicates}")
    print(f"Failed: {report.failed}")
    print(f"Chunks: {report.total_chunks}")
    print(f"Elapsed: {report.elapsed_seconds:.3f} s")
    print(f"Registry now holds {store.count_documents()} documents and {store.count_chunks()} chunks")

    for result in report.results:
        if result.status == "failed":
            print(f"  failed: {result.filename}: {result.error}")

    status = "ok" if report.failed == 0 else ("error" if report.ingested == 0 and report.skipped_duplicates == 0 else "partial")
    audit.record(
        "ingest.batch",
        status=status,
        source=str(target),
        db_path=str(db_path),
        total=report.total,
        ingested=report.ingested,
        skipped_duplicates=report.skipped_duplicates,
        failed=report.failed,
        total_chunks=report.total_chunks,
        elapsed_ms=round(report.elapsed_seconds * 1000.0, 2),
        registry_documents=store.count_documents(),
        registry_chunks=store.count_chunks(),
    )
    log.info("cli ingest finished status=%s audit_log=%s", status, audit.path)

    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
