#!/usr/bin/env python3
"""
Universal Vector Store - command-line entry point.

  python main.py init-db                         create UVS_* tables in Oracle 19c
  python main.py test-connection                 check Oracle + embedding settings
  python main.py ingest FILE [FILE ...]          ingest one or more files
  python main.py ingest-dir [DIR] [--no-recursive]
  python main.py ingest-components [--component-id N] [--no-meta] [--prune]
  python main.py search "query" [-k 5] [--threshold 0.3] [--file-type pdf]
  python main.py search --interactive
  python main.py status [DOC_ID]
  python main.py list [--status FAILED] [--name invoice]
  python main.py show DOC_ID [--chunks]
  python main.py delete DOC_ID [DOC_ID ...] [--yes]
  python main.py menu                            interactive menu (also when run with no args)
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from config import BASE_DIR, get_config
from logging_setup import setup_logging

STATUS_ICONS = {"COMPLETED": "+", "UPDATED": "~", "SKIPPED_DUPLICATE": "=", "FAILED": "!",
                "UNSUPPORTED": "?", "DELETED": "-"}


# --------------------------------------------------------------------------- #
class App:
    """Lazily builds the store / embedder so commands only pay for what they use."""

    def __init__(self):
        self.cfg = get_config()
        for d in (self.cfg.upload_dir, self.cfg.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        setup_logging(self.cfg.log_level, self.cfg.log_dir)
        self._store = self._source_store = self._embedder = self._ingestor = self._search = None

    @property
    def store(self):
        if self._store is None:
            from oracle_vector_store import OracleVectorStore
            self._store = OracleVectorStore(self.cfg.oracle)
        return self._store

    @property
    def source_store(self):
        if self._source_store is None:
            from oracle_vector_store import OracleVectorStore
            self._source_store = OracleVectorStore(self.cfg.read_oracle)
        return self._source_store

    @property
    def embedder(self):
        if self._embedder is None:
            from embedding_service import EmbeddingService
            self._embedder = EmbeddingService(self.cfg.embedding)
        return self._embedder

    @property
    def ingestor(self):
        if self._ingestor is None:
            from document_ingestion import DocumentIngestor
            self._ingestor = DocumentIngestor(self.store, self.embedder, self.cfg)
        return self._ingestor

    @property
    def searcher(self):
        if self._search is None:
            from vector_search import VectorSearch
            self._search = VectorSearch(self.store, self.embedder, self.cfg.search)
        return self._search

    def close(self):
        if self._store is not None:
            self._store.close()
        if self._source_store is not None:
            self._source_store.close()


# --------------------------------------------------------------------------- #
def _print_progress(res, n):
    icon = STATUS_ICONS.get(res.status, " ")
    detail = f"doc {res.doc_id}, {res.chunk_count} chunks" if res.status in ("COMPLETED", "UPDATED") else res.message
    src = res.source
    name = Path(src).name if ("/" in src or "\\" in src) and not src.startswith("COMPONENT_") else src
    print(f"[{icon}] {n:>4}  {res.status:<17} {name}  ({detail})")


def _summary(results):
    counts = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    chunks = sum(r.chunk_count for r in results)
    print("\nSummary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f", chunks={chunks}")
    return 1 if counts.get("FAILED") else 0


def _print_results(results):
    from vector_search import format_reference
    if not results:
        print("No matching chunks.")
        return
    for i, r in enumerate(results, 1):
        print(f"\n#{i}  score={r.score:.4f}  doc={r.doc_id}  chunk={r.chunk_index}")
        print(f"    {format_reference(r)}")
        if r.file_path:
            print(f"    {r.file_path}")
        snippet = r.text if len(r.text) <= 700 else r.text[:700] + " ..."
        print(textwrap.indent(snippet, "    | "))


def _fmt_date(d):
    return d.strftime("%Y-%m-%d %H:%M") if d else "-"


# --------------------------------------------------------------------------- #
def cmd_init_db(app, args):
    sql = Path(args.sql or BASE_DIR / "create_tables.sql")
    for line in app.store.init_schema(sql):
        print(line)
    print("Schema ready.")
    return 0


def cmd_test_connection(app, args):
    rc = 0
    try:
        info = app.store.test_connection()
        print(f"Oracle    OK   {info['banner']}")
        print(f"          schema={info['schema']} thin_mode={info['thin_mode']} "
              f"tables_present={info['tables_present']}")
        if not info["tables_present"]:
            print("          Run: python main.py init-db")
    except Exception as exc:  # noqa: BLE001
        print(f"Oracle    FAIL {exc}")
        rc = 1
    try:
        source_info = app.source_store.test_connection()
        print(f"Source DB OK   {source_info['banner']}")
        print(f"              schema={source_info['schema']} (read-only source)")
    except Exception as exc:  # noqa: BLE001
        print(f"Source DB FAIL {exc}")
        rc = 1
    if not args.skip_embedding:
        try:
            dim = app.embedder.dimension
            print(f"Embedding OK   {app.embedder.model_name} (dim {dim})")
        except Exception as exc:  # noqa: BLE001
            print(f"Embedding FAIL {exc}")
            rc = 1
    return rc


def cmd_ingest(app, args):
    results = app.ingestor.ingest_paths(args.paths, recursive=not args.no_recursive, force=args.force,
                                        progress=_print_progress)
    if not results:
        print("No supported files found.")
        return 1
    return _summary(results)


def cmd_ingest_dir(app, args):
    directory = Path(args.directory or app.cfg.upload_dir)
    print(f"Scanning {directory} ({'recursive' if not args.no_recursive else 'top level only'})")
    results = app.ingestor.ingest_directory(directory, recursive=not args.no_recursive, force=args.force,
                                            progress=_print_progress)
    if not results:
        print("No supported files found.")
        return 1
    return _summary(results)


def cmd_ingest_components(app, args):
    from component_source import ComponentSource
    src = ComponentSource(app.store, app.ingestor, app.cfg.components, source_db=app.source_store)
    results = src.ingest(component_id=args.component_id, header_status=args.component_status,
                         detail_status=args.detail_status, include_meta=not args.no_meta,
                         force=args.force, prune=args.prune, progress=_print_progress)
    if not results:
        print("No components or attachments matched.")
        return 1
    return _summary(results)


def _filters_from_args(args):
    f = {}
    if getattr(args, "file_type", None):
        f["file_type"] = args.file_type
    if getattr(args, "component_id", None) is not None:
        f["component_id"] = args.component_id
    if getattr(args, "source_type", None):
        f["source_type"] = args.source_type.upper()
    if getattr(args, "doc", None):
        f["doc_ids"] = args.doc
    if getattr(args, "name", None):
        f["file_name_like"] = args.name
    return f or None


def cmd_search(app, args):
    from vector_search import SearchError
    filters = _filters_from_args(args)

    def run(q):
        try:
            res = app.searcher.search(q, top_k=args.top_k, threshold=args.threshold, filters=filters,
                                      max_per_document=args.max_per_doc)
        except SearchError as exc:
            print(f"Search error: {exc}")
            return 1
        if args.json:
            print(json.dumps([r.__dict__ for r in res], default=str, indent=2, ensure_ascii=False))
        else:
            _print_results(res)
        return 0

    if args.interactive or not args.query:
        print("Interactive search. Empty line or 'exit' to quit.")
        while True:
            try:
                q = input("\nquery> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("exit", "quit", "q"):
                break
            run(q)
        return 0
    return run(" ".join(args.query))


def cmd_status(app, args):
    if args.doc_id:
        return cmd_show(app, argparse.Namespace(doc_id=args.doc_id, chunks=False))
    s = app.store.status_summary()
    print("Documents by status:")
    if not s["by_status"]:
        print("  (none)")
    for st, v in sorted(s["by_status"].items()):
        print(f"  {st:<11} {v['documents']:>7} docs  {v['chunks']:>9} chunks")
    print("\nEmbedding models in store:")
    try:
        configured = app.embedder.model_name
    except Exception:  # noqa: BLE001  (e.g. API key missing - status should still work)
        configured = None
    for m in s["embedding_models"] or [{"model": "(none)", "dim": "-", "embeddings": 0}]:
        mark = "  <- configured" if m["model"] == configured else ""
        print(f"  {m['model']:<50} dim={m['dim']:<6} vectors={m['embeddings']}{mark}")
    failed = app.store.list_documents(status="FAILED", limit=10)
    if failed:
        print("\nRecent failures:")
        for d in failed:
            print(f"  doc {d.doc_id:<6} {d.file_name[:50]:<50} {(d.error_message or '')[:90]}")
    return 0


def cmd_list(app, args):
    docs = app.store.list_documents(status=args.status, source_type=args.source_type, name_like=args.name,
                                    limit=args.limit)
    if not docs:
        print("No documents.")
        return 0
    print(f"{'DOC_ID':>7}  {'STATUS':<10} {'TYPE':<10} {'CHUNKS':>6}  {'PROCESSED':<16}  NAME")
    for d in docs:
        print(f"{d.doc_id:>7}  {d.status:<10} {d.file_type:<10} {d.chunk_count:>6}  "
              f"{_fmt_date(d.processed_date):<16}  {d.file_name}")
    print(f"\n{len(docs)} document(s)")
    return 0


def cmd_show(app, args):
    d = app.store.get_document(args.doc_id)
    if not d:
        print(f"Document {args.doc_id} not found")
        return 1
    print(f"doc_id          {d.doc_id}\nfile_name       {d.file_name}\nsource          {d.source_type}  {d.source_key}"
          f"\nfile_type       {d.file_type}\nsize            {d.file_size}\nstatus          {d.status}"
          f"\nchunks          {d.chunk_count}\nmodel           {d.embedding_model} (dim {d.embedding_dim})"
          f"\nocr_used        {d.ocr_used}\ncreated         {_fmt_date(d.created_date)}"
          f"\nprocessed       {_fmt_date(d.processed_date)}\nhash            {d.content_hash}")
    if d.component_id is not None:
        print(f"component       {d.component_id} / detail {d.component_detail_id}")
    if d.error_message:
        print(f"error           {d.error_message}")
    if d.metadata:
        print("metadata        " + json.dumps(d.metadata, default=str)[:1000])
    if args.chunks:
        for c in app.store.get_chunks(d.doc_id):
            loc = {k: c[k] for k in ("page_number", "slide_number", "sheet_name", "section_heading") if c[k]}
            print(f"\n--- chunk {c['chunk_index']} {loc}")
            print(c["text"][:500] + (" ..." if len(c["text"]) > 500 else ""))
    return 0


def cmd_delete(app, args):
    rc = 0
    for doc_id in args.doc_ids:
        d = app.store.get_document(doc_id)
        if not d:
            print(f"Document {doc_id} not found")
            rc = 1
            continue
        if not args.yes:
            ans = input(f"Delete doc {doc_id} '{d.file_name}' and its {d.chunk_count} chunks/embeddings? [y/N] ")
            if ans.strip().lower() not in ("y", "yes"):
                print("  skipped")
                continue
        app.store.delete_document(doc_id)
        print(f"Deleted doc {doc_id} ({d.file_name})")
    return rc


def cmd_menu(app, _args):
    options = {
        "1": ("Ingest a file", lambda: cmd_ingest(app, argparse.Namespace(
            paths=[input("File path: ").strip().strip('"')], no_recursive=False, force=False))),
        "2": ("Ingest a directory", lambda: cmd_ingest_dir(app, argparse.Namespace(
            directory=input(f"Directory [{app.cfg.upload_dir}]: ").strip().strip('"') or None,
            no_recursive=False, force=False))),
        "3": ("Search", lambda: cmd_search(app, argparse.Namespace(
            query=None, interactive=True, top_k=None, threshold=None, json=False, max_per_doc=None,
            file_type=None, component_id=None, source_type=None, doc=None, name=None))),
        "4": ("Processing status", lambda: cmd_status(app, argparse.Namespace(doc_id=None))),
        "5": ("List documents", lambda: cmd_list(app, argparse.Namespace(
            status=None, source_type=None, name=None, limit=100))),
        "6": ("Delete a document", lambda: cmd_delete(app, argparse.Namespace(
            doc_ids=[int(input("Document ID: "))], yes=False))),
        "7": ("Ingest PMS component attachments", lambda: cmd_ingest_components(app, argparse.Namespace(
            component_id=None, component_status=None, detail_status=None, no_meta=False, force=False,
            prune=False))),
    }
    while True:
        print("\n=== Universal Vector Store ===")
        for k, (label, _) in options.items():
            print(f"  {k}. {label}")
        print("  0. Exit")
        choice = input("Choose: ").strip()
        if choice in ("0", "q", ""):
            return 0
        if choice in options:
            try:
                options[choice][1]()
            except Exception as exc:  # noqa: BLE001
                print(f"Error: {exc}")


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description="Universal document chunking & Oracle 19c vector store")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("init-db", help="Create UVS tables/sequences (skips existing)")
    s.add_argument("--sql", help="Path to DDL script (default create_tables.sql)")
    s.set_defaults(func=cmd_init_db)

    s = sub.add_parser("test-connection", help="Check Oracle connectivity and embedding provider")
    s.add_argument("--skip-embedding", action="store_true")
    s.set_defaults(func=cmd_test_connection)

    s = sub.add_parser("ingest", help="Ingest files and/or directories")
    s.add_argument("paths", nargs="+")
    s.add_argument("--no-recursive", action="store_true", help="Don't descend into sub-directories")
    s.add_argument("--force", action="store_true", help="Re-process even if already indexed")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("ingest-dir", help="Ingest every supported file in a directory (default uploads/)")
    s.add_argument("directory", nargs="?")
    s.add_argument("--no-recursive", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_ingest_dir)

    s = sub.add_parser("ingest-components", help="Ingest BLOB attachments from the PMS reusable-component tables")
    s.add_argument("--component-id", type=int)
    s.add_argument("--component-status", help="Only components with this DOY_PMS_REUSABLE_COMPONENTS.STATUS")
    s.add_argument("--detail-status", help="Only attachments with this DOY_PMS_REUSABLE_COMP_DET.STATUS")
    s.add_argument("--no-meta", action="store_true", help="Skip the per-component description documents")
    s.add_argument("--prune", action="store_true", help="Delete indexed components no longer in the source (full sync only)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_ingest_components)

    s = sub.add_parser("search", help="Semantic search")
    s.add_argument("query", nargs="*")
    s.add_argument("-k", "--top-k", type=int)
    s.add_argument("-t", "--threshold", type=float, help="Minimum cosine similarity (-1..1)")
    s.add_argument("--max-per-doc", type=int, help="Max results from one document (0 = unlimited)")
    s.add_argument("--file-type")
    s.add_argument("--component-id", type=int)
    s.add_argument("--source-type", choices=["FILE", "COMPONENT_ATTACHMENT", "COMPONENT_META",
                                             "file", "component_attachment", "component_meta"])
    s.add_argument("--doc", type=int, action="append", help="Restrict to document ID (repeatable)")
    s.add_argument("--name", help="Restrict to file names containing this text")
    s.add_argument("--json", action="store_true", help="Print results as JSON")
    s.add_argument("-i", "--interactive", action="store_true")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("status", help="Processing status summary, or one document")
    s.add_argument("doc_id", nargs="?", type=int)
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("list", help="List indexed documents")
    s.add_argument("--status", choices=["PENDING", "PROCESSING", "COMPLETED", "FAILED"], type=str.upper)
    s.add_argument("--source-type", type=str.upper)
    s.add_argument("--name")
    s.add_argument("--limit", type=int, default=200)
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("show", help="Show a document's details")
    s.add_argument("doc_id", type=int)
    s.add_argument("--chunks", action="store_true")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("delete", help="Delete documents with their chunks and embeddings")
    s.add_argument("doc_ids", nargs="+", type=int)
    s.add_argument("-y", "--yes", action="store_true", help="Don't ask for confirmation")
    s.set_defaults(func=cmd_delete)

    s = sub.add_parser("menu", help="Interactive menu")
    s.set_defaults(func=cmd_menu)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not getattr(args, "func", None):
        args.func = cmd_menu
    app = App()
    try:
        return args.func(app, args) or 0
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 130
    except Exception as exc:  # noqa: BLE001
        import logging
        logging.getLogger("main").error("%s: %s", type(exc).__name__, exc,
                                        exc_info=app.cfg.log_level.upper() == "DEBUG")
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
