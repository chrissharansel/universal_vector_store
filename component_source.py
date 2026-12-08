"""
Optional source: index attachments stored as BLOBs in the PMS reusable-component
tables, enriched with the component header metadata.

  <COMPONENT_SCHEMA>.DOY_PMS_REUSABLE_COMP_DET  (UPLOAD_DOCUMENT BLOB, FILE_NAME, MIME_TYPE ...)
  <COMPONENT_SCHEMA>.DOY_PMS_REUSABLE_COMPONENTS (NAME, DESCRIPTION, MODULE, KEYWORDS ...)

Two kinds of UVS documents are produced:
  COMPONENT_ATTACHMENT  one per detail row with a non-empty BLOB
                        source_key = COMPONENT_DET:<component_detail_id>
  COMPONENT_META        one per component, built from its descriptive columns, so a
                        search can match a component even when its files are code
                        source_key = COMPONENT_META:<component_id>

The connecting user needs SELECT on both tables. Nothing is written to them.
"""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Callable

from config import ComponentSourceConfig
from document_ingestion import DocumentIngestor
from models import ExtractedDocument, IngestionResult, Segment

log = logging.getLogger(__name__)

_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_$#]{0,127}$")

META_FIELDS = [
    ("NAME", "Component name"), ("DESCRIPTION", "Description"), ("TYPE", "Type"),
    ("MODULE", "Module"), ("CATEGORY", "Category"), ("KEYWORDS", "Keywords"),
    ("COMPLEXITY", "Complexity"), ("BENEFIT", "Benefit"), ("AFFECTED_PARTIES", "Affected parties"),
    ("REMARKS", "Remarks"), ("USER_COMMENTS", "User comments"),
]


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"Invalid Oracle identifier: {name!r}")
    return name.upper()


class ComponentSource:
    def __init__(self, store, ingestor: DocumentIngestor, config: ComponentSourceConfig | None = None, source_db=None):
        # `store` is the destination vector DB; `source_db` is read-only source DB.
        self.store = store
        self.source_db = source_db or store
        self.ingestor = ingestor
        self.cfg = config or ComponentSourceConfig()
        schema = _ident(self.cfg.schema)
        self.header = f"{schema}.{_ident(self.cfg.header_table)}"
        self.detail = f"{schema}.{_ident(self.cfg.detail_table)}"

    # ------------------------------------------------------------------ #
    def _where(self, component_id, header_status, detail_status, alias_h="h"):
        clauses, params = [], {}
        if component_id is not None:
            clauses.append(f"{alias_h}.component_id = :cid")
            params["cid"] = int(component_id)
        if header_status:
            clauses.append(f"{alias_h}.status = :hst")
            params["hst"] = header_status
        if detail_status:
            clauses.append("d.status = :dst")
            params["dst"] = detail_status
        return clauses, params

    def list_attachments(self, component_id=None, header_status=None, detail_status=None) -> list[dict]:
        clauses, params = self._where(component_id, header_status, detail_status)
        where = " AND ".join(["d.upload_document IS NOT NULL", "DBMS_LOB.GETLENGTH(d.upload_document) > 0"]
                             + clauses)
        sql = f"""
            SELECT ROWIDTOCHAR(d.ROWID), d.component_detail_id, d.component_id, d.file_name, d.mime_type,
                   d.attachment_type, d.status, DBMS_LOB.GETLENGTH(d.upload_document),
                   h.name, h.type, h.module, h.keywords, h.status, h.category, h.complexity,
                   h.project_id, h.best_component, d.updated_date, d.created_date
              FROM {self.detail} d
              JOIN {self.header} h ON h.component_id = d.component_id
             WHERE {where}
             ORDER BY d.component_id, d.component_detail_id"""
        cols = ["row_id", "component_detail_id", "component_id", "file_name", "mime_type", "attachment_type",
                "detail_status", "blob_size", "component_name", "component_type", "module", "keywords",
                "component_status", "category", "complexity", "project_id", "best_component",
                "updated_date", "created_date"]
        with self.source_db.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def _read_blob(self, row_id: str) -> bytes:
        with self.source_db.connection() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT upload_document FROM {self.detail} WHERE ROWID = CHARTOROWID(:r)", r=row_id)
            row = cur.fetchone()
        if not row or row[0] is None:
            return b""
        data = row[0]
        return data.read() if hasattr(data, "read") else bytes(data)

    def list_components(self, component_id=None, header_status=None) -> list[dict]:
        clauses, params = self._where(component_id, header_status, None)
        cols = ["COMPONENT_ID", "PROJECT_ID", "STATUS"] + [f for f, _ in META_FIELDS]
        sql = (f"SELECT {', '.join('h.' + c for c in cols)} FROM {self.header} h"
               + (f" WHERE {' AND '.join(clauses)}" if clauses else "") + " ORDER BY h.component_id")
        with self.source_db.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(zip([c.lower() for c in cols], r)) for r in cur.fetchall()]

    # ------------------------------------------------------------------ #
    def ingest(self, component_id=None, header_status=None, detail_status=None, include_meta=True,
               force=False, prune=False,
               progress: Callable[[IngestionResult, int], None] | None = None) -> list[IngestionResult]:
        results: list[IngestionResult] = []
        seen_keys: set[str] = set()
        n = 0

        if include_meta:
            for comp in self.list_components(component_id, header_status):
                n += 1
                res = self._ingest_meta(comp, force)
                seen_keys.add(res.source)
                results.append(res)
                if progress:
                    progress(res, n)

        rows = self.list_attachments(component_id, header_status, detail_status)
        log.info("Found %d component attachment(s) to check", len(rows))
        for row in rows:
            n += 1
            key = (f"COMPONENT_DET:{row['component_detail_id']}" if row["component_detail_id"] is not None
                   else f"COMPONENT_DET:ROWID:{row['row_id']}")
            seen_keys.add(key)
            try:
                data = self._read_blob(row["row_id"])
            except Exception as exc:  # noqa: BLE001
                res = IngestionResult(key, "FAILED", message=f"Could not read BLOB: {exc}")
            else:
                meta = {k: v for k, v in row.items() if k not in ("row_id", "blob_size") and v is not None}
                meta["source_table"] = self.detail
                res = self.ingestor.ingest_bytes(
                    data, row["file_name"] or f"component_{row['component_id']}",
                    source_key=key, source_type="COMPONENT_ATTACHMENT", mime_type=row["mime_type"],
                    component_id=row["component_id"], component_detail_id=row["component_detail_id"],
                    metadata=meta, hash_salt=f"COMP:{row['component_id']}:".encode(), force=force)
            results.append(res)
            if progress:
                progress(res, n)

        if prune and component_id is None and not header_status and not detail_status:
            results.extend(self._prune(seen_keys, include_meta))
        return results

    def _ingest_meta(self, comp: dict, force: bool) -> IngestionResult:
        lines = []
        for field, label in META_FIELDS:
            val = comp.get(field.lower())
            if val is not None and str(val).strip():
                lines.append(f"{label}: {str(val).strip()}")
        key = f"COMPONENT_META:{comp['component_id']}"
        if not lines:
            return IngestionResult(key, "SKIPPED_DUPLICATE", message="No descriptive text")
        text = "\n".join(lines)
        name = (comp.get("name") or f"Component {comp['component_id']}")
        doc = ExtractedDocument(
            file_name=f"{name[:200]} (component {comp['component_id']})", file_type="component",
            segments=[Segment(text, {"section_heading": name[:200]})])
        content_hash = hashlib.sha256(f"COMPONENT_META:{comp['component_id']}\n{text}".encode()).hexdigest()
        meta = {"component_name": comp.get("name"), "module": comp.get("module"), "type": comp.get("type"),
                "category": comp.get("category"), "keywords": comp.get("keywords"),
                "component_status": comp.get("status"), "project_id": comp.get("project_id"),
                "source_table": self.header}
        return self.ingestor.ingest_extracted(
            doc, source_key=key, source_type="COMPONENT_META", content_hash=content_hash,
            component_id=comp["component_id"], metadata={k: v for k, v in meta.items() if v is not None},
            force=force)

    def _prune(self, seen_keys: set[str], include_meta: bool) -> list[IngestionResult]:
        """Remove UVS documents whose source component rows no longer exist."""
        types = ["COMPONENT_ATTACHMENT"] + (["COMPONENT_META"] if include_meta else [])
        out = []
        for st in types:
            for doc in self.store.list_documents(source_type=st, limit=1_000_000):
                if doc.source_key not in seen_keys:
                    self.store.delete_document(doc.doc_id)
                    out.append(IngestionResult(doc.source_key, "DELETED", doc_id=doc.doc_id,
                                               message="Source row no longer exists"))
                    log.info("Pruned doc %s (%s)", doc.doc_id, doc.source_key)
        return out
