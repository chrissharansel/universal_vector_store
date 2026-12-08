"""
Oracle Database 19c persistence for documents, chunks and embeddings.

Embeddings are stored as BLOBs (float32, little-endian, L2-normalised). No native
VECTOR type or 23ai features are used. Cosine similarity is computed in Python
(see vector_search.py); this module only streams vectors out efficiently.
"""
from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from config import OracleConfig
from models import Chunk

log = logging.getLogger(__name__)

try:
    import oracledb
    # Return CLOBs as str and BLOBs as bytes directly: far faster than LOB locators
    oracledb.defaults.fetch_lobs = False
except ImportError:  # allows unit tests without the driver
    oracledb = None


class VectorStoreError(Exception):
    pass


class DuplicateDocumentError(VectorStoreError):
    pass


@dataclass
class DocumentRecord:
    doc_id: int
    source_key: str
    source_type: str
    file_name: str
    file_path: str | None
    file_type: str
    content_hash: str
    status: str
    chunk_count: int
    embedding_model: str | None
    embedding_dim: int | None
    error_message: str | None = None
    component_id: int | None = None
    component_detail_id: int | None = None
    file_size: int | None = None
    ocr_used: str = "N"
    created_date: Any = None
    updated_date: Any = None
    processed_date: Any = None
    metadata: dict | None = None


_DOC_COLUMNS = (
    "doc_id, source_key, source_type, file_name, file_path, file_type, "
    "content_hash, status, chunk_count, embedding_model, embedding_dim, "
    "error_message, component_id, component_detail_id, file_size, ocr_used, "
    "created_date, updated_date, processed_date, metadata"
)


def _from_json(value: Any, default: Any = None) -> Any:
    """
    Accept Oracle JSON values returned as Python objects or serialized text.

    Oracle may return JSON columns as dictionaries/lists instead of strings.
    json.loads() only accepts strings, bytes or bytearrays, so we check the
    incoming value before attempting to decode it.
    """
    if value is None:
        return default

    if isinstance(value, (dict, list)):
        return value

    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")

    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            log.warning("Could not decode JSON metadata; using default value")
            return default

    return default


def _row_to_doc(row) -> DocumentRecord:
    rec = DocumentRecord(*row)
    rec.metadata = _from_json(rec.metadata, default=None)
    return rec


def _to_json(data: dict | None) -> str | None:
    if not data:
        return None

    return json.dumps(data, default=str, ensure_ascii=False)


def vector_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype="<f4").tobytes()


def blob_to_vector(blob: bytes, dim: int | None = None) -> np.ndarray:
    arr = np.frombuffer(blob, dtype="<f4")

    if dim is not None and arr.shape[0] != dim:
        raise VectorStoreError(
            f"Stored embedding has {arr.shape[0]} values, expected {dim}"
        )

    return arr


def split_sql_script(text: str) -> list[str]:
    """Split a plain DDL script on ';' line endings (no PL/SQL blocks), stripping comments."""
    text = re.sub(r"--[^\n]*", "", text)

    statements = []

    for stmt in re.split(r";\s*(?:\n|$)", text):
        stmt = stmt.strip()

        if stmt and stmt != "/":
            statements.append(stmt)

    return statements


class OracleVectorStore:
    TABLE_DOCS = "UVS_DOCUMENTS"
    TABLE_CHUNKS = "UVS_CHUNKS"
    TABLE_EMB = "UVS_EMBEDDINGS"

    def __init__(self, config: OracleConfig | None = None):
        if oracledb is None:
            raise VectorStoreError(
                "python-oracledb is not installed (pip install oracledb)"
            )

        self.cfg = config or OracleConfig()
        self.cfg.validate()

        if self.cfg.client_lib_dir:
            try:
                oracledb.init_oracle_client(
                    lib_dir=self.cfg.client_lib_dir
                )
                log.info("python-oracledb thick mode enabled")
            except oracledb.ProgrammingError:
                pass  # already initialised

        prefix = f"{self.cfg.schema}." if self.cfg.schema else ""

        self.docs = prefix + self.TABLE_DOCS
        self.chunks = prefix + self.TABLE_CHUNKS
        self.emb = prefix + self.TABLE_EMB

        self.doc_seq = prefix + "UVS_DOC_SEQ"
        self.chunk_seq = prefix + "UVS_CHUNK_SEQ"

        try:
            self.pool = oracledb.create_pool(
                user=self.cfg.user,
                password=self.cfg.password,
                dsn=self.cfg.dsn,
                min=self.cfg.pool_min,
                max=self.cfg.pool_max,
                increment=1,
            )
        except oracledb.Error as exc:
            raise VectorStoreError(
                f"Cannot connect to Oracle at {self.cfg.dsn}: {exc}"
            ) from exc

    # ------------------------------------------------------------------ #
    # Connection management
    # ------------------------------------------------------------------ #

    @contextmanager
    def connection(self):
        conn = self.pool.acquire()

        try:
            yield conn

        except Exception:
            try:
                conn.rollback()
            except oracledb.Error:
                pass

            raise

        finally:
            self.pool.release(conn)

    def close(self) -> None:
        try:
            self.pool.close(force=True)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # Schema / connectivity
    # ------------------------------------------------------------------ #

    def test_connection(self) -> dict:
        """Test Oracle connectivity and capture connection details safely."""

        with self.connection() as conn, conn.cursor() as cur:
            # Capture the version while the pooled connection is still acquired.
            version = conn.version

            try:
                cur.execute(
                    "SELECT banner FROM v$version WHERE ROWNUM = 1"
                )

                row = cur.fetchone()
                banner = row[0] if row else f"Oracle Database {version}"

            except oracledb.DatabaseError:
                banner = f"Oracle Database {version}"

            cur.execute(
                "SELECT SYS_CONTEXT('USERENV','CURRENT_SCHEMA') FROM dual"
            )

            schema = cur.fetchone()[0]
            tables = self.tables_exist(cur)

        major = int(str(version).split(".")[0])

        if major < 19:
            log.warning(
                "Database version %s is older than 19c; behaviour is untested",
                version,
            )

        return {
            "version": version,
            "banner": banner,
            "schema": schema,
            "tables_present": tables,
            "thin_mode": oracledb.is_thin_mode(),
        }

    def tables_exist(self, cur=None) -> bool:
        owner_clause = (
            "owner = :o"
            if self.cfg.schema
            else "owner = SYS_CONTEXT('USERENV','CURRENT_SCHEMA')"
        )

        sql = (
            f"SELECT COUNT(*) FROM all_tables WHERE {owner_clause} "
            f"AND table_name IN "
            f"('UVS_DOCUMENTS','UVS_CHUNKS','UVS_EMBEDDINGS')"
        )

        params = (
            {"o": self.cfg.schema.upper()}
            if self.cfg.schema
            else {}
        )

        if cur is not None:
            cur.execute(sql, params)
            return cur.fetchone()[0] == 3

        with self.connection() as conn, conn.cursor() as c:
            c.execute(sql, params)
            return c.fetchone()[0] == 3

    def init_schema(self, sql_path: str | Path) -> list[str]:
        """Run create_tables.sql, skipping objects that already exist."""

        statements = Path(sql_path).read_text(
            encoding="utf-8"
        )

        statements = split_sql_script(statements)
        messages = []

        with self.connection() as conn, conn.cursor() as cur:
            for stmt in statements:
                first_line = stmt.splitlines()[0][:80]

                try:
                    cur.execute(stmt)
                    messages.append(f"OK      {first_line}")

                except oracledb.DatabaseError as exc:
                    err = exc.args[0]
                    code = getattr(err, "code", None)

                    # 955 name already used, 1408 index exists,
                    # 2260/2261 constraint exists
                    if code in (955, 1408, 2260, 2261, 1430):
                        messages.append(f"EXISTS  {first_line}")
                    else:
                        raise VectorStoreError(
                            f"DDL failed: {first_line}: {exc}"
                        ) from exc

            conn.commit()

        return messages

    # ------------------------------------------------------------------ #
    # Documents
    # ------------------------------------------------------------------ #

    def _fetch_doc(
        self,
        where: str,
        params: dict,
    ) -> DocumentRecord | None:

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_DOC_COLUMNS} FROM {self.docs} WHERE {where}",
                params,
            )

            row = cur.fetchone()

        return _row_to_doc(row) if row else None

    def get_document(self, doc_id: int) -> DocumentRecord | None:
        return self._fetch_doc(
            "doc_id = :id",
            {"id": doc_id},
        )

    def get_document_by_hash(
        self,
        content_hash: str,
    ) -> DocumentRecord | None:

        return self._fetch_doc(
            "content_hash = :h",
            {"h": content_hash},
        )

    def get_document_by_source_key(
        self,
        source_key: str,
    ) -> DocumentRecord | None:

        return self._fetch_doc(
            "source_key = :k",
            {"k": source_key},
        )

    def list_documents(
        self,
        status: str | None = None,
        source_type: str | None = None,
        name_like: str | None = None,
        limit: int = 200,
    ) -> list[DocumentRecord]:

        where, params = ["1=1"], {"lim": limit}

        if status:
            where.append("status = :st")
            params["st"] = status.upper()

        if source_type:
            where.append("source_type = :sty")
            params["sty"] = source_type.upper()

        if name_like:
            where.append("UPPER(file_name) LIKE :nm")
            params["nm"] = f"%{name_like.upper()}%"

        sql = (
            f"SELECT {_DOC_COLUMNS} FROM {self.docs} "
            f"WHERE {' AND '.join(where)} "
            f"ORDER BY doc_id DESC FETCH FIRST :lim ROWS ONLY"
        )

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return [_row_to_doc(r) for r in cur.fetchall()]

    def status_summary(self) -> dict:

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT status, COUNT(*), NVL(SUM(chunk_count),0) "
                f"FROM {self.docs} GROUP BY status"
            )

            by_status = {
                r[0]: {
                    "documents": r[1],
                    "chunks": r[2],
                }
                for r in cur.fetchall()
            }

            cur.execute(
                f"SELECT model_name, embedding_dim, COUNT(*) "
                f"FROM {self.emb} "
                f"GROUP BY model_name, embedding_dim ORDER BY 3 DESC"
            )

            models = [
                {
                    "model": r[0],
                    "dim": r[1],
                    "embeddings": r[2],
                }
                for r in cur.fetchall()
            ]

        return {
            "by_status": by_status,
            "embedding_models": models,
        }

    def create_document(
        self,
        *,
        source_key: str,
        source_type: str,
        file_name: str,
        file_path: str | None,
        file_type: str,
        content_hash: str,
        file_size: int | None = None,
        mime_type: str | None = None,
        component_id: int | None = None,
        component_detail_id: int | None = None,
        metadata: dict | None = None,
    ) -> int:

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {self.doc_seq}.NEXTVAL FROM dual"
            )

            doc_id = cur.fetchone()[0]

            cur.setinputsizes(
                meta=oracledb.DB_TYPE_CLOB
            )

            try:
                cur.execute(
                    f"""
                    INSERT INTO {self.docs} (
                        doc_id,
                        source_key,
                        source_type,
                        file_name,
                        file_path,
                        file_type,
                        mime_type,
                        file_size,
                        content_hash,
                        component_id,
                        component_detail_id,
                        status,
                        metadata
                    )
                    VALUES (
                        :id, :sk, :st, :fn, :fp, :ft, :mt,
                        :fs, :h, :cid, :cdid, 'PROCESSING', :meta
                    )
                    """,
                    id=doc_id,
                    sk=source_key[:1000],
                    st=source_type,
                    fn=file_name[:500],
                    fp=(file_path or None) and file_path[:2000],
                    ft=file_type,
                    mt=mime_type,
                    fs=file_size,
                    h=content_hash,
                    cid=component_id,
                    cdid=component_detail_id,
                    meta=_to_json(metadata),
                )

            except oracledb.IntegrityError as exc:
                raise DuplicateDocumentError(str(exc)) from exc

            conn.commit()

        return doc_id

    def update_document(
        self,
        doc_id: int,
        **fields,
    ) -> None:
        """Update arbitrary document columns (status, error_message, file_path, metadata ...)."""

        allowed = {
            "source_key",
            "file_name",
            "file_path",
            "file_type",
            "mime_type",
            "file_size",
            "content_hash",
            "status",
            "error_message",
            "chunk_count",
            "total_chars",
            "ocr_used",
            "embedding_model",
            "embedding_dim",
            "metadata",
            "component_id",
            "component_detail_id",
        }

        bad = set(fields) - allowed

        if bad:
            raise ValueError(
                f"Cannot update columns: {bad}"
            )

        if not fields:
            return

        if (
            "metadata" in fields
            and isinstance(fields["metadata"], dict)
        ):
            fields["metadata"] = _to_json(fields["metadata"])

        if (
            "error_message" in fields
            and fields["error_message"]
        ):
            fields["error_message"] = str(
                fields["error_message"]
            )[:4000]

        sets = ", ".join(
            f"{k} = :{k}"
            for k in fields
        )

        extra = (
            ", processed_date = SYSDATE"
            if fields.get("status") == "COMPLETED"
            else ""
        )

        with self.connection() as conn, conn.cursor() as cur:
            if "metadata" in fields:
                cur.setinputsizes(
                    metadata=oracledb.DB_TYPE_CLOB
                )

            try:
                cur.execute(
                    f"""
                    UPDATE {self.docs}
                    SET {sets},
                        updated_date = SYSDATE{extra}
                    WHERE doc_id = :doc_id
                    """,
                    {
                        **fields,
                        "doc_id": doc_id,
                    },
                )

            except oracledb.IntegrityError as exc:
                raise DuplicateDocumentError(str(exc)) from exc

            conn.commit()

    def mark_failed(
        self,
        doc_id: int,
        error: str,
    ) -> None:

        try:
            self.update_document(
                doc_id,
                status="FAILED",
                error_message=error,
            )

        except Exception as exc:  # noqa: BLE001
            log.error(
                "Could not mark document %s as FAILED: %s",
                doc_id,
                exc,
            )

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document; chunks and embeddings go with it via ON DELETE CASCADE."""

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self.docs} WHERE doc_id = :id",
                id=doc_id,
            )

            deleted = cur.rowcount > 0
            conn.commit()

        return deleted

    # ------------------------------------------------------------------ #
    # Chunks + embeddings
    # ------------------------------------------------------------------ #

    def write_document_content(
        self,
        doc_id: int,
        batches: Iterable[tuple[Sequence[Chunk], np.ndarray]],
        model_name: str,
        *,
        total_chars: int | None = None,
        ocr_used: bool = False,
        extra_metadata: dict | None = None,
    ) -> int:
        """
        Replace all chunks/embeddings of a document in ONE transaction.

        `batches` yields (chunks, normalised_vectors) pairs and is consumed lazily, so
        embedding generation and insertion are interleaved and memory stays bounded.
        On any error the transaction is rolled back and the previous content survives.
        """

        total = 0
        dim = None

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self.chunks} WHERE doc_id = :id",
                id=doc_id,
            )

            for chunks, vectors in batches:
                if not chunks:
                    continue

                vectors = np.asarray(
                    vectors,
                    dtype=np.float32,
                )

                if vectors.shape[0] != len(chunks):
                    raise VectorStoreError(
                        "Chunk/vector count mismatch"
                    )

                dim = vectors.shape[1]

                cur.execute(
                    f"""
                    SELECT {self.chunk_seq}.NEXTVAL
                    FROM dual
                    CONNECT BY LEVEL <= :n
                    """,
                    n=len(chunks),
                )

                ids = [
                    r[0]
                    for r in cur.fetchall()
                ]

                chunk_rows = []

                for cid, ch in zip(ids, chunks):
                    m = ch.metadata

                    chunk_rows.append(
                        {
                            "cid": cid,
                            "did": doc_id,
                            "idx": ch.index,
                            "txt": ch.text,
                            "h": ch.text_hash,
                            "cc": len(ch.text),
                            "pg": m.get("page_number"),
                            "sl": m.get("slide_number"),
                            "sh": (
                                str(m["sheet_name"])[:255]
                                if m.get("sheet_name")
                                else None
                            ),
                            "sec": (
                                str(m["section_heading"])[:1000]
                                if m.get("section_heading")
                                else None
                            ),
                            "meta": _to_json(m),
                        }
                    )

                cur.setinputsizes(
                    txt=oracledb.DB_TYPE_CLOB,
                    meta=oracledb.DB_TYPE_CLOB,
                )

                cur.executemany(
                    f"""
                    INSERT INTO {self.chunks} (
                        chunk_id,
                        doc_id,
                        chunk_index,
                        chunk_text,
                        chunk_hash,
                        char_count,
                        page_number,
                        slide_number,
                        sheet_name,
                        section_heading,
                        metadata
                    )
                    VALUES (
                        :cid, :did, :idx, :txt, :h, :cc,
                        :pg, :sl, :sh, :sec, :meta
                    )
                    """,
                    chunk_rows,
                )

                norms = np.linalg.norm(
                    vectors,
                    axis=1,
                )

                safe = np.where(
                    norms == 0,
                    1.0,
                    norms,
                )[:, None]

                unit = vectors / safe

                emb_rows = [
                    {
                        "cid": cid,
                        "m": model_name,
                        "did": doc_id,
                        "d": dim,
                        "e": vector_to_blob(unit[i]),
                        "n": float(norms[i]),
                    }
                    for i, cid in enumerate(ids)
                ]

                cur.setinputsizes(
                    e=oracledb.DB_TYPE_BLOB
                )

                cur.executemany(
                    f"""
                    INSERT INTO {self.emb} (
                        chunk_id,
                        model_name,
                        doc_id,
                        embedding_dim,
                        embedding,
                        vector_norm
                    )
                    VALUES (
                        :cid, :m, :did, :d, :e, :n
                    )
                    """,
                    emb_rows,
                )

                total += len(chunks)

            meta_sql = ""

            params = {
                "id": doc_id,
                "cc": total,
                "m": model_name,
                "d": dim,
                "tc": total_chars,
                "ocr": "Y" if ocr_used else "N",
            }

            if extra_metadata is not None:
                meta_sql = ", metadata = :meta"
                params["meta"] = _to_json(extra_metadata)

                cur.setinputsizes(
                    meta=oracledb.DB_TYPE_CLOB
                )

            cur.execute(
                f"""
                UPDATE {self.docs}
                SET status = 'COMPLETED',
                    chunk_count = :cc,
                    embedding_model = :m,
                    embedding_dim = :d,
                    total_chars = :tc,
                    ocr_used = :ocr,
                    error_message = NULL,
                    processed_date = SYSDATE,
                    updated_date = SYSDATE{meta_sql}
                WHERE doc_id = :id
                """,
                params,
            )

            conn.commit()

        return total

    def get_chunks(
        self,
        doc_id: int,
        include_embeddings: bool = False,
        model_name: str | None = None,
    ) -> list[dict]:

        sql = (
            f"SELECT c.chunk_id, c.chunk_index, c.chunk_text, "
            f"c.page_number, c.slide_number, c.sheet_name, "
            f"c.section_heading, c.metadata"
        )

        joins = ""
        params = {"id": doc_id}

        if include_embeddings:
            sql += (
                ", e.embedding, e.embedding_dim, e.model_name"
            )

            joins = (
                f" LEFT JOIN {self.emb} e "
                f"ON e.chunk_id = c.chunk_id"
            )

            if model_name:
                joins += " AND e.model_name = :m"
                params["m"] = model_name

        sql += (
            f" FROM {self.chunks} c{joins} "
            f"WHERE c.doc_id = :id "
            f"ORDER BY c.chunk_index"
        )

        out = []

        with self.connection() as conn, conn.cursor() as cur:
            cur.arraysize = 500
            cur.execute(sql, params)

            for r in cur:
                row = {
                    "chunk_id": r[0],
                    "chunk_index": r[1],
                    "text": r[2],
                    "page_number": r[3],
                    "slide_number": r[4],
                    "sheet_name": r[5],
                    "section_heading": r[6],
                    "metadata": _from_json(
                        r[7],
                        default={},
                    ),
                }

                if include_embeddings and r[8] is not None:
                    row["embedding"] = blob_to_vector(
                        r[8],
                        r[9],
                    )

                    row["model_name"] = r[10]

                out.append(row)

        return out

    def update_chunk(
        self,
        chunk_id: int,
        text: str,
        vector: np.ndarray,
        model_name: str,
        text_hash: str | None = None,
    ) -> None:
        """Replace one chunk's text and its embedding for the given model."""

        import hashlib

        from text_cleaning import normalize_for_hash

        text_hash = (
            text_hash
            or hashlib.sha256(
                normalize_for_hash(text).encode()
            ).hexdigest()
        )

        vec = np.asarray(
            vector,
            dtype=np.float32,
        )

        norm = float(np.linalg.norm(vec)) or 1.0

        with self.connection() as conn, conn.cursor() as cur:
            cur.setinputsizes(
                t=oracledb.DB_TYPE_CLOB
            )

            cur.execute(
                f"""
                UPDATE {self.chunks}
                SET chunk_text = :t,
                    chunk_hash = :h,
                    char_count = :c,
                    updated_date = SYSDATE
                WHERE chunk_id = :id
                """,
                t=text,
                h=text_hash,
                c=len(text),
                id=chunk_id,
            )

            if cur.rowcount == 0:
                raise VectorStoreError(
                    f"Chunk {chunk_id} not found"
                )

            cur.setinputsizes(
                e=oracledb.DB_TYPE_BLOB
            )

            cur.execute(
                f"""
                MERGE INTO {self.emb} t
                USING (
                    SELECT :id chunk_id, :m model_name
                    FROM dual
                ) s
                ON (
                    t.chunk_id = s.chunk_id
                    AND t.model_name = s.model_name
                )
                WHEN MATCHED THEN
                    UPDATE SET
                        embedding = :e,
                        embedding_dim = :d,
                        vector_norm = :n,
                        created_date = SYSDATE
                WHEN NOT MATCHED THEN
                    INSERT (
                        chunk_id,
                        model_name,
                        doc_id,
                        embedding_dim,
                        embedding,
                        vector_norm
                    )
                    VALUES (
                        :id,
                        :m,
                        (
                            SELECT doc_id
                            FROM {self.chunks}
                            WHERE chunk_id = :id
                        ),
                        :d,
                        :e,
                        :n
                    )
                """,
                id=chunk_id,
                m=model_name,
                e=vector_to_blob(vec / norm),
                d=vec.shape[0],
                n=norm,
            )

            conn.commit()

    # ------------------------------------------------------------------ #
    # Search support
    # ------------------------------------------------------------------ #

    def _filter_sql(
        self,
        filters: dict | None,
    ) -> tuple[str, dict]:

        clauses, params = [], {}

        if not filters:
            return "", params

        if filters.get("file_type"):
            clauses.append(
                "d.file_type = :f_ft"
            )

            params["f_ft"] = filters["file_type"]

        if filters.get("source_type"):
            clauses.append(
                "d.source_type = :f_st"
            )

            params["f_st"] = filters["source_type"]

        if filters.get("component_id") is not None:
            clauses.append(
                "d.component_id = :f_cid"
            )

            params["f_cid"] = int(
                filters["component_id"]
            )

        if filters.get("doc_ids"):
            ids = [
                int(x)
                for x in filters["doc_ids"]
            ][:1000]

            names = [
                f":f_d{i}"
                for i in range(len(ids))
            ]

            clauses.append(
                f"d.doc_id IN ({', '.join(names)})"
            )

            params.update(
                {
                    n[1:]: v
                    for n, v in zip(names, ids)
                }
            )

        if filters.get("file_name_like"):
            clauses.append(
                "UPPER(d.file_name) LIKE :f_fn"
            )

            params["f_fn"] = (
                f"%{filters['file_name_like'].upper()}%"
            )

        return (
            " AND " + " AND ".join(clauses)
            if clauses
            else ""
        ), params

    def embedding_stamp(
        self,
        model_name: str,
    ) -> tuple:
        """Cheap fingerprint used to invalidate the in-memory search cache."""

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT COUNT(*),
                       NVL(MAX(chunk_id),0),
                       NVL(SUM(chunk_id),0)
                FROM {self.emb}
                WHERE model_name = :m
                """,
                m=model_name,
            )

            return tuple(cur.fetchone())

    def iter_embeddings(
        self,
        model_name: str,
        filters: dict | None = None,
        batch_size: int = 5000,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Stream (chunk_ids, doc_ids, matrix) batches for one model, COMPLETED documents only.
        Only the BLOB column is read; chunk text is fetched later for the top hits.
        """

        where, params = self._filter_sql(filters)
        params["m"] = model_name

        sql = (
            f"SELECT e.chunk_id, e.doc_id, e.embedding_dim, e.embedding "
            f"FROM {self.emb} e "
            f"JOIN {self.docs} d ON d.doc_id = e.doc_id "
            f"WHERE e.model_name = :m "
            f"AND d.status = 'COMPLETED'{where}"
        )

        with self.connection() as conn, conn.cursor() as cur:
            cur.arraysize = batch_size
            cur.prefetchrows = batch_size + 1

            cur.execute(sql, params)

            while True:
                rows = cur.fetchmany(batch_size)

                if not rows:
                    break

                dim = rows[0][2]

                buf = b"".join(
                    r[3]
                    for r in rows
                )

                matrix = np.frombuffer(
                    buf,
                    dtype="<f4",
                )

                if matrix.size != dim * len(rows):
                    # Mixed dimensions for the same model name should never happen.
                    # Fall back row by row.
                    matrix = np.vstack(
                        [
                            blob_to_vector(r[3], r[2])
                            for r in rows
                            if r[2] == dim
                        ]
                    )

                    rows = [
                        r
                        for r in rows
                        if r[2] == dim
                    ]

                else:
                    matrix = matrix.reshape(
                        len(rows),
                        dim,
                    )

                yield (
                    np.fromiter(
                        (r[0] for r in rows),
                        dtype=np.int64,
                        count=len(rows),
                    ),
                    np.fromiter(
                        (r[1] for r in rows),
                        dtype=np.int64,
                        count=len(rows),
                    ),
                    matrix,
                )

    def fetch_chunks_with_documents(
        self,
        chunk_ids: Sequence[int],
    ) -> dict[int, dict]:

        if not chunk_ids:
            return {}

        out: dict[int, dict] = {}

        ids = [
            int(x)
            for x in chunk_ids
        ]

        for start in range(0, len(ids), 500):
            part = ids[start:start + 500]

            names = [
                f":c{i}"
                for i in range(len(part))
            ]

            sql = (
                f"SELECT c.chunk_id, c.doc_id, c.chunk_index, "
                f"c.chunk_text, c.metadata, "
                f"d.file_name, d.file_path, d.file_type, "
                f"d.source_type, d.component_id, "
                f"d.component_detail_id, d.metadata "
                f"FROM {self.chunks} c "
                f"JOIN {self.docs} d ON d.doc_id = c.doc_id "
                f"WHERE c.chunk_id IN ({', '.join(names)})"
            )

            with self.connection() as conn, conn.cursor() as cur:
                cur.execute(
                    sql,
                    {
                        n[1:]: v
                        for n, v in zip(names, part)
                    },
                )

                for r in cur:
                    out[r[0]] = {
                        "chunk_id": r[0],
                        "doc_id": r[1],
                        "chunk_index": r[2],
                        "text": r[3],

                        # FIX: Oracle may already return these as dicts.
                        "metadata": _from_json(
                            r[4],
                            default={},
                        ),

                        "file_name": r[5],
                        "file_path": r[6],
                        "file_type": r[7],
                        "source_type": r[8],
                        "component_id": r[9],
                        "component_detail_id": r[10],

                        # FIX: Handle JSON objects and serialized JSON.
                        "document_metadata": _from_json(
                            r[11],
                            default={},
                        ),
                    }

        return out

    def models_in_store(self) -> list[tuple[str, int, int]]:

        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT model_name,
                       embedding_dim,
                       COUNT(*)
                FROM {self.emb}
                GROUP BY model_name, embedding_dim
                """
            )

            return [
                tuple(r)
                for r in cur.fetchall()
            ]