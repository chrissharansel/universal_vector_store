-- =============================================================================
-- Universal Vector Store - Oracle Database 19c schema
--
-- * No native VECTOR datatype (23ai only). Embeddings are stored as BLOBs that
--   hold little-endian float32 arrays, L2-normalised so that cosine similarity
--   is a plain dot product computed in Python (numpy).
-- * Uses only 12c/19c features: sequences, CLOB IS JSON check constraints,
--   ON DELETE CASCADE foreign keys.
-- * Re-runnable through `python main.py init-db` (existing objects are skipped).
--   In SQL*Plus / SQL Developer, run it once as the owning schema.
-- =============================================================================

CREATE SEQUENCE uvs_doc_seq START WITH 1 INCREMENT BY 1 CACHE 100 NOCYCLE;

CREATE SEQUENCE uvs_chunk_seq START WITH 1 INCREMENT BY 1 CACHE 1000 NOCYCLE;

-- -----------------------------------------------------------------------------
-- One row per ingested source (file on disk, component attachment BLOB, or
-- component description record).
-- -----------------------------------------------------------------------------
CREATE TABLE uvs_documents (
    doc_id               NUMBER          NOT NULL,
    source_key           VARCHAR2(1000)  NOT NULL,
    source_type          VARCHAR2(30)    DEFAULT 'FILE' NOT NULL,
    file_name            VARCHAR2(500)   NOT NULL,
    file_path            VARCHAR2(2000),
    file_type            VARCHAR2(30)    NOT NULL,
    mime_type            VARCHAR2(200),
    file_size            NUMBER,
    content_hash         VARCHAR2(64)    NOT NULL,
    component_id         NUMBER,
    component_detail_id  NUMBER,
    status               VARCHAR2(20)    DEFAULT 'PENDING' NOT NULL,
    error_message        VARCHAR2(4000),
    chunk_count          NUMBER          DEFAULT 0 NOT NULL,
    total_chars          NUMBER,
    ocr_used             CHAR(1)         DEFAULT 'N' NOT NULL,
    embedding_model      VARCHAR2(200),
    embedding_dim        NUMBER,
    metadata             CLOB,
    created_date         DATE            DEFAULT SYSDATE NOT NULL,
    updated_date         DATE            DEFAULT SYSDATE NOT NULL,
    processed_date       DATE,
    CONSTRAINT uvs_documents_pk        PRIMARY KEY (doc_id),
    CONSTRAINT uvs_documents_src_uk    UNIQUE (source_key),
    CONSTRAINT uvs_documents_hash_uk   UNIQUE (content_hash),
    CONSTRAINT uvs_documents_status_ck CHECK (status IN ('PENDING','PROCESSING','COMPLETED','FAILED')),
    CONSTRAINT uvs_documents_srctyp_ck CHECK (source_type IN ('FILE','COMPONENT_ATTACHMENT','COMPONENT_META')),
    CONSTRAINT uvs_documents_ocr_ck    CHECK (ocr_used IN ('Y','N')),
    CONSTRAINT uvs_documents_meta_ck   CHECK (metadata IS JSON)
);

CREATE INDEX uvs_documents_status_ix ON uvs_documents (status);

CREATE INDEX uvs_documents_comp_ix ON uvs_documents (component_id, component_detail_id);

-- -----------------------------------------------------------------------------
-- Chunks of text belonging to a document.
-- -----------------------------------------------------------------------------
CREATE TABLE uvs_chunks (
    chunk_id             NUMBER          NOT NULL,
    doc_id               NUMBER          NOT NULL,
    chunk_index          NUMBER          NOT NULL,
    chunk_text           CLOB            NOT NULL,
    chunk_hash           VARCHAR2(64)    NOT NULL,
    char_count           NUMBER          NOT NULL,
    page_number          NUMBER,
    slide_number         NUMBER,
    sheet_name           VARCHAR2(255),
    section_heading      VARCHAR2(1000),
    metadata             CLOB,
    created_date         DATE            DEFAULT SYSDATE NOT NULL,
    updated_date         DATE            DEFAULT SYSDATE NOT NULL,
    CONSTRAINT uvs_chunks_pk      PRIMARY KEY (chunk_id),
    CONSTRAINT uvs_chunks_doc_fk  FOREIGN KEY (doc_id) REFERENCES uvs_documents (doc_id) ON DELETE CASCADE,
    CONSTRAINT uvs_chunks_idx_uk  UNIQUE (doc_id, chunk_index),
    CONSTRAINT uvs_chunks_hash_uk UNIQUE (doc_id, chunk_hash),
    CONSTRAINT uvs_chunks_meta_ck CHECK (metadata IS JSON)
)
LOB (chunk_text) STORE AS (ENABLE STORAGE IN ROW);

-- -----------------------------------------------------------------------------
-- Embeddings. One row per chunk per embedding model, so a collection can be
-- re-embedded with a new model side by side. doc_id is denormalised to keep the
-- search scan a single-table read.
-- -----------------------------------------------------------------------------
CREATE TABLE uvs_embeddings (
    chunk_id             NUMBER          NOT NULL,
    model_name           VARCHAR2(200)   NOT NULL,
    doc_id               NUMBER          NOT NULL,
    embedding_dim        NUMBER          NOT NULL,
    embedding            BLOB            NOT NULL,
    vector_norm          NUMBER,
    created_date         DATE            DEFAULT SYSDATE NOT NULL,
    CONSTRAINT uvs_embeddings_pk       PRIMARY KEY (chunk_id, model_name),
    CONSTRAINT uvs_embeddings_chunk_fk FOREIGN KEY (chunk_id) REFERENCES uvs_chunks (chunk_id) ON DELETE CASCADE,
    CONSTRAINT uvs_embeddings_doc_fk   FOREIGN KEY (doc_id) REFERENCES uvs_documents (doc_id) ON DELETE CASCADE,
    CONSTRAINT uvs_embeddings_dim_ck   CHECK (embedding_dim > 0)
)
LOB (embedding) STORE AS (CACHE ENABLE STORAGE IN ROW);

-- covers the search scan filter and the cache fingerprint (COUNT/MAX/SUM of chunk_id) index-only
CREATE INDEX uvs_embeddings_model_ix ON uvs_embeddings (model_name, doc_id, chunk_id);

CREATE INDEX uvs_embeddings_doc_ix ON uvs_embeddings (doc_id);

COMMENT ON TABLE uvs_documents IS 'Universal Vector Store: one row per ingested source document';

COMMENT ON TABLE uvs_chunks IS 'Universal Vector Store: text chunks with page/slide/sheet/section references';

COMMENT ON TABLE uvs_embeddings IS 'Universal Vector Store: float32 little-endian, L2-normalised embedding BLOBs';

COMMENT ON COLUMN uvs_documents.source_key IS 'Absolute file path, COMPONENT_DET:<component_detail_id> or COMPONENT_META:<component_id>';

COMMENT ON COLUMN uvs_documents.content_hash IS 'SHA-256 of the source bytes; prevents duplicate ingestion';

COMMENT ON COLUMN uvs_embeddings.embedding IS 'float32 little-endian array, L2-normalised (cosine = dot product)';

COMMENT ON COLUMN uvs_embeddings.vector_norm IS 'L2 norm of the raw vector before normalisation';
