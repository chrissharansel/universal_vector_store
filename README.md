# Universal Vector Store (Oracle Database 19c)

A standalone Python application that extracts text from almost any document, splits it into
overlapping, boundary-aware chunks, generates embeddings, and stores everything in
**Oracle Database 19c**. It supports separate Oracle databases for source reads and vector writes. Semantic search then runs against the stored vectors, without
re-processing the original files.

* No native `VECTOR` type and no 23ai features: embeddings are `BLOB`s holding float32 arrays.
* Cosine similarity is computed in Python (numpy). Vectors are L2-normalised before they are
  stored, so similarity is a single matrix-vector product.
* No PKL files: Oracle is the only persistent store.

```
File path / directory / PMS component BLOB
  -> type detection (extension, then magic bytes)
  -> text extraction (+ OCR for scanned pages and images)
  -> cleaning -> chunking (section/paragraph/sentence boundaries, overlap)
  -> embeddings (batched, retried)
  -> UVS_DOCUMENTS / UVS_CHUNKS / UVS_EMBEDDINGS in Oracle 19c
```

## Project layout

| File | Purpose |
|---|---|
| `main.py` | CLI entry point and interactive menu |
| `config.py` | All settings, read from environment / `.env` |
| `document_processor.py` | File type detection and extraction for every format, OCR |
| `text_cleaning.py` | Unicode/whitespace normalisation |
| `chunking.py` | Boundary-aware chunker with overlap and duplicate removal |
| `embedding_service.py` | OpenAI, Azure OpenAI, Ollama, sentence-transformers, offline hash provider |
| `oracle_vector_store.py` | Oracle 19c persistence (insert, retrieve, update, delete, streaming reads) |
| `document_ingestion.py` | End-to-end pipeline, duplicate and change detection |
| `vector_search.py` | Cosine search with streaming top-K and an in-process cache |
| `component_source.py` | Optional: index attachments in `PMS_LIVE.DOY_PMS_REUSABLE_COMP_DET` |
| `models.py`, `logging_setup.py` | Shared dataclasses, logging |
| `create_tables.sql` / `drop_tables.sql` | Schema DDL |
| `tests/` | pytest suite, sample-document generator, in-memory store for offline tests |
| `uploads/` | Default folder for `ingest-dir` |
| `logs/` | Rotating log file `uvs.log` |

## Supported formats

| Format | Library | Metadata kept |
|---|---|---|
| PDF | pdfplumber (pypdf fallback) | page number; pages with no text layer are OCR'd |
| DOCX / DOC | python-docx; `.doc` converted with LibreOffice | headings, section path, tables |
| XLSX / XLS | openpyxl / xlrd | sheet name, row range, column headers |
| PPTX / PPT | python-pptx; `.ppt` converted with LibreOffice | slide number, slide title, speaker notes, tables |
| TXT, CSV/TSV, JSON/JSONL, XML, HTML, Markdown, RTF | stdlib, BeautifulSoup, defusedxml, striprtf | headings / JSON paths / row ranges |
| SQL & PL/SQL, Python, Java, JavaScript, TypeScript | regex splitter | object/function/class name, line range; indentation kept |
| PNG, JPG, TIFF, BMP, GIF, WEBP | Tesseract OCR | frame number |

## Installation

Python 3.10 or newer.

```bash
cd universal_vector_store
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then edit .env
```

System tools (optional, only for the features that need them):

* **Tesseract OCR** for scanned PDFs and images.
  Linux `sudo apt install tesseract-ocr`, macOS `brew install tesseract`,
  Windows: install from the UB-Mannheim build and set `TESSERACT_CMD` in `.env`.
* **LibreOffice** for legacy `.doc`, `.ppt` (and `.xls` if xlrd is missing). Set `LIBREOFFICE_CMD` if `soffice` is not on PATH.

`python-oracledb` runs in **thin mode** by default, so no Oracle Client is needed.
Set `ORACLE_CLIENT_LIB_DIR` only if you need thick mode (e.g. Native Network Encryption is enforced).

## Separate source and destination databases

The application uses two independent Oracle connection pools:

- **Source/read DB** (`SOURCE_ORACLE_*`): `ComponentSource` reads component metadata and attachment BLOBs from this database. Grant this account `SELECT` on `COMPONENT_SCHEMA.DOY_PMS_REUSABLE_COMPONENTS` and `COMPONENT_SCHEMA.DOY_PMS_REUSABLE_COMP_DET`. The application does not write to these source tables.
- **Destination/write DB** (`ORACLE_*`): document metadata, chunks and embeddings (`UVS_DOCUMENTS`, `UVS_CHUNKS`, `UVS_EMBEDDINGS`) are written here. Search, status, list, show and delete operations also use this destination database. Run `init-db` against this database.

Configure both sets in `.env`. `SOURCE_ORACLE_USER`, `SOURCE_ORACLE_PASSWORD`, `SOURCE_ORACLE_HOST`, `SOURCE_ORACLE_PORT` and `SOURCE_ORACLE_SERVICE_NAME` identify the source. The existing `ORACLE_*` settings identify the destination. For backward compatibility, omitted `SOURCE_ORACLE_*` settings fall back to `ORACLE_*`, so an existing single-database configuration continues to work. `COMPONENT_SCHEMA` identifies the owner of the source component tables.

`python main.py test-connection --skip-embedding` checks both database connections; `python main.py init-db` creates UVS tables only in the destination database.

## Oracle setup

The destination/write database user needs `CREATE TABLE`, `CREATE SEQUENCE` and quota on its default tablespace. The source/read database user needs `SELECT` on the configured component header and detail tables only.

```bash
python main.py test-connection --skip-embedding
python main.py init-db               # runs create_tables.sql; safe to re-run
```

or run `create_tables.sql` yourself in SQL Developer / SQL*Plus.

### Schema

* `UVS_DOCUMENTS` - one row per source. `CONTENT_HASH` (SHA-256 of the bytes) is unique, which
  prevents duplicate ingestion. `SOURCE_KEY` (absolute path or `COMPONENT_DET:<id>`) is unique,
  which lets a changed file be re-processed in place. Status: `PROCESSING`, `COMPLETED`, `FAILED`.
* `UVS_CHUNKS` - chunk text (`CLOB`), page/slide/sheet/section columns, JSON metadata (`CLOB IS JSON`).
* `UVS_EMBEDDINGS` - one row per chunk per model: `EMBEDDING` `BLOB` (float32 little-endian,
  L2-normalised), `EMBEDDING_DIM`, `MODEL_NAME`, original `VECTOR_NORM`.

Deleting a document cascades to its chunks and embeddings (`ON DELETE CASCADE`).

Reading a vector back in SQL, if you ever need to:

```sql
SELECT chunk_id, embedding_dim, DBMS_LOB.GETLENGTH(embedding) / 4 AS floats
  FROM uvs_embeddings
 WHERE ROWNUM <= 5;
```

## Embedding providers

Set `EMBEDDING_PROVIDER` and `EMBEDDING_MODEL` in `.env`:

| Provider | Example model | Notes |
|---|---|---|
| `openai` | `text-embedding-3-small` (1536) | `EMBEDDING_API_KEY`. `EMBEDDING_BASE_URL` for any OpenAI-compatible server. `EMBEDDING_DIMENSIONS` can shrink the vectors |
| `azure_openai` | your deployment name | `EMBEDDING_BASE_URL=https://<resource>.openai.azure.com` |
| `ollama` | `nomic-embed-text` | local server, no key |
| `sentence_transformers` | `all-MiniLM-L6-v2` | `pip install sentence-transformers`, runs locally |
| `hash` | anything | offline word-hash vectors for tests only, **not semantic** |

The model identity (`provider/model[:dims]`) is saved with every vector. Search always embeds the
query with the configured model and only scans vectors stored for that same model, so switching
models never mixes incompatible vectors. After changing the model, re-ingest with `--force`.

Failures with HTTP 429/5xx or network errors are retried with exponential backoff
(`EMBEDDING_MAX_RETRIES`), honouring `Retry-After`.

## Usage

```bash
# Ingest
python main.py ingest docs/policy.pdf specs/design.docx
python main.py ingest ./contracts                     # files and folders can be mixed
python main.py ingest-dir                             # everything in uploads/
python main.py ingest-dir D:\shared\manuals --no-recursive
python main.py ingest docs/policy.pdf --force         # re-process even if unchanged

# Search
python main.py search "how are credit check holds released"
python main.py search "pallet audit" -k 10 --threshold 0.35 --file-type pdf
python main.py search "item upload" --max-per-doc 1 --json
python main.py search -i                              # interactive; vectors cached between queries

# Manage
python main.py status                                 # counts by status, models, recent failures
python main.py status 42                              # one document
python main.py list --status FAILED
python main.py show 42 --chunks
python main.py delete 42 43 --yes

python main.py                                        # menu
```

Result output shows the score, document, and a precise reference, e.g.
`sample.pdf, page 2, section "Inventory Transfers"`.

### Re-ingestion rules

| Situation | Result |
|---|---|
| Same content already `COMPLETED` with the current model | `SKIPPED_DUPLICATE` (also when the same file sits at another path) |
| Same path, content changed | `UPDATED`: chunks and vectors replaced in one transaction |
| Previous run `FAILED` or interrupted | re-processed |
| Indexed with a different embedding model | re-processed with the current model |
| `--force` | always re-processed |

Chunks and embeddings for a document are written in a single transaction, so a failure halfway
leaves the previous version intact and the document is marked `FAILED` with the error message.

## Indexing PMS reusable-component attachments (optional)

`component_source.py` reads attachments straight from the BLOB column:

* `PMS_LIVE.DOY_PMS_REUSABLE_COMP_DET.UPLOAD_DOCUMENT` (with `FILE_NAME`, `MIME_TYPE`)
* joined to `PMS_LIVE.DOY_PMS_REUSABLE_COMPONENTS` on `COMPONENT_ID`

It creates two kinds of documents:

* `COMPONENT_ATTACHMENT` - each non-empty attachment, keyed `COMPONENT_DET:<COMPONENT_DETAIL_ID>`.
  The component's name, module, type, keywords, category, complexity and status are stored in the
  document metadata and returned with search hits.
* `COMPONENT_META` - one per component, built from `NAME`, `DESCRIPTION`, `TYPE`, `MODULE`,
  `CATEGORY`, `KEYWORDS`, `COMPLEXITY`, `BENEFIT`, `AFFECTED_PARTIES`, `REMARKS`, `USER_COMMENTS`,
  so a query can match a component by its description even when its files are code.

```bash
python main.py ingest-components                              # everything
python main.py ingest-components --component-id 1234
python main.py ingest-components --component-status APPROVED  # value of DOY_PMS_REUSABLE_COMPONENTS.STATUS
python main.py ingest-components --prune                      # full sync; removes components deleted at source
python main.py search "item catalog upload" --source-type COMPONENT_META
python main.py search "AP invoice interface" --component-id 1234
```

Requirements and notes:

* The UVS user needs `SELECT` on both tables (or set `ORACLE_USER` to a user that has it).
  Nothing is written to the PMS tables.
* The file type comes from the `FILE_NAME` extension, then `MIME_TYPE`, then the file's magic bytes.
* The duplicate check is per component: the same file attached to two different components is
  indexed for both, so each component stays findable.
* Use `--component-status` / `--detail-status` with whatever values mark an approved or active
  record in your data; the code does not assume any.

## Search at scale

* Only `CHUNK_ID`, `DOC_ID` and the embedding `BLOB` are streamed (array fetch of
  `SEARCH_FETCH_BATCH_SIZE` rows, LOBs fetched inline as bytes). Text is fetched for the top hits only.
* Each batch is scored with one numpy matrix product and merged into a running top-K, so memory
  stays flat at any collection size.
* Unfiltered searches keep the vector matrix in memory (up to `SEARCH_CACHE_MAX_VECTORS`) and
  reload only when a `COUNT/MAX/SUM(chunk_id)` fingerprint changes. The fingerprint is answered
  from the `(model_name, doc_id, chunk_id)` index.
* Filters (`--file-type`, `--component-id`, `--doc`, `--name`, `--source-type`) are pushed into the SQL.
* Rough sizing: 1,536-dim float32 vectors take 6 KB each, so 100k chunks is about 600 MB in the cache.
  Use `EMBEDDING_DIMENSIONS` (e.g. 512 for `text-embedding-3-*`) to cut that by two thirds with a
  small quality cost.

## Configuration reference

All settings live in `.env` (see `.env.example`). The most important:

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | characters (about 250 / 40 tokens) |
| `MIN_CHUNK_CHARS` | 30 | smaller fragments are dropped |
| `EMBED_WITH_CONTEXT` | true | prepend "file \| page \| section" to the text sent for embedding; the stored text is unchanged |
| `SEARCH_TOP_K` / `SEARCH_SIMILARITY_THRESHOLD` | 5 / 0.0 | defaults for `search` |
| `MAX_FILE_SIZE_MB` | 200 | larger files are rejected |
| `OCR_ENABLED`, `OCR_LANGUAGE`, `OCR_DPI` | true, eng, 300 | Tesseract settings (`eng+hin` for several languages) |
| `ROWS_PER_SEGMENT` | 50 | spreadsheet/CSV rows grouped before chunking |

## Tests

```bash
python tests/make_samples.py          # writes sample documents to tests/sample_docs (also auto-run)
pytest -v                             # offline suite: extraction, OCR, chunking, embeddings,
                                      # ingestion/duplicates/deletion, cosine search
UVS_RUN_ORACLE_TESTS=1 pytest tests/test_oracle_integration.py -v   # live Oracle 19c
```

The offline suite uses the `hash` embedding provider and an in-memory store with the same
contract as `OracleVectorStore`, so it runs without a database or API key. OCR tests skip when
Tesseract is missing, and legacy-Office tests skip when LibreOffice is missing.

The live tests connect with the `ORACLE_*` settings, create the tables if needed, check the
database is 19c or newer, and cover embedding insert/retrieve (bit-exact BLOB round trip),
chunk updates, cosine search, duplicates, and cascading deletes. They delete every row they create.
Your own documents can go in `uploads/` and be indexed with `python main.py ingest-dir`.

## Using it from other Python code

```python
from config import get_config
from oracle_vector_store import OracleVectorStore
from embedding_service import EmbeddingService
from document_ingestion import DocumentIngestor
from vector_search import VectorSearch

cfg = get_config()
store = OracleVectorStore(cfg.oracle)
embedder = EmbeddingService(cfg.embedding)

DocumentIngestor(store, embedder, cfg).ingest_file("manual.pdf")
for hit in VectorSearch(store, embedder, cfg.search).search("reset password", top_k=3):
    print(round(hit.score, 3), hit.file_name, hit.metadata.get("page_number"), hit.text[:120])
```

`VectorSearch.search` returns `SearchResult` objects (score, text, file, chunk metadata and document
metadata) ready to pass to an LLM as retrieval context.
