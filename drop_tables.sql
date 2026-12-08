-- Removes every Universal Vector Store object. Irreversible: all chunks and embeddings are lost.
DROP TABLE uvs_embeddings PURGE;

DROP TABLE uvs_chunks PURGE;

DROP TABLE uvs_documents PURGE;

DROP SEQUENCE uvs_chunk_seq;

DROP SEQUENCE uvs_doc_seq;
