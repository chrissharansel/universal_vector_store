
from config import get_config
from embedding_service import EmbeddingService

config = get_config()

print("Provider:", config.embedding.provider)
print("Model:", config.embedding.model)

service = EmbeddingService(config.embedding)

texts = [
    "Oracle reusable components store application information.",
    "Python generates local vector embeddings.",
    "Document search retrieves relevant information."
]

vectors = service.embed_texts(texts)

print("Number of vectors:", len(vectors))
print("Vector dimension:", vectors.shape[1])
print("Model identifier:", service.model_name)

query_vector = service.embed_query(
    "How does Oracle document search work?"
)

print("Query vector dimension:", len(query_vector))

print("SUCCESS: Local embedding service is working!")
