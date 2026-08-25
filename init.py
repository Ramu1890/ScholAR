import torch

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from config import embed_model_path

from service.hybrid_retriever import HybridRetriever
from service.qdrant_retriever import QdrantRetriever
from service.elastic_search_retriever import ElasticSearchRetriever


print("========================================", flush=True)
print("INITIALIZING OPENRESEARCHER", flush=True)
print("========================================", flush=True)


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}", flush=True)


# ============================================================
# EMBEDDING MODEL
# ============================================================

print("Loading embedding model...", flush=True)

embed_model = HuggingFaceEmbedding(
    model_name=embed_model_path,
    device=DEVICE,
    embed_batch_size=10,
    trust_remote_code=True,
)

print("Embedding model loaded.", flush=True)


# ============================================================
# QDRANT RETRIEVER
# ============================================================

print("Connecting to Qdrant retrieval API...", flush=True)

qdrant_retriever = QdrantRetriever(
    qdrant_api_url="http://localhost:12351/retrieve"
)

print("Qdrant retriever loaded.", flush=True)


# ============================================================
# ELASTICSEARCH RETRIEVER
# ============================================================

print("Connecting to Elasticsearch retrieval API...", flush=True)

elastic_search_retriever = ElasticSearchRetriever(
    elastic_search_api_url="http://localhost:12350/retrieve"
)

print("Elasticsearch retriever loaded.", flush=True)


# ============================================================
# HYBRID RETRIEVER
# ============================================================

print("Creating hybrid retriever WITHOUT reranker...", flush=True)

hybrid_retriever = HybridRetriever(
    qdrant_retriever=qdrant_retriever,
    elastic_search_retriever=elastic_search_retriever,
    node_postprocessors=[],
)

print("Hybrid retriever loaded.", flush=True)


# ============================================================
# COMPLETE
# ============================================================

print("========================================", flush=True)
print("INIT COMPLETE", flush=True)
print("========================================", flush=True)