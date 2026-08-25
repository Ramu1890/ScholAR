import os
import re
import html2text

from qdrant_client import QdrantClient, AsyncQdrantClient

from llama_index.core import VectorStoreIndex, StorageContext, Document
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from config import (
    qdrant_host,
    qdrant_port,
    qdrant_collection_prefix,
    embed_model_path,
)

from utils.qdrant_helper import (
    sparse_doc_vectors,
    sparse_query_vectors,
    reciprocal_rank_fusion,
)


PAPER_ID = "2401.00001"
CATEGORY = "Quantitative Finance"
DATA_DIR = "data/2401"
CHUNK_SIZE = 512
BATCH_SIZE = 4

COLLECTION = (
    f"{qdrant_collection_prefix}_{CATEGORY}_2401"
    .replace(" ", "_")
    .lower()
)


def clean_html(path):

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    text = html2text.html2text(content)

    if "###### Abstract" in text:
        text = text.split("###### Abstract", 1)[-1]

    for marker in [
        "## References",
        "## REFERENCES",
        "## REFERENCE",
        "## Reference",
        "## Acknowledgment",
    ]:
        text = text.split(marker, 1)[0]

    return text.strip()


def get_title(path):

    with open(path, "r", encoding="utf-8") as f:
        html = f.read()

    match = re.search(
        r"<title>(.*?)</title>",
        html,
        re.IGNORECASE | re.DOTALL,
    )

    if match:
        return re.sub(
            r"\s+",
            " ",
            match.group(1)
        ).strip()

    return f"arXiv {PAPER_ID}"


def chunk_text(text, chunk_size=512):

    paragraphs = [
        p.strip().replace("\n", " ")
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(current) + len(paragraph) + 1 <= chunk_size:

            current += paragraph + "\n"

        else:

            if current.strip():
                chunks.append(current.strip())

            if len(paragraph) <= chunk_size:

                current = paragraph + "\n"

            else:

                for i in range(
                    0,
                    len(paragraph),
                    chunk_size
                ):
                    chunks.append(
                        paragraph[i:i + chunk_size]
                    )

                current = ""

    if current.strip():
        chunks.append(current.strip())

    return chunks


print("=" * 70)
print("COMPLETING QUANTITATIVE FINANCE INDEX")
print("=" * 70)

client = QdrantClient(
    host=qdrant_host,
    port=qdrant_port,
)

aclient = AsyncQdrantClient(
    host=qdrant_host,
    port=qdrant_port,
)

# ------------------------------------------------------------
# Check existing collection
# ------------------------------------------------------------

info = client.get_collection(COLLECTION)

print("\nCollection:", COLLECTION)
print("Existing points:", info.points_count)

# ------------------------------------------------------------
# Get existing document IDs
# ------------------------------------------------------------

existing_ids = set()

offset = None

while True:

    points, offset = client.scroll(
        collection_name=COLLECTION,
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False,
    )

    for point in points:

        payload = point.payload or {}

        doc_id = (
            payload.get("doc_id")
            or payload.get("document_id")
        )

        if doc_id:
            existing_ids.add(str(doc_id))

    if offset is None:
        break

print("Existing chunk IDs:", len(existing_ids))

# ------------------------------------------------------------
# Recreate original chunks
# ------------------------------------------------------------

doc_path = os.path.join(
    DATA_DIR,
    PAPER_ID,
    "doc.html",
)

text = clean_html(doc_path)
title = get_title(doc_path)

chunks = chunk_text(
    text,
    CHUNK_SIZE
)

print("Total expected chunks:", len(chunks))

# ------------------------------------------------------------
# Find missing chunks
# ------------------------------------------------------------

missing_documents = []

for index, chunk in enumerate(chunks):

    doc_id = (
        PAPER_ID.replace(".", "")
        + str(index).zfill(4)
    )

    if doc_id in existing_ids:
        continue

    doc = Document(
        text=chunk,
        metadata={
            "id": PAPER_ID,
            "title": title,
            "categories": [
                CATEGORY
            ],
            "paper_time": "2401",
        },
        excluded_llm_metadata_keys=[
            "categories"
        ],
        excluded_embed_metadata_keys=[
            "id"
        ],
    )

    doc.doc_id = doc_id

    missing_documents.append(doc)

print(
    "Missing chunks:",
    len(missing_documents)
)

if not missing_documents:

    print("\nNothing to add.")
    print("The collection is already complete.")
    raise SystemExit(0)

print("\nMissing IDs:")

for doc in missing_documents:
    print(" ", doc.doc_id)

# ------------------------------------------------------------
# Load embedding model
# ------------------------------------------------------------

print("\nLoading embedding model...")

embed_model = HuggingFaceEmbedding(
    model_name=embed_model_path,
    device="cpu",
    embed_batch_size=BATCH_SIZE,
    trust_remote_code=True,
)

print("Embedding model loaded.")

# ------------------------------------------------------------
# Connect to existing Qdrant collection
# ------------------------------------------------------------

vector_store = QdrantVectorStore(
    collection_name=COLLECTION,
    client=client,
    aclient=aclient,
    enable_hybrid=True,
    batch_size=BATCH_SIZE,
    sparse_doc_fn=sparse_doc_vectors,
    sparse_query_fn=sparse_query_vectors,
    hybrid_fusion_fn=reciprocal_rank_fusion,
)

storage_context = StorageContext.from_defaults(
    vector_store=vector_store
)

# ------------------------------------------------------------
# Add ONLY missing documents
# ------------------------------------------------------------

print(
    "\nAdding",
    len(missing_documents),
    "missing chunks..."
)

VectorStoreIndex.from_documents(
    missing_documents,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True,
    insert_batch_size=BATCH_SIZE,
)

# ------------------------------------------------------------
# Verify
# ------------------------------------------------------------

info = client.get_collection(
    COLLECTION
)

print("\n" + "=" * 70)
print("FINAL CHECK")
print("=" * 70)

print(
    "Collection:",
    COLLECTION
)

print(
    "Points:",
    info.points_count
)

print(
    "Expected:",
    len(chunks)
)

if info.points_count >= len(chunks):

    print("\nSUCCESS: Quantitative Finance index is complete.")

else:

    print(
        "\nWARNING: Index is still incomplete."
    )