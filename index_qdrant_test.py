import os
import json
import html2text

from datetime import datetime
from nltk.tokenize import blankline_tokenize
from tqdm import tqdm

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex, StorageContext, Document
from llama_index.vector_stores.qdrant import QdrantVectorStore

from qdrant_client import QdrantClient, AsyncQdrantClient

from utils.sentence_splitter import MySentenceSplitter
from utils.qdrant_helper import (
    sparse_doc_vectors,
    sparse_query_vectors,
    reciprocal_rank_fusion,
)

from config import (
    qdrant_host,
    qdrant_port,
    qdrant_collection_prefix,
    embed_model_path,
)


# ============================================================
# TEST CONFIGURATION
# ============================================================

TARGET_DIR = os.path.join("data", "2401")

# We intentionally index only this paper.
TEST_PAPER = "2401.00001"

# Only Computer Science collection for this test.
CATEGORY = "Computer Science"

MONTH = "2401"

COLLECTION_NAME = (
    f"{qdrant_collection_prefix}_{CATEGORY}_{MONTH}"
    .replace(" ", "_")
    .lower()
)

CHUNK_SIZE = 512
EMBED_BATCH_SIZE = 8
INSERT_BATCH_SIZE = 20
PARA_THRESHOLD = 200


# ============================================================
# DOCUMENT ID
# ============================================================

def get_unique_doc_id(paper_id="2401.00001", para_id=0):
    prefix = paper_id.replace(".", "")
    formatted_str = str(para_id).zfill(4)
    return prefix + formatted_str


def split_id_func(i, doc):
    prefix = doc.doc_id
    formatted_str = str(i).zfill(3)
    return int(prefix + formatted_str)


# ============================================================
# READ PAPER
# ============================================================

def read_paper(paper_id):
    doc_path = os.path.join(
        TARGET_DIR,
        paper_id,
        "doc.html"
    )

    if not os.path.isfile(doc_path):
        raise FileNotFoundError(
            f"doc.html not found:\n{doc_path}"
        )

    print(f"\nReading paper:")
    print(doc_path)

    with open(doc_path, "r", encoding="utf-8") as f:
        content = f.read()

    # HTML -> Markdown/text
    content = html2text.html2text(content)

    # Remove abstract heading/content before it
    if "###### Abstract" in content:
        content = content.split("###### Abstract", 1)[-1]

    # Remove references and acknowledgement sections
    for marker in [
        "## References",
        "## REFERENCES",
        "## REFERENCE",
        "## Reference",
        "## Acknowledgment",
    ]:
        if marker in content:
            content = content.split(marker, 1)[0]

    return content


# ============================================================
# CREATE PARAGRAPHS
# ============================================================

def create_paragraphs(content):

    paragraphs = blankline_tokenize(content)

    new_paragraphs = []

    cur_para = ""

    for paragraph in paragraphs:

        paragraph = paragraph.replace("\n", " ").strip()

        if not paragraph:
            continue

        if len(paragraph) < PARA_THRESHOLD:

            if len(paragraph) + len(cur_para.strip()) < CHUNK_SIZE:
                cur_para += paragraph + "\n"

            else:

                if cur_para.strip():
                    new_paragraphs.append(cur_para.strip())

                cur_para = paragraph

        else:

            if len(cur_para.strip()) > 0:

                if len(cur_para.strip()) >= PARA_THRESHOLD / 2:
                    new_paragraphs.append(cur_para.strip())

                cur_para = ""

            new_paragraphs.append(paragraph)

    if cur_para.strip():
        new_paragraphs.append(cur_para.strip())

    return new_paragraphs


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("OpenResearcher - Qdrant TEST INDEXING")
    print("=" * 70)

    print(f"Target directory : {TARGET_DIR}")
    print(f"Test paper       : {TEST_PAPER}")
    print(f"Category         : {CATEGORY}")
    print(f"Month            : {MONTH}")
    print(f"Collection       : {COLLECTION_NAME}")

    # --------------------------------------------------------
    # Check paper
    # --------------------------------------------------------

    paper_dir = os.path.join(TARGET_DIR, TEST_PAPER)
    doc_path = os.path.join(paper_dir, "doc.html")

    if not os.path.isdir(paper_dir):
        raise FileNotFoundError(
            f"Paper directory does not exist:\n{paper_dir}"
        )

    if not os.path.isfile(doc_path):
        raise FileNotFoundError(
            f"Paper HTML does not exist:\n{doc_path}"
        )

    print("\nPaper found:")
    print(doc_path)

    # --------------------------------------------------------
    # Load embedding model
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("Loading embedding model")
    print("=" * 70)

    print(f"Model: {embed_model_path}")
    print("Device: CPU")

    embed_model = HuggingFaceEmbedding(
        model_name=embed_model_path,
        device="cpu",
        embed_batch_size=EMBED_BATCH_SIZE,
        trust_remote_code=True,
    )

    print("Embedding model loaded.")

    # --------------------------------------------------------
    # Connect Qdrant
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("Connecting to Qdrant")
    print("=" * 70)

    client = QdrantClient(
        host=qdrant_host,
        port=qdrant_port,
    )

    aclient = AsyncQdrantClient(
        host=qdrant_host,
        port=qdrant_port,
    )

    print(
        f"Qdrant: http://{qdrant_host}:{qdrant_port}"
    )

    # --------------------------------------------------------
    # Check Qdrant connection
    # --------------------------------------------------------

    try:
        collections = client.get_collections()

        print("Qdrant connection successful.")

        existing = [
            collection.name
            for collection in collections.collections
        ]

        print("Existing collections:")

        if existing:
            for name in existing:
                print("  -", name)
        else:
            print("  No collections currently exist.")

    except Exception as e:

        print("\nQdrant connection FAILED.")
        print(e)
        raise

    # --------------------------------------------------------
    # Create Qdrant vector store
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("Preparing Qdrant collection")
    print("=" * 70)

    print("Collection:", COLLECTION_NAME)

    vector_store = QdrantVectorStore(
        collection_name=COLLECTION_NAME,
        client=client,
        aclient=aclient,
        enable_hybrid=True,
        batch_size=INSERT_BATCH_SIZE,
        sparse_doc_fn=sparse_doc_vectors,
        sparse_query_fn=sparse_query_vectors,
        hybrid_fusion_fn=reciprocal_rank_fusion,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    # --------------------------------------------------------
    # Read paper
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("Processing paper")
    print("=" * 70)

    content = read_paper(TEST_PAPER)

    print(
        f"Raw text length: {len(content):,} characters"
    )

    # --------------------------------------------------------
    # Split into paragraphs
    # --------------------------------------------------------

    paragraphs = create_paragraphs(content)

    print(
        f"Paragraph chunks created: {len(paragraphs)}"
    )

    if not paragraphs:
        raise RuntimeError(
            "No text chunks were created from the paper."
        )

    # --------------------------------------------------------
    # Create LlamaIndex Documents
    # --------------------------------------------------------

    documents = []

    for para_cnt, paragraph in enumerate(paragraphs):

        metadata = {
            "id": TEST_PAPER,
            "title": f"arXiv {TEST_PAPER}",
            "categories": ["cs.AI"],
            "paper_time": 20240101,
        }

        document = Document(
            text=paragraph,
            metadata=metadata,
            excluded_llm_metadata_keys=[
                "authors",
                "journal-ref",
                "categories",
            ],
            excluded_embed_metadata_keys=[
                "id",
                "authors",
            ],
        )

        unique_doc_id = get_unique_doc_id(
            paper_id=TEST_PAPER,
            para_id=para_cnt,
        )

        document.doc_id = unique_doc_id

        documents.append(document)

    print(
        f"LlamaIndex documents created: {len(documents)}"
    )

    # --------------------------------------------------------
    # Show first few chunks
    # --------------------------------------------------------

    print("\nFirst 3 chunks:")

    for i, document in enumerate(documents[:3]):

        print("\n" + "-" * 60)
        print(f"Chunk {i + 1}")
        print("-" * 60)

        print(
            document.text[:300].replace("\n", " ")
        )

    # --------------------------------------------------------
    # Sentence splitter
    # --------------------------------------------------------

    transformations = [
        MySentenceSplitter(
            chunk_size=CHUNK_SIZE,
            id_func=split_id_func,
        )
    ]

    # --------------------------------------------------------
    # Index into Qdrant
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING QDRANT INDEXING")
    print("=" * 70)

    print(
        "This may take some time because the embedding models "
        "are running on CPU."
    )

    print(
        f"Documents to index: {len(documents)}"
    )

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
        insert_batch_size=INSERT_BATCH_SIZE,
        transformations=transformations,
    )

    print("\n" + "=" * 70)
    print("INDEXING COMPLETE")
    print("=" * 70)

    print(
        f"Collection: {COLLECTION_NAME}"
    )

    # --------------------------------------------------------
    # Verify Qdrant collection
    # --------------------------------------------------------

    print("\nVerifying Qdrant collection...")

    collections = client.get_collections()

    collection_names = [
        collection.name
        for collection in collections.collections
    ]

    if COLLECTION_NAME in collection_names:

        print(
            f"SUCCESS: {COLLECTION_NAME} exists in Qdrant."
        )

        try:

            info = client.get_collection(
                COLLECTION_NAME
            )

            print(
                "Points:",
                info.points_count
            )

        except Exception as e:

            print(
                "Collection exists, but could not read "
                f"point count: {e}"
            )

    else:

        print(
            "WARNING: Collection was not found after indexing."
        )

    print("\nDONE.")