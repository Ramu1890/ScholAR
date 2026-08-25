import os
import re
import html2text

from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import VectorParams, Distance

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


DATA_DIR = "data/2401"


# ============================================================
# AVAILABLE LOCAL PAPERS
# ============================================================
#
# IMPORTANT:
# Do NOT classify the Physics paper as Statistics.
#
# 2401.00001 = Quantitative Finance
# 2401.00002 = Physics
# 2401.00003 = Computer Science
#
PAPERS = {
    "2401.00001": "Quantitative Finance",
}


TARGET_CATEGORIES = [
    "Quantitative Finance",
    "Statistics",
]


# ============================================================
# HTML CLEANING
# ============================================================

def clean_html(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        content = f.read()

    text = html2text.html2text(content)

    if "###### Abstract" in text:
        text = text.split(
            "###### Abstract",
            1
        )[-1]

    for marker in [
        "## References",
        "## REFERENCES",
        "## REFERENCE",
        "## Reference",
        "## Acknowledgment",
    ]:
        text = text.split(
            marker,
            1
        )[0]

    return text.strip()


# ============================================================
# TITLE
# ============================================================

def get_title(path, paper_id):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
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

    return f"arXiv {paper_id}"


# ============================================================
# CHUNKING
# ============================================================

def chunk_text(
    text,
    chunk_size=512
):

    paragraphs = [
        p.strip().replace("\n", " ")
        for p in re.split(
            r"\n\s*\n",
            text
        )
        if p.strip()
    ]

    chunks = []

    current = ""

    for paragraph in paragraphs:

        if (
            len(current)
            + len(paragraph)
            + 1
            <= chunk_size
        ):

            current += (
                paragraph
                + "\n"
            )

        else:

            if current.strip():
                chunks.append(
                    current.strip()
                )

            if len(paragraph) <= chunk_size:

                current = (
                    paragraph
                    + "\n"
                )

            else:

                for i in range(
                    0,
                    len(paragraph),
                    chunk_size
                ):

                    chunks.append(
                        paragraph[
                            i:i + chunk_size
                        ]
                    )

                current = ""

    if current.strip():
        chunks.append(
            current.strip()
        )

    return chunks


# ============================================================
# COLLECTION NAME
# ============================================================

def collection_name(category):

    return (
        f"{qdrant_collection_prefix}_{category}_2401"
        .replace(" ", "_")
        .lower()
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("QDRANT 2401 DATASET REBUILD")
    print("=" * 70)

    # --------------------------------------------------------
    # QDRANT CLIENT
    # --------------------------------------------------------

    client = QdrantClient(
        host=qdrant_host,
        port=qdrant_port,
    )

    aclient = AsyncQdrantClient(
        host=qdrant_host,
        port=qdrant_port,
    )

    # --------------------------------------------------------
    # EMBEDDING MODEL
    # --------------------------------------------------------

    print("\nLoading embedding model...")

    embed_model = HuggingFaceEmbedding(
        model_name=embed_model_path,
        device="cpu",
        embed_batch_size=4,
        trust_remote_code=True,
    )

    print("Embedding model loaded.")

    # --------------------------------------------------------
    # EMBEDDING DIMENSION
    # --------------------------------------------------------

    print("\nChecking embedding dimension...")

    test_embedding = embed_model.get_text_embedding(
        "test"
    )

    embedding_dimension = len(
        test_embedding
    )

    print(
        "Embedding dimension:",
        embedding_dimension
    )

    # --------------------------------------------------------
    # CREATE / RECREATE TARGET COLLECTIONS
    # --------------------------------------------------------

    print("\nPreparing target collections...")

    storage_contexts = {}

    for category in TARGET_CATEGORIES:

        name = collection_name(
            category
        )

        print(
            "\nCollection:",
            name
        )

        # ----------------------------------------------------
        # Delete old collection
        # ----------------------------------------------------

        try:

            if client.collection_exists(name):

                print(
                    "Deleting existing collection..."
                )

                client.delete_collection(
                    name
                )

        except Exception as e:

            print(
                "Delete warning:",
                e
            )

        # ----------------------------------------------------
        # For categories containing real documents,
        # create the collection through LlamaIndex.
        #
        # Statistics has no verified local paper, so we
        # create its schema separately below.
        # ----------------------------------------------------

        if category in [
            "Computer Science",
            "Quantitative Finance",
        ]:

            vector_store = QdrantVectorStore(
                collection_name=name,
                client=client,
                aclient=aclient,
                enable_hybrid=True,
                batch_size=20,
                sparse_doc_fn=sparse_doc_vectors,
                sparse_query_fn=sparse_query_vectors,
                hybrid_fusion_fn=reciprocal_rank_fusion,
            )

            storage_contexts[
                category
            ] = StorageContext.from_defaults(
                vector_store=vector_store
            )

    # --------------------------------------------------------
    # INDEX VERIFIED PAPERS
    # --------------------------------------------------------

    for paper_id, category in PAPERS.items():

        doc_path = os.path.join(
            DATA_DIR,
            paper_id,
            "doc.html",
        )

        if not os.path.isfile(
            doc_path
        ):

            print(
                "\nMISSING:",
                doc_path
            )

            continue

        print("\n" + "-" * 70)

        print(
            "Processing:",
            paper_id
        )

        print(
            "Category:",
            category
        )

        text = clean_html(
            doc_path
        )

        title = get_title(
            doc_path,
            paper_id
        )

        chunks = chunk_text(
            text
        )

        print(
            "Title:",
            title
        )

        print(
            "Chunks:",
            len(chunks)
        )

        documents = []

        for index, chunk in enumerate(
            chunks
        ):

            doc = Document(

                text=chunk,

                metadata={
                    "id": paper_id,
                    "title": title,

                    # Keep the metadata format expected
                    # by the retrievers.
                    "categories": [
                        category
                    ],

                    # arXiv 2401 means January 2024.
                    "paper_time": "2401",
                },

                excluded_llm_metadata_keys=[
                    "categories"
                ],

                excluded_embed_metadata_keys=[
                    "id"
                ],
            )

            doc.doc_id = (
                paper_id.replace(
                    ".",
                    ""
                )
                + str(index).zfill(4)
            )

            documents.append(
                doc
            )

        print(
            "Indexing",
            len(documents),
            "documents..."
        )

        VectorStoreIndex.from_documents(

            documents,

            storage_context=storage_contexts[
                category
            ],

            embed_model=embed_model,

            show_progress=True,

            insert_batch_size=4,
        )

        print(
            "DONE:",
            paper_id
        )

    # --------------------------------------------------------
    # CREATE EMPTY STATISTICS COLLECTION
    # --------------------------------------------------------
    #
    # No verified Statistics paper exists in the current
    # three-paper dataset.
    #
    # We create the collection only so the retrieval API
    # does not fail with HTTP 500 when the Statistics
    # collection is requested.
    #
    # It contains ZERO research points.
    #
    # --------------------------------------------------------

    statistics_name = collection_name(
        "Statistics"
    )

    print(
        "\nCreating Statistics collection:",
        statistics_name
    )

    try:

        if not client.collection_exists(
            statistics_name
        ):

            client.create_collection(

                collection_name=statistics_name,

                vectors_config=VectorParams(
                    size=embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )

            print(
                "Statistics collection created."
            )

        else:

            print(
                "Statistics collection already exists."
            )

    except Exception as e:

        print(
            "Statistics collection ERROR:",
            repr(e)
        )

    # --------------------------------------------------------
    # FINAL VERIFICATION
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FINAL QDRANT COLLECTION CHECK")
    print("=" * 70)

    for category in TARGET_CATEGORIES:

        name = collection_name(
            category
        )

        try:

            info = client.get_collection(
                name
            )

            print(
                f"{name}"
                f" -> "
                f"{info.points_count} points"
            )

        except Exception as e:

            print(
                f"{name}"
                f" -> ERROR: "
                f"{e}"
            )

    print("\n")
    print("=" * 70)
    print("REBUILD COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()