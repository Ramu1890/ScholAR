import sys

if sys.stdout is not None:
    sys.stdout.reconfigure(encoding="utf-8")

if sys.stderr is not None:
    sys.stderr.reconfigure(encoding="utf-8")
from llama_index.core.schema import QueryBundle

from service.qdrant_retriever import QdrantRetriever
from service.elastic_search_retriever import ElasticSearchRetriever
from service.hallucination_detector import detect_hallucinations

from llm.chat_llm import chat



QUERY = "What factors are important for sector rotation and predicting sector returns?"

QDRANT_URL = "http://localhost:12351/retrieve"
ELASTIC_URL = "http://localhost:12350/retrieve"

# IMPORTANT:
# Elasticsearch metadata for the current paper is:
# categories = ['q-fin.PM']
# paper_time = '2311'
CATEGORY = ["Quantitative Finance"]
MONTH = ["2311"]

# Keep this because this is the Qdrant collection that currently works.
QDRANT_COLLECTION = "openresearcher_computer_science_2401"


def main():

    print("=" * 60)
    print("SCHOLAR END-TO-END PIPELINE TEST")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. LOAD RETRIEVERS
    # ---------------------------------------------------------

    print("Loading Qdrant retriever...", flush=True)

    qdrant = QdrantRetriever(
        qdrant_api_url=QDRANT_URL
    )

    print("Loading Elasticsearch retriever...", flush=True)

    elastic = ElasticSearchRetriever(
        elastic_search_api_url=ELASTIC_URL
    )

    # ---------------------------------------------------------
    # 2. RETRIEVE DOCUMENTS
    # ---------------------------------------------------------

    print("\nRetrieving documents...", flush=True)

    query = QueryBundle(QUERY)

    # Qdrant
    print(
        "Calling Qdrant collection:",
        QDRANT_COLLECTION,
        flush=True
    )

    vector_nodes = qdrant.api_retrieve(
        query=QUERY,
        collection_name=QDRANT_COLLECTION
    )

    print(
        "Vector nodes:",
        len(vector_nodes),
        flush=True
    )

    # Elasticsearch / BM25
    print(
        "Calling Elasticsearch...",
        flush=True
    )

    bm25_nodes = elastic.custom_retrieve(
        query,
        CATEGORY,
        MONTH
    )

    print(
        "BM25 nodes:",
        len(bm25_nodes),
        flush=True
    )

    # ---------------------------------------------------------
    # 3. HYBRID COMBINATION
    # ---------------------------------------------------------

    nodes = vector_nodes + bm25_nodes

    if not nodes:
        raise RuntimeError(
            "No documents were retrieved."
        )

    print(
        "Combined nodes:",
        len(nodes),
        flush=True
    )

    # ---------------------------------------------------------
    # 4. REMOVE DUPLICATES + LIMIT EVIDENCE
    # ---------------------------------------------------------

    unique_nodes = []
    seen = set()

    for node in nodes:

        paper_id = node.node.metadata.get("id")

        text = node.node.text.strip()

        key = (
            paper_id,
            text
        )

        if key in seen:
            continue

        seen.add(key)
        unique_nodes.append(node)

    # Keep the highest-ranked retrieved evidence.
    unique_nodes.sort(
        key=lambda x: (
            x.score if x.score is not None else 0
        ),
        reverse=True
    )

    final_nodes = unique_nodes[:5]

    print(
        "\nReranker skipped due to Windows memory limitation.",
        flush=True
    )

    print(
        "Final evidence nodes:",
        len(final_nodes),
        flush=True
    )

    # ---------------------------------------------------------
    # 5. DISPLAY SOURCES
    # ---------------------------------------------------------

    print("\nRetrieved sources:", flush=True)

    for i, node in enumerate(final_nodes):

        title = node.node.metadata.get(
            "title",
            "Unknown paper"
        )

        paper_id = node.node.metadata.get(
            "id",
            "Unknown ID"
        )

        score = getattr(
            node,
            "score",
            None
        )

        print(
            f"{i + 1}. {paper_id} | {title} | score={score}",
            flush=True
        )

    # ---------------------------------------------------------
    # 6. BUILD CONTEXT
    # ---------------------------------------------------------

    context_parts = []

    for i, node in enumerate(final_nodes):

        title = node.node.metadata.get(
            "title",
            "Unknown paper"
        )

        paper_id = node.node.metadata.get(
            "id",
            "Unknown ID"
        )

        text = node.node.text[:6000]

        context_parts.append(
            f"""
SOURCE {i + 1}
PAPER ID: {paper_id}
TITLE: {title}

CONTENT:
{text}
"""
        )

    context = "\n".join(context_parts)

    print(
        "\nContext prepared from",
        len(final_nodes),
        "sources.",
        flush=True
    )

    # ---------------------------------------------------------
    # 7. GROQ
    # ---------------------------------------------------------

    print("\nCalling Groq...", flush=True)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a research assistant. "
                "Answer ONLY from the supplied research sources. "
                "Do not use outside knowledge. "
                "Do not invent facts. "
                "Every important claim must be supported by the "
                "retrieved sources. "
                "If the sources are insufficient, explicitly say so."
            )
        },
        {
            "role": "user",
            "content": f"""
Research question:

{QUERY}

Retrieved research sources:

{context}

Provide a concise, evidence-grounded answer.

For each major claim, identify the relevant SOURCE number.
"""
        }
    ]

    answer = "".join(
        chat(messages)
    )

    # ---------------------------------------------------------
    # 8. FINAL ANSWER
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL GROQ ANSWER")
    print("=" * 60)

    print(answer)

    # ---------------------------------------------------------
    # 9. HALLUCINATION DETECTION
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("HALLUCINATION DETECTION")
    print("=" * 60)

    hallucination_result = detect_hallucinations(
        answer=answer,
        retrieved_nodes=final_nodes,
        threshold=0.20
    )

    for item in hallucination_result["sentences"]:

        print(
            f"\n[{item['status']}] "
            f"score={item['score']}"
        )

        print(item["sentence"])

    print("\n" + "-" * 60)

    print(
        "Total sentences:",
        hallucination_result["total_sentences"]
    )

    print(
        "Supported sentences:",
        hallucination_result["supported_sentences"]
    )

    print(
        "Potentially unsupported:",
        hallucination_result["unsupported_sentences"]
    )

    print(
        "Support rate:",
        hallucination_result["support_rate"]
    )

    print(
        "Potential hallucination rate:",
        hallucination_result["hallucination_rate"]
    )

    # ---------------------------------------------------------
    # 10. PIPELINE COMPLETE
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()