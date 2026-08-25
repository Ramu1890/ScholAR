from faiss_retriever import FAISSRetriever
from llm.chat_llm import chat


QUERY = (
    "What factors are important for sector rotation "
    "and predicting sector returns?"
)


def main():

    print("=" * 60)
    print("SCHOLAR FAISS PIPELINE TEST")
    print("=" * 60)

    print("\nLoading FAISS retriever...", flush=True)

    retriever = FAISSRetriever()

    print("\nRetrieving with FAISS...", flush=True)

    results = retriever.retrieve(
        QUERY,
        top_k=5
    )

    print(
        f"Retrieved {len(results)} sources",
        flush=True
    )

    if not results:
        raise RuntimeError(
            "FAISS returned no documents."
        )

    context_parts = []

    print("\nRetrieved sources:", flush=True)

    for i, result in enumerate(results):

        print(
            f"{i + 1}. "
            f"{result['id']} | "
            f"score={result['score']:.4f}",
            flush=True
        )

        context_parts.append(
            f"""
SOURCE {i + 1}
TITLE: {result['title']}

CONTENT:
{result['text']}
"""
        )

    context = "\n".join(context_parts)

    print(
        "\nContext prepared from "
        f"{len(results)} sources.",
        flush=True
    )

    print("\nCalling Groq...", flush=True)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a scientific research assistant. "
                "Answer ONLY from the supplied research sources. "
                "Do not invent information. "
                "If the evidence is insufficient, say so."
            )
        },
        {
            "role": "user",
            "content": f"""
Research question:

{QUERY}

Retrieved research sources:

{context}

Give a concise evidence-grounded answer.
Mention the relevant source titles where appropriate.
"""
        }
    ]

    answer = "".join(
        chat(messages)
    )

    print("\n" + "=" * 60)
    print("FAISS + GROQ ANSWER")
    print("=" * 60)

    print(answer)

    print("\n" + "=" * 60)
    print("FAISS PIPELINE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()