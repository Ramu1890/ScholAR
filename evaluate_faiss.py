from faiss_retriever import FAISSRetriever


TEST_CASES = [
    {
        "query": "What is sector rotation?",
        "expected": "2401.00001"
    },
    {
        "query": "What factors predict sector returns?",
        "expected": "2401.00001"
    },
    {
        "query": "How does momentum affect sector rotation?",
        "expected": "2401.00001"
    },
    {
        "query": "How are fundamental factors used?",
        "expected": "2401.00001"
    },
    {
        "query": "How does the neural network improve prediction?",
        "expected": "2401.00001"
    }
]


def main():

    print("=" * 70)
    print("FAISS RETRIEVAL EVALUATION")
    print("=" * 70)

    retriever = FAISSRetriever()

    total = len(TEST_CASES)

    hit_at_1 = 0
    hit_at_3 = 0
    reciprocal_rank_sum = 0.0

    for i, test in enumerate(TEST_CASES, 1):

        query = test["query"]
        expected = test["expected"]

        results = retriever.retrieve(
            query,
            top_k=5
        )

        ids = [
            result["id"]
            for result in results
        ]

        print(f"\nTEST {i}")
        print(f"Query: {query}")
        print(f"Expected: {expected}")
        print(f"Retrieved: {ids}")

        # -----------------------------------------------------
        # Hit@1
        # -----------------------------------------------------

        if len(ids) >= 1 and ids[0] == expected:
            hit_at_1 += 1

        # -----------------------------------------------------
        # Hit@3
        # -----------------------------------------------------

        if expected in ids[:3]:
            hit_at_3 += 1

        # -----------------------------------------------------
        # Reciprocal Rank
        # -----------------------------------------------------

        rank = None

        for position, doc_id in enumerate(ids, 1):

            if doc_id == expected:
                rank = position
                break

        if rank is not None:
            reciprocal_rank_sum += 1.0 / rank

    # ---------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------

    hit1 = hit_at_1 / total
    hit3 = hit_at_3 / total
    mrr = reciprocal_rank_sum / total

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print(
        f"Total test queries : {total}"
    )

    print(
        f"Hit@1              : {hit1:.4f}"
    )

    print(
        f"Hit@3              : {hit3:.4f}"
    )

    print(
        f"MRR                 : {mrr:.4f}"
    )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()