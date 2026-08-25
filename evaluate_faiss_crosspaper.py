from faiss_retriever import FAISSRetriever


def main():
    print("=" * 70)
    print("FAISS CROSS-PAPER RETRIEVAL EVALUATION")
    print("=" * 70)

    retriever = FAISSRetriever()

    tests = [
        {
            "query": "How do momentum and short-term reversion influence sector rotation?",
            "expected": "2401.00001",
        },
        {
            "query": "How are fundamental indicators such as PE, PB, EV-to-EBITDA and dividend yield used to predict sector returns?",
            "expected": "2401.00001",
        },
        {
            "query": "How are relativistic protons accelerated to GeV energies during a solar flare?",
            "expected": "2401.00002",
        },
        {
            "query": "What evidence shows that the July 17 2023 solar flare produced relativistic protons?",
            "expected": "2401.00002",
        },
        {
            "query": "How can interpretable learning be used for generative inverse design of metamaterials with functional responses?",
            "expected": "2401.00003",
        },
        {
            "query": "How does generative inverse design produce metamaterials with desired functional properties?",
            "expected": "2401.00003",
        },
    ]

    hit1 = 0
    hit3 = 0
    reciprocal_rank_sum = 0.0

    for i, test in enumerate(tests, 1):

        query = test["query"]
        expected = test["expected"]

        results = retriever.retrieve(query, top_k=5)

        retrieved_ids = [
            str(x["id"])
            for x in results
        ]

        rank = None

        for position, paper_id in enumerate(retrieved_ids, 1):
            if paper_id == expected:
                rank = position
                break

        if rank == 1:
            hit1 += 1

        if rank is not None and rank <= 3:
            hit3 += 1

        if rank is not None:
            reciprocal_rank_sum += 1.0 / rank

        print()
        print(f"TEST {i}")
        print(f"Query:     {query}")
        print(f"Expected:  {expected}")
        print(f"Retrieved: {retrieved_ids}")

        if rank is None:
            print("Rank: NOT FOUND")
        else:
            print(f"Rank: {rank}")

    total = len(tests)

    hit1_score = hit1 / total
    hit3_score = hit3 / total
    mrr = reciprocal_rank_sum / total

    print()
    print("=" * 70)
    print("CROSS-PAPER EVALUATION RESULTS")
    print("=" * 70)

    print(f"Total test queries : {total}")
    print(f"Hit@1              : {hit1_score:.4f}")
    print(f"Hit@3              : {hit3_score:.4f}")
    print(f"MRR                : {mrr:.4f}")

    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()