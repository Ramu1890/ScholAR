import time
import json
from pathlib import Path

from llama_index.core.schema import QueryBundle

from init import hybrid_retriever


# ============================================================
# OPENRESEARCHER RETRIEVAL EVALUATION
# ============================================================

RESULTS_FILE = "retrieval_evaluation_results.json"


TEST_CASES = [
    {
        "id": "Q1",
        "query": "large language models",
        "expected_category": "Computer Science",
        "expected_paper_id": "2401.00003",
        "expected_title": (
            "Generative Inverse Design of Metamaterials "
            "with Functional Responses by Interpretable Learning"
        ),
    },
    {
        "id": "Q2",
        "query": "metamaterials inverse design interpretable learning",
        "expected_category": "Computer Science",
        "expected_paper_id": "2401.00003",
        "expected_title": (
            "Generative Inverse Design of Metamaterials "
            "with Functional Responses by Interpretable Learning"
        ),
    },
    {
        "id": "Q3",
        "query": "sector rotation factor model financial markets",
        "expected_category": "Quantitative Finance",
        "expected_paper_id": "2401.00001",
        "expected_title": (
            "Sector Rotation by Factor Model and Fundamental Analysis"
        ),
    },
    {
        "id": "Q4",
        "query": "financial market sector rotation",
        "expected_category": "Quantitative Finance",
        "expected_paper_id": "2401.00001",
        "expected_title": (
            "Sector Rotation by Factor Model and Fundamental Analysis"
        ),
    },
]


# ============================================================
# HELPERS
# ============================================================

def normalize_title(title):
    if title is None:
        return ""

    return " ".join(str(title).lower().split())


def get_node_id(node):
    return node.node.metadata.get("id")


def get_node_title(node):
    return node.node.metadata.get(
        "title",
        "NO TITLE"
    )


def get_node_category(node):
    categories = node.node.metadata.get(
        "categories",
        []
    )

    if isinstance(categories, str):
        return categories

    if isinstance(categories, list):
        return ", ".join(categories)

    return str(categories)


def is_relevant(node, expected_paper_id, expected_title):
    node_id = get_node_id(node)

    if node_id == expected_paper_id:
        return True

    node_title = normalize_title(
        get_node_title(node)
    )

    expected_title = normalize_title(
        expected_title
    )

    if (
        expected_title
        and node_title == expected_title
    ):
        return True

    return False


# ============================================================
# METRIC CALCULATIONS
# ============================================================

def reciprocal_rank(nodes, expected_paper_id, expected_title):

    for index, node in enumerate(nodes, start=1):

        if is_relevant(
            node,
            expected_paper_id,
            expected_title
        ):
            return 1.0 / index

    return 0.0


def hit_at_k(
    nodes,
    expected_paper_id,
    expected_title,
    k
):

    top_k = nodes[:k]

    for node in top_k:

        if is_relevant(
            node,
            expected_paper_id,
            expected_title
        ):
            return 1

    return 0


def precision_at_k(
    nodes,
    expected_paper_id,
    expected_title,
    k
):

    top_k = nodes[:k]

    if not top_k:
        return 0.0

    relevant = 0

    for node in top_k:

        if is_relevant(
            node,
            expected_paper_id,
            expected_title
        ):
            relevant += 1

    return relevant / len(top_k)


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 70)
    print("OPENRESEARCHER RETRIEVAL EVALUATION")
    print("=" * 70)

    results = []

    reciprocal_ranks = []

    hit5_values = []

    hit10_values = []

    precision5_values = []

    precision10_values = []

    latencies = []


    # ========================================================
    # RUN TEST CASES
    # ========================================================

    for test in TEST_CASES:

        test_id = test["id"]

        query = test["query"]

        expected_category = test["expected_category"]

        expected_paper_id = test["expected_paper_id"]

        expected_title = test["expected_title"]


        print()
        print("-" * 70)

        print(
            f"{test_id}: {query}"
        )

        print(
            "Expected category:",
            expected_category
        )

        print(
            "Expected paper:",
            expected_paper_id
        )


        start_time = time.perf_counter()


        try:

            nodes = hybrid_retriever.retrieve(
                QueryBundle(query)
            )

            success = True

        except Exception as e:

            print(
                "ERROR:",
                repr(e)
            )

            nodes = []

            success = False


        elapsed = (
            time.perf_counter()
            - start_time
        )

        latency_ms = elapsed * 1000


        latencies.append(
            latency_ms
        )


        print(
            "Retrieved:",
            len(nodes)
        )

        print(
            "Latency:",
            f"{latency_ms:.2f} ms"
        )


        # ====================================================
        # TOP 10
        # ====================================================

        print()
        print("TOP RESULTS:")


        for rank, node in enumerate(
            nodes[:10],
            start=1
        ):

            print(
                f"{rank}.",
                get_node_id(node),
                "|",
                get_node_title(node),
                "| category:",
                get_node_category(node),
                "| score:",
                node.score
            )


        # ====================================================
        # METRICS
        # ====================================================

        rr = reciprocal_rank(
            nodes,
            expected_paper_id,
            expected_title
        )

        hit5 = hit_at_k(
            nodes,
            expected_paper_id,
            expected_title,
            5
        )

        hit10 = hit_at_k(
            nodes,
            expected_paper_id,
            expected_title,
            10
        )

        p5 = precision_at_k(
            nodes,
            expected_paper_id,
            expected_title,
            5
        )

        p10 = precision_at_k(
            nodes,
            expected_paper_id,
            expected_title,
            10
        )


        reciprocal_ranks.append(rr)

        hit5_values.append(hit5)

        hit10_values.append(hit10)

        precision5_values.append(p5)

        precision10_values.append(p10)


        print()
        print("METRICS:")

        print(
            "MRR contribution:",
            f"{rr:.4f}"
        )

        print(
            "Hit@5:",
            hit5
        )

        print(
            "Hit@10:",
            hit10
        )

        print(
            "Precision@5:",
            f"{p5:.4f}"
        )

        print(
            "Precision@10:",
            f"{p10:.4f}"
        )


        # ====================================================
        # STORE RESULT
        # ====================================================

        top_results = []

        for rank, node in enumerate(
            nodes[:10],
            start=1
        ):

            top_results.append(
                {
                    "rank": rank,
                    "id": get_node_id(node),
                    "title": get_node_title(node),
                    "category": get_node_category(node),
                    "score": node.score,
                }
            )


        results.append(
            {
                "test_id": test_id,
                "query": query,
                "expected_category": expected_category,
                "expected_paper_id": expected_paper_id,
                "expected_title": expected_title,
                "success": success,
                "retrieved_count": len(nodes),
                "latency_ms": latency_ms,
                "mrr": rr,
                "hit_at_5": hit5,
                "hit_at_10": hit10,
                "precision_at_5": p5,
                "precision_at_10": p10,
                "top_results": top_results,
            }
        )


    # ========================================================
    # AGGREGATE METRICS
    # ========================================================

    number_of_tests = len(TEST_CASES)


    if number_of_tests > 0:

        mean_mrr = (
            sum(reciprocal_ranks)
            / number_of_tests
        )

        mean_hit5 = (
            sum(hit5_values)
            / number_of_tests
        )

        mean_hit10 = (
            sum(hit10_values)
            / number_of_tests
        )

        mean_precision5 = (
            sum(precision5_values)
            / number_of_tests
        )

        mean_precision10 = (
            sum(precision10_values)
            / number_of_tests
        )

        mean_latency = (
            sum(latencies)
            / number_of_tests
        )

    else:

        mean_mrr = 0.0
        mean_hit5 = 0.0
        mean_hit10 = 0.0
        mean_precision5 = 0.0
        mean_precision10 = 0.0
        mean_latency = 0.0


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    summary = {

        "number_of_queries":
            number_of_tests,

        "mean_mrr":
            mean_mrr,

        "hit_at_5":
            mean_hit5,

        "hit_at_10":
            mean_hit10,

        "precision_at_5":
            mean_precision5,

        "precision_at_10":
            mean_precision10,

        "mean_latency_ms":
            mean_latency,
    }


    print()
    print("=" * 70)
    print("FINAL EVALUATION RESULTS")
    print("=" * 70)

    print(
        "Queries:",
        number_of_tests
    )

    print(
        "MRR:",
        f"{mean_mrr:.4f}"
    )

    print(
        "Hit@5:",
        f"{mean_hit5:.4f}"
    )

    print(
        "Hit@10:",
        f"{mean_hit10:.4f}"
    )

    print(
        "Precision@5:",
        f"{mean_precision5:.4f}"
    )

    print(
        "Precision@10:",
        f"{mean_precision10:.4f}"
    )

    print(
        "Average latency:",
        f"{mean_latency:.2f} ms"
    )


    # ========================================================
    # SAVE JSON
    # ========================================================

    output = {

        "summary": summary,

        "test_cases": results,
    }


    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )


    print()
    print(
        "Results saved to:",
        RESULTS_FILE
    )

    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()