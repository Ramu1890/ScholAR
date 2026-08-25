import re
from typing import List, Dict, Any


def split_sentences(text: str) -> List[str]:
    """Split generated answer into reasonably sized sentences."""
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        s.strip()
        for s in sentences
        if len(s.strip()) >= 20
    ]


def word_set(text: str):
    return set(
        re.findall(
            r"\b[a-zA-Z0-9][a-zA-Z0-9-]*\b",
            text.lower()
        )
    )


def support_score(sentence: str, evidence: str) -> float:
    """
    Simple lexical evidence-support score.

    Measures how many meaningful words from the generated
    sentence also occur in the retrieved evidence.
    """

    sentence_words = word_set(sentence)
    evidence_words = word_set(evidence)

    if not sentence_words:
        return 0.0

    overlap = sentence_words.intersection(evidence_words)

    return len(overlap) / len(sentence_words)


def detect_hallucinations(
    answer: str,
    retrieved_nodes,
    threshold: float = 0.20
) -> Dict[str, Any]:

    evidence_parts = []

    for node in retrieved_nodes:
        try:
            evidence_parts.append(node.node.text)
        except AttributeError:
            evidence_parts.append(str(node))

    evidence = "\n".join(evidence_parts)

    sentences = split_sentences(answer)

    results = []

    supported_count = 0
    unsupported_count = 0

    for sentence in sentences:

        score = support_score(
            sentence,
            evidence
        )

        supported = score >= threshold

        if supported:
            supported_count += 1
            status = "SUPPORTED"
        else:
            unsupported_count += 1
            status = "POTENTIALLY_UNSUPPORTED"

        results.append({
            "sentence": sentence,
            "score": round(score, 4),
            "status": status
        })

    total = len(results)

    if total > 0:
        support_rate = supported_count / total
        hallucination_rate = unsupported_count / total
    else:
        support_rate = 0.0
        hallucination_rate = 0.0

    return {
        "sentences": results,
        "total_sentences": total,
        "supported_sentences": supported_count,
        "unsupported_sentences": unsupported_count,
        "support_rate": round(support_rate, 4),
        "hallucination_rate": round(hallucination_rate, 4),
    }