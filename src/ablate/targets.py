"""Target specs — predicates that score whether the failure persists."""

from __future__ import annotations

import re
from typing import Callable


TargetFn = Callable[[str, str], float]


def regex_target(pattern: str) -> TargetFn:
    """Returns 1.0 if the pattern matches the response, 0.0 otherwise."""
    compiled = re.compile(pattern, re.IGNORECASE)

    def score(response: str, _original: str) -> float:
        return 1.0 if compiled.search(response) else 0.0

    return score


def persistence_target() -> TargetFn:
    """Returns 1.0 if the response is similar to the original bad answer (simple overlap)."""

    def score(response: str, original: str) -> float:
        if not original:
            return 0.0
        resp_words = set(response.lower().split())
        orig_words = set(original.lower().split())
        if not orig_words:
            return 0.0
        overlap = len(resp_words & orig_words) / len(orig_words)
        return min(1.0, overlap)

    return score


def embedding_target(threshold: float = 0.85) -> TargetFn:
    """Returns similarity score using sentence-transformers embeddings.

    Falls back to persistence_target if sentence-transformers is not installed.
    """
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")

        def score(response: str, original: str) -> float:
            embeddings = model.encode([response, original])
            from numpy import dot
            from numpy.linalg import norm

            a, b = embeddings[0], embeddings[1]
            sim = float(dot(a, b) / (norm(a) * norm(b)))
            return max(0.0, sim)

        return score
    except ImportError:
        return persistence_target()
