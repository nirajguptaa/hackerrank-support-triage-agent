"""
retriever.py — TF-IDF retrieval over the support corpus.
Completely deterministic; no randomness, no external API calls.
"""
import re
from typing import List, Dict, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LOW_CONFIDENCE_THRESHOLD = 0.08
MEDIUM_CONFIDENCE_THRESHOLD = 0.15


def _clean(text: str) -> str:
    """Lightweight normalisation: lowercase, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class Retriever:
    def __init__(self, docs: List[Dict]):
        self.docs = docs
        self._texts = [_clean(d["title"] + " " + d["text"]) for d in docs]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.90,
            min_df=1,
            sublinear_tf=True,
        )
        if self._texts:
            self._matrix = self._vectorizer.fit_transform(self._texts)
        else:
            self._matrix = None

    def search(self, query: str, top_k: int = 2) -> List[Tuple[Dict, float]]:
        """Return top_k (doc, score) pairs, score in [0,1]."""
        if self._matrix is None or not query.strip():
            return []
        q_vec = self._vectorizer.transform([_clean(query)])
        scores = cosine_similarity(q_vec, self._matrix).flatten()
        indices = scores.argsort()[::-1][:top_k]
        return [(self.docs[i], float(scores[i])) for i in indices]

    def top_score(self, query: str) -> float:
        results = self.search(query, top_k=1)
        return results[0][1] if results else 0.0

    def is_low_confidence(self, query: str) -> bool:
        return self.top_score(query) < LOW_CONFIDENCE_THRESHOLD

    def is_medium_confidence(self, query: str) -> bool:
        score = self.top_score(query)
        return LOW_CONFIDENCE_THRESHOLD <= score < MEDIUM_CONFIDENCE_THRESHOLD