"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09
Date Last Modified: 2026-11-26
Module            : RAG
File              : retriever.py
About             : Knowledge base of (article, human summary) exemplar
                    pairs. Embeds every exemplar article once with
                    sentence-transformers/all-MiniLM-L6-v2 and answers
                    top-k cosine-similarity queries with a plain numpy dot
                    product -- no vector database is needed at this scale.
Revisions:
- 2026-09     Initial implementation.
- 2026-11-26  Re-added to the code bundle (was missing from the zip).
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

import numpy as np
from sentence_transformers import SentenceTransformer

_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

'''
Cached at module scope for the same reason llm_summarizer caches its
pipeline: loading the embedding model is expensive, so it happens once per
process, not once per query.
'''
_embedder = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(_EMBEDDING_MODEL)
    return _embedder


# Encodes texts into L2-normalised 384-dim vectors. Because every vector has
# unit length, cosine similarity between two of them is just their dot
# product.
def embed(texts: list[str]) -> np.ndarray:
    return _get_embedder().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


class KnowledgeBase:
    # `exemplars` are rows in the usual {id, article, reference_summary}
    # shape. Their articles are embedded once, here, and kept in memory.
    def __init__(self, exemplars: list[dict]):
        self.exemplars = exemplars
        self.matrix = embed([row["article"] for row in exemplars])

    # Returns the k exemplars most similar to `article_text`, best first,
    # each paired with its cosine-similarity score.
    def top_k(self, article_text: str, k: int = 2) -> list[tuple[dict, float]]:
        query = embed([article_text])[0]
        scores = self.matrix @ query
        best = np.argsort(-scores)[:k]
        return [(self.exemplars[i], float(scores[i])) for i in best]
