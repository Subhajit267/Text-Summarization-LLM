"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-24
Date Last Modified: 2026-09-24
Module            : RAG
File              : retriever.py
About             : Builds a searchable knowledge base of (article,
                    reference_summary) exemplar pairs and retrieves the
                    exemplars most semantically similar to a new article,
                    using sentence-embedding cosine similarity. This is the
                    "R" (retrieval) half of rag_summarizer.py's
                    retrieval-augmented generation pipeline.
Revisions:
- 2026-09-24  Initial implementation.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

import numpy as np
from sentence_transformers import SentenceTransformer

_EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

'''
Loaded lazily and cached at module scope, same reasoning as
llm/llm_summarizer.py's _summarizer: constructing the embedder loads model
weights from disk, which should happen once per process, not once per
article or once per knowledge base.
'''
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embedder


# Holds a fixed pool of exemplar articles (each with its own human
# reference_summary) as normalized sentence embeddings, and answers
# "which exemplars are most similar to this new article" queries via
# cosine similarity. Built once per process and reused for every article
# in the evaluation set.
class KnowledgeBase:
    def __init__(self, exemplars: list[dict]):
        self.exemplars = exemplars
        embedder = _get_embedder()
        texts = [row["article"] for row in exemplars]
        self.embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    # Returns the `k` exemplars whose articles are most similar in meaning
    # to `article_text`. Cosine similarity reduces to a plain dot product
    # here because every embedding (exemplars and query alike) is
    # normalized to unit length.
    def top_k(self, article_text: str, k: int = 3) -> list[dict]:
        embedder = _get_embedder()
        query = embedder.encode([article_text], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.embeddings @ query
        top_indices = np.argsort(-scores)[:k]
        return [self.exemplars[i] for i in top_indices]
