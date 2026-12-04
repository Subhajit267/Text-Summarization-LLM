"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09
Date Last Modified: 2026-11-26
Module            : RAG
File              : rag_summarizer.py
About             : Retrieval-Augmented Generation summarizer. For each
                    article, retrieves the 2 most similar (article, human
                    summary) exemplars from a 150-article knowledge base
                    built from the TRAIN split, places them in a few-shot
                    prompt, and lets google/flan-t5-base write the summary.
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

from transformers import pipeline

from data.loader import load_articles
from rag.retriever import KnowledgeBase

_GENERATOR_MODEL = "google/flan-t5-base"

'''
The knowledge base comes from the TRAIN split while evaluation uses the
TEST split. The two never overlap, so an article can never retrieve its
own reference summary as an "example" -- without this the RAG scores
would be meaningless.
'''
_KB_SPLIT = "train"
_KB_SIZE = 150
_TOP_K = 2

'''
FLAN-T5-base reads at most 512 input tokens. These character budgets keep
instructions + 2 examples + the query article comfortably inside that
limit, so truncation can never cut off the trailing "Summary:" cue the
model needs in order to know where to start writing.
'''
_EXEMPLAR_ARTICLE_CHARS = 250
_QUERY_ARTICLE_CHARS = 600

_knowledge_base = None
_generator = None


def _get_knowledge_base() -> KnowledgeBase:
    global _knowledge_base
    if _knowledge_base is None:
        exemplars = load_articles(num_samples=_KB_SIZE, split=_KB_SPLIT)
        _knowledge_base = KnowledgeBase(exemplars)
    return _knowledge_base


def _get_generator():
    global _generator
    if _generator is None:
        _generator = pipeline("text2text-generation", model=_GENERATOR_MODEL)
    return _generator


def _build_prompt(article: str, exemplars: list[dict]) -> str:
    parts = [
        "Summarize the article at the end in 2-3 sentences, in the same "
        "style as the examples below.\n"
    ]
    for i, ex in enumerate(exemplars, start=1):
        parts.append(
            f"Example {i}:\n"
            f"Article: {ex['article'][:_EXEMPLAR_ARTICLE_CHARS]}\n"
            f"Summary: {ex['reference_summary']}\n"
        )
    parts.append(
        "Now summarize this article:\n"
        f"Article: {article[:_QUERY_ARTICLE_CHARS]}\n"
        "Summary:"
    )
    return "\n".join(parts)


# Returns the exemplars retrieved for one article (used by summarize_rag,
# and handy on its own for inspecting what retrieval picked).
def retrieve_exemplars(article: str, k: int = _TOP_K) -> list[tuple[dict, float]]:
    return _get_knowledge_base().top_k(article, k)


def summarize_rag(article: str) -> str:
    exemplars = [ex for ex, _ in retrieve_exemplars(article)]
    prompt = _build_prompt(article, exemplars)
    # max_new_tokens / min_new_tokens, NOT max_length / min_length: the
    # text2text pipeline otherwise defaults to 256 new tokens and silently
    # ignores max_length.
    result = _get_generator()(
        prompt,
        max_new_tokens=80,
        min_new_tokens=10,
        do_sample=False,
        truncation=True,
    )
    return result[0]["generated_text"].strip()


# Same signature as the extractive and llm batch helpers.
def summarize_dataset(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["rag_summary"] = summarize_rag(row["article"])
    return rows
