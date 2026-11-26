"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-24
Date Last Modified: 2026-09-24
Module            : RAG
File              : rag_summarizer.py
About             : Retrieval-Augmented Generation summarizer. For each
                    article, retrieves the most similar (article,
                    reference_summary) exemplars from a knowledge base built
                    from a separate pool of CNN/DailyMail articles (see
                    retriever.py), then prompts FLAN-T5 -- an
                    instruction-tuned generative model, chosen specifically
                    because it can follow a "here are examples, now do the
                    same" instruction, unlike llm/llm_summarizer.py's
                    DistilBART, which only ever summarizes -- with those
                    exemplars as few-shot context. Serves as the third
                    summarization method compared against
                    extractive/textrank_summarizer.py and
                    llm/llm_summarizer.py.
Revisions:
- 2026-09-24  Initial implementation.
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

_MODEL_NAME = "google/flan-t5-base"

'''
The knowledge base is built from the "train" split rather than "test" --
the same split our 25 evaluated articles come from -- specifically so an
article can never retrieve itself (or another copy of its own answer) as
an exemplar. That would make the "retrieval" step trivial and the
resulting ROUGE/BERTScore numbers meaningless.
'''
_KB_SPLIT = "train"
_KB_SIZE = 150
_TOP_K = 2

'''
FLAN-T5-base's encoder has a 512-token input limit. These character
budgets are sized so that a full prompt (instructions + _TOP_K exemplars
+ the new article) stays comfortably inside that limit -- with room to
spare -- so the trailing "Now summarize this article ... Summary:" cue
is never at risk of being truncated away before the model even sees it.
'''
_EXEMPLAR_ARTICLE_CHARS = 250
_QUERY_ARTICLE_CHARS = 600

_generator = None
_knowledge_base = None


def _get_generator():
    global _generator
    if _generator is None:
        _generator = pipeline("text2text-generation", model=_MODEL_NAME)
    return _generator


def _get_knowledge_base():
    global _knowledge_base
    if _knowledge_base is None:
        exemplars = load_articles(num_samples=_KB_SIZE, split=_KB_SPLIT)
        _knowledge_base = KnowledgeBase(exemplars)
    return _knowledge_base


# Builds the few-shot prompt: a short instruction, `_TOP_K` retrieved
# (article snippet, human summary) pairs as worked examples, then the new
# article with the answer left blank for FLAN-T5 to fill in.
def _build_prompt(article: str, exemplars: list[dict]) -> str:
    lines = [
        "Summarize the article at the end in 2-3 sentences, in the same "
        "style as the examples below."
    ]
    for i, exemplar in enumerate(exemplars, start=1):
        snippet = exemplar["article"][:_EXEMPLAR_ARTICLE_CHARS]
        lines.append(f"\nExample {i}:\nArticle: {snippet}\nSummary: {exemplar['reference_summary']}")
    query_snippet = article[:_QUERY_ARTICLE_CHARS]
    lines.append(f"\nNow summarize this article:\nArticle: {query_snippet}\nSummary:")
    return "\n".join(lines)


# Generates a single RAG summary for one article: retrieve exemplars,
# build the few-shot prompt, generate.
def summarize_rag(article: str, top_k: int = _TOP_K) -> str:
    knowledge_base = _get_knowledge_base()
    exemplars = knowledge_base.top_k(article, k=top_k)
    prompt = _build_prompt(article, exemplars)

    # max_new_tokens/min_new_tokens (rather than max_length/min_length) are
    # used deliberately: FLAN-T5's pipeline defaults to generating up to
    # 256 new tokens regardless of max_length, so max_length alone is
    # silently overridden unless the *_new_tokens form is used instead.
    generator = _get_generator()
    result = generator(
        prompt,
        max_new_tokens=80,
        min_new_tokens=10,
        do_sample=False,
        truncation=True,
    )
    return result[0]["generated_text"].strip()


# Batch helper mirroring extractive.summarize_dataset and
# llm.summarize_dataset's signature so main.py can invoke all three
# summarizers identically.
def summarize_dataset(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["rag_summary"] = summarize_rag(row["article"])
    return rows
