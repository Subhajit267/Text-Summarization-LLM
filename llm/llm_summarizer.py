"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-13
Date Last Modified: 2026-11-26
Module            : LLM
File              : llm_summarizer.py
About             : Abstractive summarizer used as the comparison point
                    against extractive/textrank_summarizer.py. Runs
                    sshleifer/distilbart-cnn-12-6 -- a distilled BART model
                    fine-tuned specifically for news summarization -- fully
                    locally via Hugging Face `transformers`, so the project
                    needs no paid API key to generate LLM summaries.
Revisions:
- 2026-09-13  Initial implementation.
- 2026-11-26  Documented the decoding settings actually in effect.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

from transformers import pipeline

_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

'''
Loaded lazily and cached at module scope instead of inside
summarize_llm(): building the pipeline loads the model weights and
tokenizer from disk, which is expensive enough that doing it once per
process -- not once per article -- is the difference between a few
seconds and several minutes for a batch run.
'''
_summarizer = None


def _get_summarizer():
    global _summarizer
    if _summarizer is None:
        _summarizer = pipeline("summarization", model=_MODEL_NAME)
    return _summarizer


# Generates a single abstractive summary for one article.
def summarize_llm(text: str, max_length: int = 130, min_length: int = 30) -> str:
    summarizer = _get_summarizer()
    # truncation=True is required because news articles routinely exceed
    # DistilBART's 1024-token input limit; without it, the call raises
    # instead of summarizing the first 1024 tokens.
    #
    # Decoding: the checkpoint's own summarization defaults still apply --
    # beam search with num_beams=4, length_penalty=2.0,
    # no_repeat_ngram_size=3 -- only the length bounds are overridden here.
    # With do_sample=False this is fully deterministic.
    result = summarizer(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        truncation=True,
    )
    return result[0]["summary_text"]


# Batch helper mirroring extractive.summarize_dataset's signature so
# main.py can invoke both summarizers identically.
def summarize_dataset(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["llm_summary"] = summarize_llm(row["article"])
    return rows
