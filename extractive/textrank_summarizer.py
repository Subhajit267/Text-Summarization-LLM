"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-13
Date Last Modified: 2026-11-26
Module            : EXTRACTIVE
File              : textrank_summarizer.py
About             : Extractive baseline summarizer built on the TextRank
                    algorithm (via `sumy`). Selects and reorders existing
                    sentences from the source article rather than
                    generating new text, serving as the non-LLM comparison
                    point against llm/llm_summarizer.py.
Revisions:
- 2026-09-13  Initial implementation.
- 2026-11-26  Download NLTK Punkt data automatically if it is missing.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

import nltk
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.text_rank import TextRankSummarizer

'''
Fixed at 3 sentences rather than a percentage of article length --
CNN/DailyMail reference summaries average roughly 3-4 sentences, so this
keeps the extractive baseline directly comparable to both the reference
and the LLM summary instead of scaling with (and being unfairly rewarded
or punished by) article length.
'''
_DEFAULT_SENTENCE_COUNT = 3


# sumy's English tokenizer relies on NLTK's Punkt sentence-splitter data,
# which a fresh install does not ship with. Fetch it once if missing so a
# freshly cloned project runs without a manual nltk.download() step.
def _ensure_punkt() -> None:
    for resource, package in (("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab")):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


_ensure_punkt()


# Wraps sumy's TextRank pipeline so callers don't need to touch its
# parser/tokenizer API directly.
def summarize_extractive(text: str, sentence_count: int = _DEFAULT_SENTENCE_COUNT) -> str:
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = TextRankSummarizer()
    sentences = summarizer(parser.document, sentence_count)
    return " ".join(str(sentence) for sentence in sentences)


# Batch helper: adds an "extractive_summary" key to every row in-place and
# returns the same list, so main.py can chain summarizers on one dataset.
def summarize_dataset(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["extractive_summary"] = summarize_extractive(row["article"])
    return rows
