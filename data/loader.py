"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-13
Date Last Modified: 2026-09-13
Module            : DATA
File              : loader.py
About             : Loads a fixed-size subset of the CNN/DailyMail dataset
                    (Hermann et al., 2015) via Hugging Face `datasets`,
                    normalizing it into the {id, article, reference_summary}
                    shape that every downstream module (extractive, llm,
                    eval) expects.
Revisions:
- 2026-09-13  Initial implementation.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

from datasets import load_dataset

'''
The "3.0.0" config is the non-anonymized version of CNN/DailyMail (raw
article text plus multi-sentence "highlights" as the reference summary) --
the version almost every summarization paper benchmarks against, which
keeps our ROUGE/BERTScore numbers comparable to published baselines.

Loaded from "abisee/cnn_dailymail" (namespaced under the original
pointer-generator paper's author) rather than the bare "cnn_dailymail" --
the Hugging Face Hub now requires namespaced dataset ids, and the old
un-namespaced identifier no longer resolves.
'''
_DATASET_NAME = "abisee/cnn_dailymail"
_DATASET_CONFIG = "3.0.0"


# Returns `num_samples` articles from the requested split as a list of
# plain dicts -- kept dependency-free (no Hugging Face Dataset object) so
# the extractive/llm/eval modules don't need to know anything about
# Hugging Face's API, only this dict shape.
def load_articles(num_samples: int = 25, split: str = "test") -> list[dict]:
    dataset = load_dataset(_DATASET_NAME, _DATASET_CONFIG, split=f"{split}[:{num_samples}]")
    return [
        {
            "id": row["id"],
            "article": row["article"],
            "reference_summary": row["highlights"],
        }
        for row in dataset
    ]
