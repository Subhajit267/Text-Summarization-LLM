<div align="center">

# Text Summarization using LLM

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CNN%2FDailyMail-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Course](https://img.shields.io/badge/Course-AI%20Assignment-orange)

A three-way comparative study of extractive, abstractive, and retrieval-augmented (RAG) summarization — TextRank versus a fine-tuned transformer versus a retrieval-guided instruction-tuned model — evaluated head to head on the CNN/DailyMail news corpus using ROUGE and BERTScore.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Information](#project-information)
- [Objective](#objective)
- [Methodology](#methodology)
- [Pipeline Flow](#pipeline-flow)
- [Retrieval-Augmented Generation (RAG)](#retrieval-augmented-generation-rag)
- [Related Work: How This Compares to Existing Projects](#related-work-how-this-compares-to-existing-projects)
- [Architecture](#architecture)
- [System Modules](#system-modules)
- [File Structure](#file-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Dataset](#dataset)
- [Models & Libraries](#models--libraries)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Development Notes](#development-notes)
- [Authors & Acknowledgements](#authors--acknowledgements)
- [Disclaimer](#disclaimer)

---

## Overview

This project answers a simple question with a controlled experiment rather than an assumption — how do three fundamentally different summarization strategies compare on a standard benchmark: one that copies, one that was trained to paraphrase, and one that looks up examples before writing?

Three summarizers are run over an identical set of CNN/DailyMail articles and scored against the same human-written reference summaries, so every metric reported is a direct, like-for-like comparison rather than numbers pulled from separate experiments:

- **Extractive** — TextRank, a graph-based ranking algorithm that selects and reorders existing sentences from the source article. No generation, no model training — the summary is entirely built from the article's own text.
- **Abstractive** — DistilBART, a distilled transformer fine-tuned specifically for news summarization, generating new sentences that paraphrase the article rather than copy it verbatim.
- **Retrieval-Augmented (RAG)** — for each article, the 2 most similar (article, human summary) examples are retrieved from a separate 150-article knowledge base, and shown to FLAN-T5, an instruction-following model, as few-shot guidance before it writes the summary.

## Project Information

| Field | Detail |
|---|---|
| Project Title | Text Summarization using LLM |
| Course | AI Assignment |
| Guide | Prof. Somenath Dhibar |
| Department | Information Technology |
| Institution | Jalpaiguri Government Engineering College (JGEC) |
| Academic Year | 2026 |
| Date Created | 2026-09-13 |

### Authors

| Name | Roll Number |
|---|---|
| Subhajit Halder | 24101106045 |
| Tanmoy Santra | 24101106011 |

---

## Objective

To implement, run, and evaluate an extractive, an abstractive, and a retrieval-augmented text summarization method on a common dataset and report — with numbers, not intuition — which approach produces summaries closer to human-written references, and why that gap exists.

---

## Methodology

1. **Data Loading** — a fixed-size subset of CNN/DailyMail (Hermann et al., 2015) is pulled via Hugging Face `datasets`, using the non-anonymized `3.0.0` configuration — the version most summarization papers benchmark against, chosen specifically so these results stay comparable to published baselines rather than to an ad hoc variant.
2. **Extractive Summarization** — each article is parsed with `sumy`'s TextRank implementation and reduced to its three highest-ranked sentences, a length chosen to match the typical 3–4 sentence span of the dataset's own reference summaries.
3. **Abstractive Summarization** — each article is passed through `sshleifer/distilbart-cnn-12-6` via Hugging Face `transformers`, run fully locally with no external API dependency.
4. **RAG Summarization** — a knowledge base of 150 *different* articles (from the `train` split, never overlapping with the 25 evaluated articles) is embedded with a sentence-transformer; for each evaluated article, the 2 most similar exemplars are retrieved and used as few-shot context to prompt `google/flan-t5-base`.
5. **Evaluation** — all three summary sets are scored against the dataset's reference summaries using ROUGE-1/2/L and BERTScore, so lexical overlap and semantic similarity are both captured rather than just one.
6. **Reporting** — per-article outputs and an aggregate comparison table are written to `results/` as CSV, forming the basis of the numbers in this document.

## Pipeline Flow

```mermaid
flowchart TD
    A[Load 25 articles: CNN/DailyMail test split] --> B[Extractive: TextRank via sumy]
    A --> C[Abstractive: DistilBART via transformers]
    A --> R[RAG: retrieve exemplars, then FLAN-T5]
    KB[150 train articles] --> R
    B --> D[Score vs reference: ROUGE-1/2/L]
    C --> D
    R --> D
    B --> E[Score vs reference: BERTScore F1]
    C --> E
    R --> E
    D --> F[Aggregate comparison table]
    E --> F
    F --> G[results/method_comparison.csv]
    B --> H[results/per_article_summaries.csv]
    C --> H
    R --> H
```

---

## Retrieval-Augmented Generation (RAG)

RAG is the newest addition to this project: a third summarizer that, instead of relying purely on what a model already learned during its own training, **looks up similar examples first, then writes the summary guided by them** — "retrieve, then generate."

```mermaid
flowchart TD
    KB["Knowledge base: 150 train-split articles\n+ their human reference summaries"]
    NEW["New article to summarize\n(from the 25 test articles)"]
    NEW --> EMB["Embed with all-MiniLM-L6-v2\n(sentence-transformers)"]
    KB --> EMB2["Embed all 150 exemplars\n(done once)"]
    EMB --> SIM["Cosine similarity search\n(rag/retriever.py)"]
    EMB2 --> SIM
    SIM --> TOP2["Top 2 most similar\n(article, human summary) pairs"]
    TOP2 --> PROMPT["Build few-shot prompt:\ninstruction + 2 examples + new article"]
    PROMPT --> FLANT5["FLAN-T5-base\n(instruction-following model)"]
    FLANT5 --> OUT[RAG summary]
```

**Why FLAN-T5 instead of DistilBART for this method?** DistilBART was trained to do exactly one thing — read an article, write its summary — and was never shown "here are examples, now do the same" during training, so it can't meaningfully use retrieved exemplars. FLAN-T5 was specifically trained to follow instructions and learn from examples shown in its prompt, which is what retrieval-augmented generation needs.

**Why is the knowledge base built from a *different* split?** If the 150 exemplars came from the same 25 articles being evaluated, an article could retrieve its own answer — trivial and meaningless. Building the knowledge base from `train` (disjoint from the `test` articles being scored) keeps the comparison honest.

**The point of RAG here**: once the 150-exemplar knowledge base is built (a one-time cost), any new article — with no human reference summary of its own — can be summarized by retrieving guidance from that fixed pool, rather than needing a fresh human-written summary for every new article going forward.

---

## Related Work: How This Compares to Existing Projects

A search of existing published research and public implementations turned up two clear patterns this project was checked against.

**Extractive-vs-abstractive on CNN/DailyMail is a very common project shape.** Multiple public GitHub projects pair TextRank with a BART-family model (DistilBART or BART-large-CNN) and score both with ROUGE on CNN/DailyMail — essentially the first two-thirds of this project, independently built by others. One such project reports DistilBART running ~360× slower than TextRank on CPU, matching this project's own experience that the extractive stage finishes almost instantly while the generative stages dominate runtime. This part of the project is deliberately *not* novel — it replicates a well-understood, low-risk pattern, which is exactly why it was a safe foundation to extend.

**Most "RAG for summarization" research retrieves *content*, not *style*.** Published work typically retrieves extra passages related to the article's subject and feeds them in alongside it, to give the generator more raw material. The literature explicitly flags a risk with this: naively injecting retrieved passages can bias the generator toward extractive, copy-paste behavior instead of genuine compression.

This project's RAG does something different on purpose: it retrieves whole **(article, human-summary) example pairs on *unrelated* topics** — not extra facts about the article being summarized — purely to show FLAN-T5 *how a human writes a short summary*, as a style demonstration. (Appendix E's example — a music-trivia article and a celebrity-sports article retrieved for a national-anthem article — makes this concrete.) This is closer to "retrieval for few-shot in-context learning" than to classic content-retrieval RAG, and no comparable public student project combining TextRank + fine-tuned LLM + this kind of exemplar-based RAG, scored in one shared harness, turned up in this search.

**Honest framing**: this isn't a claim to beat published state-of-the-art numbers — a fully fine-tuned model or a research-grade RAG system would likely score higher. The contribution is the clean, reproducible, three-way comparison harness itself, built entirely from off-the-shelf components.

---

## Architecture

`main.py` is a thin orchestrator — it holds no summarization or scoring logic itself, only the sequence in which the other modules run:

```mermaid
flowchart LR
    subgraph Entry Point
        M[main.py]
    end
    subgraph Data
        D[data/loader.py]
    end
    subgraph Summarizers
        E[extractive/textrank_summarizer.py]
        L[llm/llm_summarizer.py]
        RA["rag/retriever.py +\nrag/rag_summarizer.py"]
    end
    subgraph Evaluation
        V[eval/metrics.py]
    end
    M --> D
    D --> M
    M --> E
    M --> L
    M --> RA
    E --> M
    L --> M
    RA --> M
    M --> V
    V --> M
    M --> R[results/*.csv]
```

Each module depends only on plain Python dicts (the `{id, article, reference_summary}` row shape) to communicate — no module imports another's internals, which keeps the extractive, LLM, and RAG paths independently testable and swappable.

---

## System Modules

| Module | Responsibility |
|---|---|
| `data/loader.py` | Loads and normalizes a CNN/DailyMail subset into a uniform row shape (used for both the 25 test articles and the 150 RAG knowledge-base exemplars) |
| `extractive/textrank_summarizer.py` | TextRank-based extractive summarization via `sumy` |
| `llm/llm_summarizer.py` | Abstractive summarization via a locally-run DistilBART pipeline |
| `rag/retriever.py` | Builds a sentence-embedding knowledge base and answers "most similar exemplars" queries via cosine similarity |
| `rag/rag_summarizer.py` | Retrieves exemplars per article, builds a few-shot prompt, and generates the summary via FLAN-T5 |
| `eval/metrics.py` | ROUGE-1/2/L and BERTScore evaluation, aggregated into a per-method comparison table |
| `main.py` | Orchestrates the full pipeline end to end and writes results to disk |

---

## File Structure

```
text-summarization-llm/
├── main.py                          Entry point — orchestrates the full pipeline
├── requirements.txt                 Python dependencies
├── data/
│   ├── __init__.py
│   └── loader.py                    CNN/DailyMail dataset loading
├── extractive/
│   ├── __init__.py
│   └── textrank_summarizer.py       TextRank-based extractive summarizer
├── llm/
│   ├── __init__.py
│   └── llm_summarizer.py            DistilBART-based abstractive summarizer
├── rag/
│   ├── __init__.py
│   ├── retriever.py                 Knowledge base + cosine-similarity retrieval
│   └── rag_summarizer.py            FLAN-T5 few-shot RAG summarizer
├── eval/
│   ├── __init__.py
│   └── metrics.py                   ROUGE + BERTScore evaluation
└── results/
    ├── per_article_summaries.csv    Per-article generated summaries (all 3 methods)
    └── method_comparison.csv        Aggregate metric comparison (all 3 methods)
```

---

## Setup

Prerequisites — Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

This loads the configured number of articles, runs all three summarizers (including building the 150-article RAG knowledge base on first use), scores the outputs, prints the comparison table to the console, and writes both CSV files to `results/`.

The sample size is controlled by `NUM_SAMPLES` in `main.py` — kept small by default since DistilBART and FLAN-T5 both run on CPU in the reference environment, where even 25 articles takes several minutes end to end across all three methods.

---

## Evaluation Metrics

| Metric | What it measures |
|---|---|
| ROUGE-1 | Unigram overlap between generated and reference summary |
| ROUGE-2 | Bigram overlap — sensitive to phrase-level similarity, not just word choice |
| ROUGE-L | Longest common subsequence — rewards matching sentence structure and order |
| BERTScore (F1) | Contextual embedding similarity — captures paraphrases that ROUGE's exact n-gram matching misses |

ROUGE and BERTScore are reported together deliberately — ROUGE alone would penalize an abstractive model for correctly paraphrasing instead of copying, while BERTScore alone would miss cases where an extractive method matches the reference's exact wording almost verbatim.

---

## Results

Evaluation over 25 articles from the CNN/DailyMail test split:

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore (F1) |
|---|---|---|---|---|
| Extractive (TextRank) | 0.228 | 0.060 | 0.152 | 0.849 |
| RAG (FLAN-T5 + retrieval) | 0.284 | 0.107 | 0.207 | 0.872 |
| Abstractive (DistilBART) | 0.358 | 0.146 | 0.268 | 0.880 |

All three methods rank the same way on every metric: DistilBART first, RAG second, TextRank last.

- **RAG beats TextRank clearly and consistently** (e.g. +78% on ROUGE-2) — genuine evidence that retrieving similar examples and prompting a general-purpose instruction-following model beats pure sentence extraction, with no task-specific training involved at all.
- **RAG doesn't beat DistilBART**, and that's not a bug — DistilBART was directly fine-tuned on this exact dataset's article-to-summary mapping, while FLAN-T5 (RAG's generator) was never fine-tuned for summarization; it only ever sees 2 retrieved examples in its prompt. That RAG still clearly beats the extractive baseline despite that handicap is the interesting result, not the fact that it falls short of a model trained specifically for the task.

---

## Dataset

| Field | Detail |
|---|---|
| Name | CNN/DailyMail |
| Version | 3.0.0 (non-anonymized) |
| Source | [`abisee/cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail) on the Hugging Face Hub |
| Reference | Hermann et al., *Teaching Machines to Read and Comprehend*, 2015 |
| Evaluation split | `test` — 25 articles |
| RAG knowledge-base split | `train` — 150 articles, disjoint from the evaluation set |

The knowledge base is deliberately built from `train`, not `test` — if it were built from the same 25 articles being evaluated, an article could retrieve its own reference summary as an "exemplar," making the RAG scores meaningless.

---

## Models & Libraries

| Component | Tool / Model |
|---|---|
| Extractive summarizer | `sumy` (TextRank) |
| Abstractive summarizer | `sshleifer/distilbart-cnn-12-6` via `transformers` |
| RAG generator | `google/flan-t5-base` via `transformers` |
| RAG retrieval embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `sentence-transformers` |
| Lexical evaluation | `rouge-score` |
| Semantic evaluation | `bert-score` |
| Data handling | `pandas`, `datasets` |

---

## Limitations

- Evaluation is limited to 25 articles due to CPU-only inference constraints in the reference environment — a larger run would tighten the confidence in these numbers.
- DistilBART and FLAN-T5 are both used purely for inference — no fine-tuning is performed on this dataset specifically.
- The RAG knowledge base is small (150 exemplars) and retrieves only the top 2 matches — both are fixed constants, not the result of a tuning study.
- Exemplar and query articles are truncated to fixed character budgets to keep the RAG prompt within FLAN-T5's input limit, which discards content from longer articles.
- The extractive summary length is fixed at three sentences rather than scaled to article length.
- Results reflect a single run; no variance across repeated runs is reported, though all three methods are deterministic given fixed inputs.

---

## Future Work

- Scale `NUM_SAMPLES` up once more compute or GPU access is available, to report metrics with tighter statistical confidence.
- Grow the RAG knowledge base beyond 150 exemplars and sweep the retrieved-exemplar count to see how it affects RAG's scores.
- Compare additional abstractive models (e.g. `facebook/bart-large-cnn`, `google/pegasus-cnn_dailymail`) and additional RAG generators (e.g. `flan-t5-large`) against the same baseline.
- Add qualitative error analysis — categorizing failure cases (hallucination, truncation, redundancy, retrieval mismatch) rather than only aggregate scores.

---

## Development Notes

This project started as a single, complete pass — one dataset loader, one extractive summarizer, one abstractive summarizer, and one evaluation module — and was later extended with a third, retrieval-augmented method once that became a project requirement.

| Date | Description |
|---|---|
| 2026-09-13 | Initial implementation — data loader, TextRank extractive summarizer, DistilBART abstractive summarizer, ROUGE/BERTScore evaluation, and a verified end-to-end run over 25 articles. |
| 2026-09-24 | Added RAG-based summarization as a third comparison method — `rag/retriever.py` (sentence-embedding knowledge base) and `rag/rag_summarizer.py` (FLAN-T5 few-shot generation), wired into `main.py` and re-verified end to end over all 25 articles. |

---

## Authors & Acknowledgements

**Subhajit Halder** — Roll No. 24101106045
**Tanmoy Santra** — Roll No. 24101106011

Developed under the guidance of **Prof. Somenath Dhibar**, Department of Information Technology, Jalpaiguri Government Engineering College (JGEC).

---

## Disclaimer

This project has been developed solely to fulfil the submission requirements of the AI Assignment under the guidance of Prof. Somenath Dhibar, Department of Information Technology, Jalpaiguri Government Engineering College (JGEC), 2026.

