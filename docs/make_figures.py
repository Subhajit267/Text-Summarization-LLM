"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-11-26
Module            : DOCS
File              : make_figures.py
About             : Draws every chart used in README.md from the real
                    outputs in results/ -- nothing is typed by hand.
                    Run from the code/ folder after `python main.py`:
                        python docs/make_figures.py
                    Writes PNGs to docs/figures/.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
RESULTS = os.path.join(CODE, "results")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# Measured on the reference laptop (Intel i3-1215U, 8 GB RAM, CPU only),
# copied from the console output of the recorded `python main.py` run.
RUNTIME_SECONDS = {"extractive": 4.2, "llm": 307.3, "rag": 249.1}

# One fixed colour per method, used in every chart (colour follows the method).
METHODS = [  # (key in CSVs, summary column, display name, colour)
    ("extractive", "extractive_summary", "TextRank (extractive)", "#257de0"),
    ("rag", "rag_summary", "RAG (FLAN-T5 + retrieval)", "#00b894"),
    ("llm", "llm_summary", "DistilBART (abstractive)", "#f47230"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, labelcolor=INK2, **kw)
    return leg


def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", os.path.relpath(path, CODE))


comp = pd.read_csv(os.path.join(RESULTS, "method_comparison.csv")).set_index("method")
rows = pd.read_csv(os.path.join(RESULTS, "per_article_summaries.csv"))
n = len(rows)

# ---- 1. overall scores: ROUGE (bars from zero) + BERTScore (own axis) --------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [2.1, 1]})
metrics = [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")]
width = 0.26
for j, (m, _, label, color) in enumerate(METHODS):
    xs = [i + (j - 1) * (width + 0.02) for i in range(len(metrics))]
    vals = [comp.loc[m, col] for col, _ in metrics]
    ax1.bar(xs, vals, width, color=color, label=label, edgecolor="white", linewidth=1.5)
    for x, v in zip(xs, vals):
        ax1.text(x, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
ax1.set_xticks(range(len(metrics)), [name for _, name in metrics])
ax1.set_ylim(0, 0.42)
ax1.set_ylabel("F1 score (higher is better)")
ax1.set_title("ROUGE overlap with the human summary")
_grid(ax1)
_legend(ax1, loc="upper right", fontsize=9)

for j, (m, _, label, color) in enumerate(METHODS):
    v = comp.loc[m, "bertscore_f1"]
    ax2.hlines(j, 0.84, v, color=GRID, linewidth=2)
    ax2.plot(v, j, "o", markersize=11, color=color, markeredgecolor="white", markeredgewidth=2)
    ax2.text(v + 0.0022, j, f"{v:.3f}", va="center", fontsize=9, color=INK)
ax2.set_yticks(range(len(METHODS)), [label.split(" (")[0] for _, _, label, _ in METHODS])
ax2.set_xlim(0.84, 0.893)
ax2.set_xlabel("BERTScore F1 (axis starts at 0.84)")
ax2.set_title("BERTScore (semantic similarity)")
_grid(ax2, "x")
fig.suptitle(f"Overall scores on {n} CNN/DailyMail test articles", x=0.01, ha="left",
             fontsize=13.5, fontweight="bold", y=1.03)
_save(fig, "overall_scores.png")

# ---- 2. relative gain over the TextRank baseline -----------------------------
all_metrics = metrics + [("bertscore_f1", "BERTScore")]
fig, ax = plt.subplots(figsize=(9, 4.2))
width = 0.36
for j, (m, _, label, color) in enumerate(METHODS[1:]):
    xs = [i + (j - 0.5) * (width + 0.03) for i in range(len(all_metrics))]
    gains = [(comp.loc[m, c] - comp.loc["extractive", c]) / comp.loc["extractive", c] * 100
             for c, _ in all_metrics]
    ax.bar(xs, gains, width, color=color, label=label, edgecolor="white", linewidth=1.5)
    for x, g in zip(xs, gains):
        ax.text(x, g + 2, f"+{g:.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK2)
ax.set_xticks(range(len(all_metrics)), [name for _, name in all_metrics])
ax.set_ylabel("% improvement over TextRank")
ax.set_ylim(0, 160)
ax.set_title("How much better than the extractive baseline?")
_grid(ax)
_legend(ax, loc="upper right", fontsize=9)
_save(fig, "gain_over_textrank.png")

# ---- 3. per-article ROUGE-L --------------------------------------------------
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
per = {m: [scorer.score(r, c)["rougeL"].fmeasure for c, r in zip(rows[k], rows["reference_summary"])]
       for m, k, _, _ in METHODS}
fig, ax = plt.subplots(figsize=(11, 4.4))
xs = list(range(1, n + 1))
for i in xs:
    vals = [per[m][i - 1] for m, _, _, _ in METHODS]
    ax.vlines(i, min(vals), max(vals), color=GRID, linewidth=2, zorder=1)
for m, _, label, color in METHODS:
    ax.plot(xs, per[m], "o", markersize=8, color=color, markeredgecolor="white",
            markeredgewidth=1.5, label=label, zorder=3)
ax.set_xticks(xs)
ax.set_xlim(0.3, n + 0.7)
ax.set_xlabel("Article number (CNN/DailyMail test split, in load order)")
ax.set_ylabel("ROUGE-L F1")
ax.set_title("ROUGE-L for every article")
_grid(ax)
_legend(ax, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.16))
_save(fig, "per_article_rougeL.png")

# ---- 4. which method wins each article ---------------------------------------
wins = {m: 0 for m, _, _, _ in METHODS}
for i in range(n):
    wins[max(METHODS, key=lambda t: per[t[0]][i])[0]] += 1
rag_beats_ext = sum(per["rag"][i] > per["extractive"][i] for i in range(n))
fig, ax = plt.subplots(figsize=(8, 2.8))
for j, (m, _, label, color) in enumerate(METHODS):
    ax.barh(j, wins[m], 0.55, color=color, edgecolor="white", linewidth=1.5)
    ax.text(wins[m] + 0.3, j, f"{wins[m]} of {n}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(range(len(METHODS)), [label for _, _, label, _ in METHODS])
ax.set_xlim(0, n)
ax.set_xlabel("Articles where this method has the highest ROUGE-L")
ax.set_title(f"Best method per article  (RAG beats TextRank on {rag_beats_ext} of {n})")
_grid(ax, "x")
_save(fig, "wins_per_article.png")

# ---- 5. running time ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 2.8))
for j, (m, _, label, color) in enumerate(METHODS):
    t = RUNTIME_SECONDS[m]
    ax.barh(j, t, 0.55, color=color, edgecolor="white", linewidth=1.5)
    ax.text(t + 4, j, f"{t:.1f} s  ({t / n:.2f} s / article)", va="center", fontsize=9.5, color=INK)
ax.set_yticks(range(len(METHODS)), [label for _, _, label, _ in METHODS])
ax.set_xlim(0, 420)
ax.set_xlabel(f"Seconds for all {n} articles, model loading included (CPU only)")
ax.set_title("Running time on an Intel i3-1215U laptop, 8 GB RAM")
_grid(ax, "x")
_save(fig, "runtime.png")


# ---- 6. summary length and copying -------------------------------------------
def words(s):
    return len(str(s).split())


def copied_bigrams(summary, article):
    t, a = str(summary).lower().split(), str(article).lower().split()
    ab = set(zip(a, a[1:]))
    sb = list(zip(t, t[1:]))
    return sum(b in ab for b in sb) / max(len(sb), 1)


ref_words = rows["reference_summary"].map(words).mean()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.45})
for j, (m, k, label, color) in enumerate(METHODS):
    w = rows[k].map(words).mean()
    c = pd.Series([copied_bigrams(s, a) for s, a in zip(rows[k], rows["article"])]).mean() * 100
    ax1.barh(j, w, 0.55, color=color, edgecolor="white", linewidth=1.5)
    ax1.text(w + 1, j, f"{w:.1f}", va="center", fontsize=9.5, color=INK)
    ax2.barh(j, c, 0.55, color=color, edgecolor="white", linewidth=1.5)
    ax2.text(c + 1.5, j, f"{c:.1f}%", va="center", fontsize=9.5, color=INK)
ax1.axvline(ref_words, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2)
ax1.text(ref_words + 1, 2.45, f"human summary: {ref_words:.1f}", fontsize=8.5, color=INK2)
labels = [label.split(" (")[0] for _, _, label, _ in METHODS]
ax1.set_yticks(range(len(METHODS)), labels)
ax1.set_xlim(0, 108)
ax1.set_ylim(-0.5, 2.8)
ax1.set_xlabel("Average words per summary")
ax1.set_title("Summary length")
_grid(ax1, "x")
ax2.set_yticks(range(len(METHODS)), labels)
ax2.set_xlim(0, 115)
ax2.set_ylim(-0.5, 2.8)
ax2.set_xlabel("% of summary word-pairs copied verbatim from the article")
ax2.set_title("How much is copied, not rewritten")
_grid(ax2, "x")
_save(fig, "length_and_copying.png")

print(f"wins={wins}; rag>ext on {rag_beats_ext}/{n}")
