"""Shows which knowledge-base exemplars the RAG retriever picks for one test article.
Run from the code/ folder:  python ..\\report\\tools\\show_retrieval.py [id-prefix]"""
import os
import sys
import textwrap

sys.path.insert(0, os.getcwd())
from data.loader import load_articles  # noqa: E402
from rag.rag_summarizer import _KB_SIZE, _KB_SPLIT, _TOP_K, retrieve_exemplars  # noqa: E402

prefix = sys.argv[1] if len(sys.argv) > 1 else "eeafdc8b"
rows = load_articles(num_samples=25, split="test")
row = next((r for r in rows if r["id"].startswith(prefix)), rows[0])


def wrap(label, text, width=104):
    print(textwrap.fill(" ".join(text.split()), width=width, initial_indent=label, subsequent_indent=" " * len(label)))


print(f"Query article (test split) id={row['id'][:12]}...")
wrap("  Article : ", row["article"][:230] + "...")
print(f"\nKnowledge base: {_KB_SIZE} articles from the '{_KB_SPLIT}' split -> top-{_TOP_K} by cosine similarity\n")
for rank, (ex, sim) in enumerate(retrieve_exemplars(row["article"]), start=1):
    print(f"Exemplar {rank}   cosine similarity = {sim:.3f}   (train id={ex['id'][:12]}...)")
    wrap("  Article : ", ex["article"][:200] + "...")
    wrap("  Summary : ", ex["reference_summary"])
    print()
