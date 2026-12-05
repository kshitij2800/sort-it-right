"""Brick 6 test: does retrieve() find a chunk that answers each test question?

Reads data/test/questions.csv (question, answer_phrases, expected_answer).
answer_phrases are short pieces of text that only appear where the answer is, separated by "|",
e.g. "vegetable peels|fruit peels". A question is a hit if ANY of the top-k chunks contains
ANY of its phrases (Hit@k). Phrases, not chunk ids, so the same test works for every chunk size.

Run (after build_index.py):
    python src/retrieval_test.py
"""
from datetime import date

import pandas as pd

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, EMBED_WITH_TITLE
from rag import TOP_K, retrieve

QUESTIONS_PATH = "data/test/questions.csv"


def normalise(text):
    """Lower case + single spaces, so "Fruit and\\nvegetable" matches "fruit and vegetable"."""
    return " ".join(text.lower().split())


def first_hit_rank(chunks, phrases):
    """Rank (1 = best) of the first chunk that contains one of the phrases, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        text = normalise(chunk["text"])
        if any(normalise(phrase) in text for phrase in phrases):
            return rank
    return None


questions = pd.read_csv(QUESTIONS_PATH)
rows = []

for q in questions.itertuples():
    found = retrieve(q.question, k=TOP_K)
    rank = first_hit_rank(found, q.answer_phrases.split("|"))
    rows.append({
        "question": q.question,
        "hit": rank is not None,
        "rank": rank,
        "top_ids": "|".join(chunk["id"] for chunk in found),
        "top_distance": round(found[0]["distance"], 3),
        # settings, so every saved run says how it was made
        "model": EMBED_MODEL, "chunk_size": CHUNK_SIZE, "overlap": CHUNK_OVERLAP, "top_k": TOP_K,
        "embed_with_title": EMBED_WITH_TITLE,
    })
    print(f"{'HIT ' if rank else 'MISS'} rank {rank or '-'}  {q.question}")

results = pd.DataFrame(rows)
hits = results["hit"].sum()
hit_at_1 = (results["rank"] == 1).sum()

today = date.today().isoformat()
path = f"results/retrieval_{today}_chunk{CHUNK_SIZE}{'_title' if EMBED_WITH_TITLE else ''}.csv"
results.to_csv(path, index=False)

print(f"\nHit@{TOP_K}: {hits}/{len(results)} = {hits / len(results):.0%}   "
      f"(Hit@1: {hit_at_1}/{len(results)})")
print(f"Settings: {EMBED_MODEL}, chunk {CHUNK_SIZE}/{CHUNK_OVERLAP}, top-{TOP_K}, title {EMBED_WITH_TITLE}. Saved {path}")
