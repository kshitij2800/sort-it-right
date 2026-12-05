"""RAG part of the app: find the guide chunks that answer a question, then write the answer.

Try it from the terminal (Ollama app must be running):
    python src/rag.py "Where do I put a drinking glass?"
"""
import sys

import chromadb
import ollama
import torch
from sentence_transformers import SentenceTransformer

from config import COLLECTION, EMBED_MODEL, INDEX_DIR, LLM_MODEL, NOT_SURE

TOP_K = 4   # how many chunks to return per question

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Load once when this file is imported, not on every question.
model = SentenceTransformer(EMBED_MODEL, device=DEVICE)          # same model as build_index.py
collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection(COLLECTION)

# The rules the language model must follow (from the project's RAG prompt rules).
SYSTEM_PROMPT = f"""You are a recycling assistant for the city of Mikkeli, Finland.
Answer the question using ONLY the guide excerpts you are given. Do not use any other knowledge.
Reply in this format:
- First line: the bin or collection point, e.g. "Biowaste" or "Return to a shop's reverse vending machine".
- Second line: one short sentence explaining why, based on the excerpts.
If the excerpts do not say how to sort the item, reply exactly: {NOT_SURE}"""


def retrieve(question, k=TOP_K):
    """Return the k chunks closest in meaning to the question, best first.

    Each chunk is a dict: {"id", "text", "title", "url", "distance"}.
    distance is cosine distance: 0 = same meaning, bigger = less related.
    """
    # Embed the question exactly like the chunks were embedded (normalised vector).
    query = model.encode([question], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=query, n_results=k)

    # Chroma returns one list per question; we sent one question, so take element [0] of each.
    chunks = []
    for id_, text, meta, distance in zip(result["ids"][0], result["documents"][0],
                                         result["metadatas"][0], result["distances"][0]):
        chunks.append({"id": id_, "text": text, "title": meta["title"],
                       "url": meta["url"], "distance": distance})
    return chunks


def generate(question, chunks):
    """Ask the local language model to answer the question from the given chunks only."""
    # Number the excerpts and say where each comes from, so the model sees them as separate sources.
    excerpts = "\n\n".join(f"[{n}] {chunk['title']}\n{chunk['text']}"
                           for n, chunk in enumerate(chunks, start=1))
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Guide excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
        ],
        # temperature 0 = always pick the most likely next word -> same question, same answer.
        options={"temperature": 0},
    )
    return response["message"]["content"].strip()


def sources(chunks):
    """Unique (title, url) pairs of the chunks, in order: shown under the answer."""
    unique = []
    for chunk in chunks:
        if (chunk["title"], chunk["url"]) not in unique:
            unique.append((chunk["title"], chunk["url"]))
    return unique


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Where do I put a drinking glass?"
    chunks = retrieve(question)

    print(f"Question: {question}\n")
    print(generate(question, chunks))
    print("\nSources:")
    for title, url in sources(chunks):
        print(f"- {title}: {url}")
