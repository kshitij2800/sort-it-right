"""RAG part of the app: find the guide chunks that answer a question (and, in brick 7, write the answer).

Try it from the terminal:
    python src/rag.py "Where do I put a drinking glass?"
"""
import sys

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from config import COLLECTION, EMBED_MODEL, INDEX_DIR

TOP_K = 4   # how many chunks to return per question

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Load once when this file is imported, not on every question.
model = SentenceTransformer(EMBED_MODEL, device=DEVICE)          # same model as build_index.py
collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection(COLLECTION)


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


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Where do I put a drinking glass?"
    print(f"Question: {question}\n")
    for rank, chunk in enumerate(retrieve(question), start=1):
        print(f"{rank}. {chunk['distance']:.3f}  {chunk['id']}  ({chunk['title']})")
        print("   " + chunk["text"][:200].replace("\n", " | ") + "\n")
