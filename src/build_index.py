"""Brick 5: embed every chunk and store it in a Chroma vector database (index/).

Run after src/ingest.py:
    python src/build_index.py
"""
import json
import shutil

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from config import CHUNKS_PATH, COLLECTION, EMBED_MODEL, EMBED_WITH_TITLE, INDEX_DIR

# Use the Apple GPU when available, otherwise the CPU (same as detect.py).
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_chunks(path):
    """Read chunks.jsonl: one JSON object per line -> list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    chunks = load_chunks(CHUNKS_PATH)
    texts = [chunk["text"] for chunk in chunks]
    if EMBED_WITH_TITLE:
        # e.g. "Metsäsairila: Glass and ceramics: Glassware, such as drinking glass ..."
        to_embed = [f"{chunk['title']}: {chunk['text']}" for chunk in chunks]
    else:
        to_embed = texts

    # Text -> 384 numbers per chunk. normalize_embeddings=True scales every vector to length 1,
    # so comparing two vectors measures only the angle between them (= similarity of meaning).
    model = SentenceTransformer(EMBED_MODEL, device=DEVICE)
    embeddings = model.encode(to_embed, normalize_embeddings=True, show_progress_bar=True)

    # Start from an empty index every time, so a rebuild never mixes old and new chunks.
    shutil.rmtree(INDEX_DIR, ignore_errors=True)
    client = chromadb.PersistentClient(path=INDEX_DIR)          # saves to disk, survives restarts
    collection = client.create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},                       # search by cosine distance (angle)
    )

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,                                         # the text itself, returned with results
        embeddings=embeddings.tolist(),
        # title + url travel with each chunk so the app can cite its source
        metadatas=[{"file": c["file"], "title": c["title"], "url": c["url"]} for c in chunks],
    )

    print(f"\nIndexed {collection.count()} chunks into {INDEX_DIR}/ "
          f"(model {EMBED_MODEL}, {embeddings.shape[1]} numbers per chunk, device {DEVICE})")
