"""RAG part of the app: find the guide chunks that answer a question, then write the answer.

Try it from the terminal (Ollama app must be running):
    python src/rag.py "Where do I put a drinking glass?"
"""
import re
import sys

import chromadb
import ollama
import torch
from sentence_transformers import SentenceTransformer

from config import COLLECTION, EMBED_MODEL, INDEX_DIR, LLM_MODEL, MAX_DISTANCE, NOT_SURE

TOP_K = 4   # how many chunks to return per question

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Load once when this file is imported, not on every question.
model = SentenceTransformer(EMBED_MODEL, device=DEVICE)          # same model as build_index.py
collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection(COLLECTION)

# The rules the language model must follow (from the project's RAG prompt rules).
# v1 (first run) only listed the answer format; v2 also explained how the guides are laid out,
# because the model copied "No:" lines and didn't name bins; v3 adds items whose bin depends on
# their condition (clean vs dirty) and a stronger "No list" rule; v4 adds caution, because a wrong
# answer is worse than "not sure" (see notes.md, Answers).
PROMPT_VERSION = "v4"
SYSTEM_PROMPT = f"""You are a recycling assistant for the city of Mikkeli, Finland.
You get numbered excerpts from Mikkeli's official sorting guides and one question about an item.

How to read the excerpts:
- A heading such as "Biowaste", "Metal" or "Carton packages" is a bin. The title above an excerpt can also name the bin.
- Items listed under "Yes" or "YES" go into that bin. Items listed under "No" or "NO" do NOT go into that bin.
- Never answer with a bin whose "No" list contains the item. Look for another excerpt that lists the item instead.
- Some items go to different bins depending on their condition (for example clean or very dirty, empty or with residue).

How to answer:
- Line 1: the bin or place, in the words of the guide, e.g. "Biowaste", "Carton packages",
  "Return to a shop's reverse vending machine". If the bin depends on the condition, name the usual bin here.
- Line 2: one short sentence explaining why, based on the excerpts. If the bin depends on the condition,
  give the exception here.
- Write nothing else. Do not repeat the excerpt titles or numbers.
- Use ONLY the excerpts, never your own knowledge.

When to say you are not sure (a wrong answer is worse than no answer):
- Only answer if an excerpt names the item itself or its exact type
  (for example "food leftovers" for leftover rice, "tins" for a tuna tin).
- If you would have to guess, assume something, or combine facts that no excerpt states, do not answer.
- In those cases reply exactly: {NOT_SURE}

Examples of good answers:
Question: Where do I put aluminium foil?
Metal
The guide lists aluminium foil under metal.

Question: Where do I put a yoghurt cup?
Plastic packages
Empty, clean and dry yoghurt cups go to plastic packages; very dirty ones go to mixed waste.

Question: Where do I put an old bicycle helmet?
{NOT_SURE}"""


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


# Page names in the source titles that are not bins ("Metsäsairila: Sorting instructions" names a page, not a bin).
NOT_BINS = {"sorting instructions", "household waste recycling (guide)", "frequently asked questions (consumers)",
            "sorting instructions for metal packaging", "waste and recycling", ""}
SITES = ("Metsäsairila", "Rinki", "Palpa", "InfoFinland")


def clean_answer(answer):
    """Tidy the model's answer for the app, without changing which bin it names.

    The small model sometimes copies parts of the excerpts into its answer (seen in the test runs):
    "[1]", "Metsäsairila: " in front of the bin, page names, a lone "No" label or a "NO: ..." list.
    The tests keep the raw answer; only the app shows the cleaned one.
    """
    cleaned = []
    for n, line in enumerate(answer.splitlines()):
        line = re.sub(r"^\[\d+\]\s*", "", line.strip())          # "[2] Metal" -> "Metal"
        for site in SITES:                                          # "Metsäsairila: Metal" -> "Metal"
            if line == site or line.startswith(site + ":"):
                line = line[len(site):].lstrip(": ").strip()
                if line.lower() in NOT_BINS:                        # only a site or page name: drop it
                    line = ""
        if n > 0 and line.lower() in ("yes", "no"):                 # copied list label (line 1 may be a real yes/no)
            line = ""
        if line.lower().startswith("no:"):                          # copied "NO: ..." list, contradicts the bin
            line = ""
        if line and (not cleaned or line.lower() != cleaned[-1].lower()):   # skip empty and repeated lines
            cleaned.append(line)
    return "\n".join(cleaned) if cleaned else NOT_SURE


def ask(question):
    """The whole RAG pipeline for one question (used by the app and the tests).

    Returns (answer, chunks, used_llm). used_llm is False when the safety net answered "not sure"
    because even the best chunk was too far from the question.
    """
    chunks = retrieve(question)
    if chunks[0]["distance"] > MAX_DISTANCE:
        return NOT_SURE, chunks, False          # guides probably don't cover it: don't let the model guess
    return generate(question, chunks), chunks, True


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Where do I put a drinking glass?"
    answer, chunks, used_llm = ask(question)

    print(f"Question: {question}\n")
    print(answer)
    if not used_llm:
        print(f"(best chunk distance {chunks[0]['distance']:.3f} > {MAX_DISTANCE}: language model not asked)")
    print("\nSources:")
    for title, url in sources(chunks):
        print(f"- {title}: {url}")
