"""Brick 8: the bridge between detection (YOLO label) and the RAG search (a question).

    YOLO label "cup" -> item "cup" + choices [cardboard disposable cup, drinking glass, ceramic cup]
    -> the user picks "drinking glass" -> question "Where do I put a drinking glass?"

Try the whole pipeline from the terminal (Ollama app must be running):
    python src/bridge.py data/test/glass_02.jpeg
Without a photo it prints every question the bridge can build:
    python src/bridge.py
"""
import sys

import pandas as pd

ITEM_MAP_PATH = "data/item_map.csv"


def load_item_map():
    """Read data/item_map.csv into a dict: yolo_label -> (item, list of choices).

    Choices are full names in the guides' words ("drinking glass", "metal can with a deposit") because the camera can't see the
    material or the deposit. An empty choices cell gives an empty list: the item alone is enough, no question.
    """
    # keep_default_na=False: an empty cell becomes "" instead of NaN (a float), so .split() works on every row.
    table = pd.read_csv(ITEM_MAP_PATH, dtype=str, keep_default_na=False)
    item_map = {}
    for row in table.itertuples():
        choices = row.choices.split("|") if row.choices else []
        item_map[row.yolo_label] = (row.item, choices)
    return item_map


def make_query(name):
    """Build the question sent to the RAG search, e.g. "Where do I put a drinking glass?".

    name is the chosen option, or the item itself when there is nothing to choose.
    "Where do I put" gave fewer wrong answers than "How do I sort" on all items (see notes.md, brick 8).
    """
    article = "an" if name[0].lower() in "aeiou" else "a"     # "an apple core", "a metal spoon"
    return f"Where do I put {article} {name}?"


def ask_choice(choices):
    """Terminal version of the app's buttons: print numbered choices, return the one the user picks."""
    for n, choice in enumerate(choices, start=1):
        print(f"  {n}. {choice}")
    while True:
        answer = input("Which one is it? Number: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]
        print(f"Please type a number from 1 to {len(choices)}.")


if __name__ == "__main__":
    item_map = load_item_map()

    if len(sys.argv) < 2:
        for label, (item, choices) in item_map.items():
            names = choices or [item]          # no choices -> the item itself
            for name in names:
                print(f"{label:12} -> {make_query(name)}")
        sys.exit(0)

    # Imported here, not at the top: they load YOLO, the embedding model and the index (a few seconds),
    # which the "print all questions" mode above doesn't need.
    from detect import detect
    from rag import ask, sources

    found = detect(sys.argv[1])
    if found is None:
        print("No waste item recognised. Type your question instead (Ask tab in the app).")
        sys.exit(0)

    label, conf, box = found
    item, choices = item_map[label]
    print(f"Detected: {label} ({conf:.2f})")
    name = ask_choice(choices) if choices else item     # only ask when the camera can't tell
    question = make_query(name)
    print(f"\nQuestion: {question}\n")

    answer, chunks, used_llm = ask(question)
    print(answer)
    print("\nSources:")
    for title, url in sources(chunks):
        print(f"- {title}: {url}")
