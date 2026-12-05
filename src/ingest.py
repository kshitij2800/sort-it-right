"""Brick 4: turn the downloaded sorting guides into small text chunks for the search index.

Reads data/sources.csv + the files in data/raw/ (run src/download_sources.py first)
and writes data/chunks.jsonl: one JSON object per line = one chunk with its source.

Run:
    python src/ingest.py
"""
import json

import pandas as pd
from bs4 import BeautifulSoup, Comment
from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_PATH, SPLIT_SECTIONS

SOURCES_PATH = "data/sources.csv"
RAW_DIR = "data/raw"

# Where the real content is in each website's HTML (found by inspecting the pages).
# The key is the start of the file name in data/raw/, e.g. "metsasairila_metal.html".
CONTENT_SELECTORS = {
    "metsasairila": ".js-hide-asiointi",   # page text without the opening-hours box
    "rinki": "article",
    "palpa": ".main-content-area",
    "infofinland": "#content",
}


# Headings that appear on every Metsäsairila per-bin page. As their own sections they become short chunks
# that match any "How do I recycle ...?" question, whatever the item, so they stay part of the text.
GENERIC_HEADINGS = {"How to recycle?", "What’s the outcome?"}


def html_sections(part):
    """Split one HTML content area into (heading, text) sections at its <h2>/<h3> headings.

    On the long Metsäsairila "Sorting instructions" page every bin is an <h2> ("Carton packages"),
    on InfoFinland every bin is an <h3>, in the Palpa FAQ every question is an <h3>.
    Bold "Yes" / "No" labels also start a section ("Glass packages – No"), so a chunk from the
    middle of a "No" list can't be mistaken for things that DO go into the bin.
    """
    sections = []
    bin_heading, heading, heading_tag, lines = "", "", None, []
    for piece in part.find_all(string=True):          # every piece of text, in page order
        text = piece.strip()
        if not text or isinstance(piece, Comment):    # skip empty text and HTML comments
            continue
        tag = piece.find_parent(["h2", "h3"])
        if text in GENERIC_HEADINGS:
            tag = None                                # keep it as a normal line, not a new section
        is_yes_no = text in ("Yes", "No") and piece.find_parent("strong") is not None

        if tag is not None and tag is heading_tag:
            bin_heading += " " + text                 # a heading split over several pieces of text
            heading = bin_heading
            continue
        if tag is None and not is_yes_no:
            lines.append(text)                        # normal text: belongs to the current section
            continue

        # A new heading or a Yes/No label: close the current section and start the next one.
        if lines:
            sections.append((heading, "\n".join(lines)))
        lines = []
        if tag is not None:
            bin_heading, heading, heading_tag = text, text, tag
        else:
            heading = f"{bin_heading} – {text}"       # e.g. "Glass packages – No"
    if lines:
        sections.append((heading, "\n".join(lines)))
    return sections


def extract_sections(file):
    """Return the readable text of one downloaded file as a list of (heading, text) sections."""
    path = f"{RAW_DIR}/{file}"

    if file.endswith(".pdf"):
        # The PDF has no HTML headings: keep it as one section without a heading.
        pages = PdfReader(path).pages
        return [("", "\n".join(page.extract_text() for page in pages))]

    soup = BeautifulSoup(open(path, "rb").read(), "html.parser")
    # Remove parts that are never sorting information.
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    site = file.split("_")[0]                         # "metsasairila_metal.html" -> "metsasairila"
    parts = soup.select(CONTENT_SELECTORS[site])
    if not SPLIT_SECTIONS:
        # Whole page as one section; "\n" between pieces keeps list items on their own lines.
        return [("", "\n".join(part.get_text("\n", strip=True) for part in parts))]
    sections = []
    for part in parts:
        sections += html_sections(part)
    return sections


def clean_text(text):
    """Squash repeated spaces inside each line and drop empty lines."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Cut text into pieces of about `size` characters; neighbours share about `overlap` characters."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Don't cut a word in half: step back to the last space or line break.
            cut = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if cut > start:
                end = cut
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        # The next chunk starts `overlap` characters earlier, moved forward to the start of a word.
        start = end - overlap
        while not text[start - 1].isspace():
            start += 1
    return chunks


if __name__ == "__main__":
    sources = pd.read_csv(SOURCES_PATH, dtype=str)
    total = 0

    with open(CHUNKS_PATH, "w", encoding="utf-8") as out:
        for source in sources.itertuples():
            chunks = []
            # Chunk every section on its own and put its heading on the first line of each chunk,
            # so a chunk never loses its bin name and never mixes the end of one bin with the next.
            for heading, text in extract_sections(source.file):
                for chunk in chunk_text(clean_text(text)):
                    chunks.append(f"{heading}\n{chunk}" if heading else chunk)
            text = "\n".join(chunks)                 # only used for the character count below
            for n, chunk in enumerate(chunks):
                record = {
                    "id": f"{source.file}#{n}",      # unique id, e.g. "metsasairila_metal.html#0"
                    "text": chunk,
                    "file": source.file,
                    "title": source.title,         # shown as the source under the answer
                    "url": source.url,
                }
                # ensure_ascii=False keeps "ä" readable instead of "ä".
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{len(chunks):3} chunks  {len(text):5} chars  {source.file}")
            total += len(chunks)

    print(f"\n{total} chunks saved to {CHUNKS_PATH}")
