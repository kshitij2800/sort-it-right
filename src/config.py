"""Settings shared by more than one script. Change them here, not in the scripts."""

# Embeddings (brick 5): the SAME model must embed the chunks (build_index.py)
# and the questions (rag.py), otherwise the numbers can't be compared.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"   # understands Finnish + English

CHUNKS_PATH = "data/chunks.jsonl"   # written by ingest.py, read by build_index.py
INDEX_DIR = "index"                 # Chroma database folder (gitignored, rebuilt by build_index.py)
COLLECTION = "sorting_guides"       # name of the table inside the Chroma database
