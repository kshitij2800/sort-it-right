"""Settings shared by more than one script. Change them here, not in the scripts."""

# Embeddings (brick 5): the SAME model must embed the chunks (build_index.py)
# and the questions (rag.py), otherwise the numbers can't be compared.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"   # understands Finnish + English

# Chunking (brick 4): used by ingest.py, recorded with every retrieval test run.
CHUNK_SIZE = 500      # characters per chunk (about 80 words)
CHUNK_OVERLAP = 100   # characters repeated from the end of the previous chunk

# Embed "<page title>: <chunk text>" instead of the chunk text alone, so a chunk from the middle of a page
# still says which page (bin) it is about. Only the embedding changes; the stored text stays the same.
EMBED_WITH_TITLE = True

# Split HTML pages into sections at their <h2>/<h3> headings and bold Yes/No labels, with the heading on the first line
# of every chunk. Tested 5 Dec: fixed the pizza box but lowered retrieval (15 -> 13/16) and answers (15 -> 12 correct),
# so it is OFF. Kept as a setting so the experiment can be repeated (see notes.md).
SPLIT_SECTIONS = False

CHUNKS_PATH = "data/chunks.jsonl"   # written by ingest.py, read by build_index.py
INDEX_DIR = "index"                 # Chroma database folder (gitignored, rebuilt by build_index.py)
COLLECTION = "sorting_guides"       # name of the table inside the Chroma database

# Answer generation (brick 7): local model run by the Ollama app (ollama pull llama3.2:3b).
LLM_MODEL = "llama3.2:3b"
NOT_SURE = "I'm not sure – check the guide."   # exact reply when the excerpts don't cover the item

# Safety net (brick 7): if even the best chunk is further than this from the question (cosine distance),
# the guides probably don't cover it -> reply NOT_SURE without asking the language model.
# Chosen from the test questions: furthest in-scope question 0.672, out-of-scope 0.596-0.897 (see notes.md).
MAX_DISTANCE = 0.70
