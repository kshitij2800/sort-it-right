"""Draw the one-slide architecture overview -> docs/architecture.png.

Run from the repo root:
    python docs/make_architecture.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

W, H = 2.9, 1.25                                  # box width and height
X = [1.8, 5.5, 9.2, 12.9]                         # centres of the 4 columns
LIVE_Y, RAG_Y, OFFLINE_Y = 6.6, 4.2, 1.3          # centres of the 3 rows
COLOURS = {"detect": "#dbe9f6", "rag": "#dff0d8", "offline": "#eeeeee", "out": "#fff3cd"}

fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 15)
ax.set_ylim(0, 9)
ax.axis("off")


def box(x, y, title, detail, kind):
    """A rounded box with a bold title and a smaller detail line."""
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.05",
                                facecolor=COLOURS[kind], edgecolor="#555555"))
    ax.text(x, y + 0.22, title, ha="center", va="center", fontsize=13, weight="bold")
    ax.text(x, y - 0.25, detail, ha="center", va="center", fontsize=10, color="#333333")


def arrow(start, end, label=""):
    """Arrow from start (x, y) to end (x, y), with an optional label above its middle."""
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#333333"))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.25, label,
                ha="center", va="bottom", fontsize=9.5, color="#8a1c1c")


ax.text(0.3, 8.55, "Sort It Right: architecture", fontsize=22, weight="bold")
ax.text(0.3, 8.1, "Which bin does it go in? Answers only from Mikkeli's official sorting guides, fully offline.",
        fontsize=12, color="#333333")

# Live path, part 1: from the photo to a question.
ax.text(0.3, 7.55, "LIVE  (app.py, Streamlit)", fontsize=11, weight="bold", color="#555555")
box(X[0], LIVE_Y, "Camera photo", "Scan tab (st.camera_input)", "detect")
box(X[1], LIVE_Y, "YOLO26n detect", "COCO, waste classes only\nconfidence 0.3", "detect")
box(X[2], LIVE_Y, "Bridge", "item_map.csv: user picks\nmaterial / deposit if needed", "detect")
box(X[3], LIVE_Y, "Question", '"Where do I put a drinking glass?"', "rag")
arrow((X[0] + W / 2, LIVE_Y), (X[1] - W / 2, LIVE_Y))
arrow((X[1] + W / 2, LIVE_Y), (X[2] - W / 2, LIVE_Y))
arrow((X[2] + W / 2, LIVE_Y), (X[3] - W / 2, LIVE_Y))
ax.text(X[3], 7.65, "or a typed question (Ask tab)", ha="center", fontsize=10, style="italic")
arrow((X[3], 7.5), (X[3], LIVE_Y + H / 2 + 0.05))
ax.text(X[1], LIVE_Y - 0.95, 'nothing found -> "use the Ask tab"', ha="center", fontsize=9.5, color="#8a1c1c")

# Live path, part 2: RAG, flowing back to the left.
box(X[3], RAG_Y, "Embed question", "MiniLM multilingual\n(384 numbers)", "rag")
box(X[2], RAG_Y, "Retrieve", "Chroma: 4 closest chunks\n(cosine distance)", "rag")
box(X[1], RAG_Y, "Generate", "llama3.2:3b (Ollama), temp 0\nonly from the 4 excerpts", "rag")
box(X[0], RAG_Y, "Answer card", "bin + one reason + sources\n(title, URL)", "out")
arrow((X[3], LIVE_Y - H / 2 - 0.05), (X[3], RAG_Y + H / 2 + 0.05))
arrow((X[3] - W / 2, RAG_Y), (X[2] + W / 2, RAG_Y))
arrow((X[2] - W / 2, RAG_Y), (X[1] + W / 2, RAG_Y))
arrow((X[1] - W / 2, RAG_Y), (X[0] + W / 2, RAG_Y))
ax.text(X[1], RAG_Y - 0.95, "excerpts don't name the item -> \"I'm not sure\"\nOllama down -> show the 4 excerpts",
        ha="center", va="top", fontsize=9.5, color="#8a1c1c")
ax.text(X[2] + 0.2, RAG_Y - 0.95, "best chunk distance > 0.70 ->\n\"not sure\" without asking the model", ha="left", va="top",
        fontsize=9.5, color="#8a1c1c")

# Offline: build the knowledge base once.
ax.plot([0.3, 14.7], [2.55, 2.55], linestyle="--", color="#999999")
ax.text(0.3, 2.2, "OFFLINE  (run once)", fontsize=11, weight="bold", color="#555555")
box(X[0], OFFLINE_Y, "Sorting guides", "13 pages: Metsäsairila, Rinki,\nPalpa, InfoFinland (sources.csv)", "offline")
box(X[1], OFFLINE_Y, "ingest.py", "clean text, 61 chunks\n500 chars, 100 overlap", "offline")
box(X[2], OFFLINE_Y, "build_index.py", "embed title + chunk (MiniLM)\n-> Chroma index/", "offline")
arrow((X[0] + W / 2, OFFLINE_Y), (X[1] - W / 2, OFFLINE_Y))
arrow((X[1] + W / 2, OFFLINE_Y), (X[2] - W / 2, OFFLINE_Y))
arrow((X[2], OFFLINE_Y + H / 2 + 0.05), (X[2], RAG_Y - H / 2 - 0.05))

ax.text(14.7, 0.25, "Evaluation: notebooks/evaluate.ipynb  |  Limits: LIMITATIONS.md", ha="right",
        fontsize=9.5, color="#555555")

fig.savefig("docs/architecture.png", dpi=150, bbox_inches="tight")
print("Saved docs/architecture.png")
