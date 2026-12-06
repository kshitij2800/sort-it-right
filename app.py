"""Sort It Right: Streamlit app (brick 9).

Run from the repo root (Ollama app running for full answers):
    streamlit run app.py
"""
import os
import sys

# Load the embedding model from the local cache only: no internet needed at the demo.
# Must be set before sentence-transformers is imported (inside load_models).
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "src")          # our modules (rag.py, detect.py, ...) live in src/

import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="Sort It Right")


@st.cache_resource(show_spinner="Loading the models (first start only)...")
def load_models():
    """Import the modules that load YOLO, the embedding model and the index.

    Streamlit reruns this whole file after every click; cache_resource runs this function only once,
    so the models are loaded once and shared by every rerun.
    """
    import bridge
    import detect
    import rag
    return bridge, detect, rag


bridge, detect, rag = load_models()
item_map = bridge.load_item_map()     # small CSV, read on every rerun (fast)


def show_excerpts(question):
    """Retrieval only: show the 4 guide excerpts closest to the question, without a generated answer."""
    for chunk in rag.retrieve(question):
        with st.expander(chunk["title"]):
            st.write(chunk["text"])
            st.caption(chunk["url"])


def show_answer(question, retrieval_only=False):
    """Answer one question and show the answer card: bin, reason, sources.

    retrieval_only (sidebar switch), or Ollama not running: show the best guide excerpts instead.
    """
    if retrieval_only:
        st.info("Retrieval only: the most relevant guide excerpts, no generated answer.")
        show_excerpts(question)
        return
    try:
        with st.spinner("Looking it up in Mikkeli's sorting guides..."):
            answer, chunks, used_llm = rag.ask(question)
    except ConnectionError:
        # The language model is not reachable: show what the search found, without an answer.
        st.warning("The answer generator (Ollama) is not running. Showing the most relevant guide excerpts instead.")
        show_excerpts(question)
        return

    answer = rag.clean_answer(answer)                # remove copied "[1]", "Metsäsairila:", "No" lines
    lines = answer.splitlines()
    st.markdown(f"### {lines[0]}")                   # line 1 = the bin (prompt rule)
    if len(lines) > 1:
        st.markdown("  \n".join(lines[1:]))          # the reason; "  \n" = line break in markdown

    if answer == rag.NOT_SURE:
        # Tell the user what to try instead of leaving them stuck.
        if not used_llm:
            st.caption("No close match in the sorting guides for this question.")
        st.info("Try naming the material or type of waste, e.g. \"vegetable peels\" instead of \"carrot\", "
                "or open one of the guides below.")

    st.markdown("**Sources**")
    for title, url in rag.sources(chunks):
        st.markdown(f"- [{title}]({url})")


def draw_box(image, label, conf, box):
    """Return a copy of the photo with the detected item's box and label drawn on it."""
    boxed = image.copy()
    draw = ImageDraw.Draw(boxed)
    width = max(3, image.width // 150)                        # thicker line on bigger photos
    draw.rectangle(box, outline="lime", width=width)
    draw.text((box[0] + width, box[1] + width), f"{label} {conf:.2f}", fill="lime")
    return boxed


def scan(photo, conf, retrieval_only):
    """Scan tab: photo -> detect -> (choice) -> question -> answer card."""
    image = Image.open(photo).convert("RGB")
    found = detect.detect(image, conf=conf)
    if found is None:
        st.warning("No waste item recognised. Try again closer and in good light, or type your question in the Ask tab.")
        return

    label, conf, box = found
    st.image(draw_box(image, label, conf, box))
    item, choices = item_map[label]
    st.write(f"I see: **{item}** ({conf:.0%} sure)")

    if choices:
        # The camera can't see the material or the deposit, so the user picks it.
        # A radio keeps its value between reruns; index=None = nothing picked yet.
        name = st.radio("Which one is it?", choices, index=None)
        if name is None:
            return
    else:
        name = item
    question = bridge.make_query(name)
    st.caption(f"Searching the guides for: {question}")
    show_answer(question, retrieval_only)


# Sidebar: settings for the demo (defaults = the values chosen in the experiments, see notes.md).
with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detection confidence threshold", 0.10, 0.90, detect.DEFAULT_CONF, 0.05,
                     help="Higher: fewer wrong labels, more items missed. 0.3 was chosen in the threshold test.")
    retrieval_only = st.toggle("Retrieval only (no language model)",
                               help="Show the guide excerpts the search found, without a generated answer. "
                                    "Used automatically if Ollama is not running.")
    st.divider()
    st.caption(f"Detection: {detect.MODEL_NAME} (COCO). Search: {rag.EMBED_MODEL} + Chroma, top {rag.TOP_K}. "
               f"Answers: {rag.LLM_MODEL} via Ollama, offline. Guides: Metsäsairila, Rinki, Palpa, InfoFinland.")

st.title("Sort It Right")
st.caption("Which bin does it go in? Answers from Mikkeli's official sorting guides.")

scan_tab, ask_tab = st.tabs(["Scan", "Ask"])

with scan_tab:
    st.write("Hold **one** item close to the camera in good light and take a photo. "
             "Works for bottles, cans, cups, glasses, bowls, spoons, books and fruit/vegetables; "
             "for anything else use the Ask tab.")
    photo = st.camera_input("Show one item to the camera and take a photo")
    # Backup for the demo only (camera or light not working): closed by default, the camera is the main input.
    with st.expander("Camera not working? Upload a photo instead"):
        uploaded = st.file_uploader("Photo of one item", type=["jpg", "jpeg", "png"])
    if photo is None:
        photo = uploaded                  # use the upload only when there is no camera photo
    if photo is not None:
        scan(photo, conf, retrieval_only)

with ask_tab:
    st.write("Type any household waste item, e.g. a milk carton, batteries or old newspapers.")
    question = st.text_input("Type your question", placeholder="Where do I put coffee grounds?")
    if question:
        show_answer(question, retrieval_only)
