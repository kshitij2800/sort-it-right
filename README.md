# Sort It Right

A recycling assistant for Mikkeli, Finland. Show a household item to the camera, or type a question, and the app
tells you which bin it goes in according to Mikkeli's official sorting guides, with the source linked under the answer.
It runs fully offline on a laptop.

Final individual project for the course AI Applications (XAMK, 2026).

![Architecture](docs/architecture.png)

## How it works

| Step | What happens | Tool |
|---|---|---|
| 1. Detect | The camera photo goes to an object detector; only household-waste classes are kept (bottle, cup, wine glass, bowl, banana, apple, orange, book, carrot, spoon) | Ultralytics YOLO26n (COCO), confidence 0.3 |
| 2. Bridge | The label becomes a question. If the camera can't tell the material or the deposit (bottle, cup, bowl, spoon), the user picks it | `data/item_map.csv`, `src/bridge.py` |
| 3. Retrieve | The question is embedded and compared with 61 chunks of the sorting guides; the 4 closest are returned | sentence-transformers `paraphrase-multilingual-MiniLM-L12-v2`, ChromaDB |
| 4. Answer | A local language model answers **only from those 4 excerpts**: bin first, then one reason, or "I'm not sure – check the guide." | Ollama `llama3.2:3b`, temperature 0 |
| 5. Show | Answer card with the bin, the reason and the source pages | Streamlit |

Typed questions (Ask tab) skip steps 1-2.

**Safety measures**, because a wrong bin is worse than no answer:
- If even the best chunk is far from the question (cosine distance > 0.70), the app says "not sure" without asking the model.
- The prompt tells the model to answer only when an excerpt names the item, and to say "not sure" otherwise.
- If Ollama is not running, the app shows the most relevant guide excerpts instead of an answer (also available as a
  "Retrieval only" switch in the sidebar).

## Results

All tests are in [notebooks/evaluate.ipynb](notebooks/evaluate.ipynb); charts and raw results are in [results/](results/).
"Tuning" questions were used to choose the settings and prompt, so their scores are optimistic; "held-out" questions
were written later without looking at the guides and run once.

| Test | Result | Target |
|---|---|---|
| Detection rate (24 own photos of detectable items, conf 0.3) | 58% | 75% |
| Wrong detection labels (34 photos) | 0 | as few as possible |
| Retrieval Hit@4: tuning / held-out | 94% / 62% | 80% |
| Correct bin: tuning (16) / held-out (8) | 81% / 62% | 80% |
| Wrong bin: tuning / held-out | 1 / 1 | as few as possible |
| "Not sure" for out-of-scope questions: tuning / held-out | 5/5 / 1/2 | all |

The detector misses far, hand-held and tilted items but never gave a wrong label at the chosen threshold.
Answers are usually correct or "not sure"; the wrong answers happened when retrieval missed the right passage.
Known problems and their evidence are listed in [LIMITATIONS.md](LIMITATIONS.md); every decision, problem and
experiment is logged in [notes.md](notes.md).

## Run it

Tested on macOS (Apple M2, 8 GB RAM) with Python 3.13. Uses the Apple GPU (`mps`) when available, otherwise the CPU.

**1. Install** (once, needs internet):

```bash
git clone https://github.com/kshitij2800/sort-it-right.git
cd sort-it-right
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the [Ollama](https://ollama.com) app, start it, then download the language model (2 GB):

```bash
ollama pull llama3.2:3b
```

**2. Build the knowledge base** (once, needs internet). The sorting guides are copyrighted, so the repository only
stores their links (`data/sources.csv`); these scripts download them and build the search index locally:

```bash
python src/download_sources.py    # guides -> data/raw/
python src/ingest.py              # clean + cut into chunks -> data/chunks.jsonl
python src/build_index.py         # embeddings -> Chroma index in index/
```

**3. Start the app** (works offline from here on):

```bash
streamlit run app.py
```

The embedding model is downloaded in step 2 (`build_index.py`); the YOLO weights (`yolo26n.pt`) are downloaded on the
app's first start, so start it once with internet before using it offline. The app itself never goes online for the
embedding model (`HF_HUB_OFFLINE=1` is set in `app.py`).

**Check single parts from the terminal:**

```bash
python src/detect.py data/test/spoon_02.jpeg          # detection on one photo
python src/rag.py "Where do I put coffee grounds?"     # retrieval + answer
python src/bridge.py data/test/glass_02.jpeg           # photo -> choice -> answer
```

**Re-run the tests:** `python src/threshold_test.py`, `python src/retrieval_test.py`, `python src/answer_test.py`
(new answers must be graded by hand in the saved CSV), then **Run All** in `notebooks/evaluate.ipynb`.

## Project structure

```
app.py                  Streamlit app: Scan tab, Ask tab, sidebar settings
src/
  config.py             shared settings (model names, chunk size, MAX_DISTANCE, ...)
  detect.py             detect(image) -> (label, conf, box) or None
  download_sources.py   download the guides listed in data/sources.csv
  ingest.py             extract text + chunk -> data/chunks.jsonl
  build_index.py        embed chunks -> Chroma index
  rag.py                retrieve(), generate(), ask(), clean_answer()
  bridge.py             YOLO label -> choices -> question
  threshold_test.py     detection threshold experiment
  retrieval_test.py     Hit@4 test
  answer_test.py        answer test (graded by hand)
data/
  sources.csv           the 13 guide pages: file, title, URL, language, date
  item_map.csv          YOLO label -> item name + choices
  test/                 34 test photos + labels.csv, questions.csv, out_of_scope.csv, end_to_end.csv
notebooks/evaluate.ipynb  all tests, charts and the summary table
results/                result CSVs and charts, file names with date and settings
docs/architecture.png   architecture overview
notes.md                work log, decisions, problems and fixes, experiments
LIMITATIONS.md          known limitations with evidence
```

## Sources

Sorting rules come from Metsäsairila Oy (Mikkeli's waste management company), Rinki (packaging recycling), Palpa
(deposit bottles and cans) and InfoFinland. The full list with URLs is in [data/sources.csv](data/sources.csv).
The guides are not stored in this repository. Answers are only as current as the downloaded pages; always check the
official guide when unsure.

## Licence note

Ultralytics YOLO is licensed under AGPL-3.0, so this project is published as open source.
