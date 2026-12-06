# Project notes — Sort It Right

Running log of what was built, what changed, and **why**. Newest entries at the bottom of each section.

---

## Decisions

| Date | Decision | Why | Alternatives considered |
|---|---|---|---|
| 10 Nov | Pin exact versions of the 12 top-level packages in `requirements.txt` | A package update before the demo can't silently break the app | `pip freeze` (153 lines incl. dependencies, unreadable); no pins (risky) |
| 10 Nov | Don't commit `index/`, `*.pt` model weights, `.venv/` | All can be regenerated: index by `build_index.py`, weights auto-download, venv from `requirements.txt` | Committing them (large, redundant) |
| 19 Nov | Test photos named `<item>_<NN>.jpeg` in `data/test/` | Name shows the true item; two digits keep sort order | Free names (no ground truth in the name) |
| 26 Nov | Material (glass/plastic/metal/deposit) is a **separate step** from detection | COCO has one `bottle` and one `cup` class for all materials, but the bin depends on material and deposit (pantti). YOLO answers "what object", the app asks "what material" | YOLOE open-vocabulary prompts (can't tell clear plastic from glass, can't read deposit label); training a material classifier (no time, no data) |
| 26 Nov | Plan: ask the user with material buttons (brick 8) only when `item_map.csv` lists more than one material | One tap is cheap; a wrong bin is not. Banana etc. need no question | Fully automatic guess |
| 26 Nov | A **wrong label is worse than a miss** → lean towards a higher confidence threshold | A miss → user picks item manually. A wrong label → app confidently gives the wrong bin | Treat both errors equally |
| 26 Nov | Run YOLO once at conf 0.05, apply thresholds afterwards | Any threshold (0.1–0.9) can be tested without re-running the model; test uses the same `pick_best()` as the app | Re-running YOLO per threshold (slower, 3 thresholds only) |
| 26 Nov | Run heavy compute on the Apple GPU (`device="mps"`, CPU fallback) | M2 GPU is faster for YOLO and embeddings; Ollama uses Metal automatically | CPU only |
| 26 Nov | Move project from `~/Documents` to `~/Developer` | iCloud had offloaded parts of `.venv` and a test photo; imports hung. Demo must run offline | `.venv.nosync` (photos/index still at risk); changing iCloud settings (affects whole Mac) |
| 26 Nov | Catch-up plan: drop brick 11 (YOLOE), scale testing to ~34 photos and 15 RAG questions | 4 days to code freeze; testing must not be dropped | Dropping testing (not allowed by brief) |
| 26 Nov | Test items: plastic bottle, energy drink can (metal, pantti), glass cup, carrot (bio), metal spoon (small metal) | Everyday household items available at home, 5 different bins. 4 are COCO classes (bottle, cup/wine glass, carrot, spoon); the can is kept on purpose as one honest hard case (most-returned deposit item in Finland, but no COCO class) | Banana + paper coffee cup (not available); egg carton (dropped, see next row) |
| 26 Nov | Swap egg carton for a metal spoon | Carton has no COCO class either, so it would only repeat what the can already shows. Spoon is a real COCO class and contrasts with the can: both metal, but spoon -> small-metal collection, can -> deposit return. Cartons are still handled in the app by manual pick and the Ask tab | Keep egg carton (two undetectable items, nothing new learned); fork (spoon shape is more distinctive) |
| 26 Nov | Add `carrot` and `spoon` to `WASTE_CLASSES` | Both are in the test set; without them the filter throws the detections away | Add all possibly-waste COCO classes (phones, cutlery, food…) — more classes = more chances of a wrong label, and no photos to measure them |
| 26 Nov | Can photos: `true_label = none\|bottle` | YOLO is **not** expected to recognise a can. The app recovers in both cases: `none` -> "not sure, pick the item" buttons -> user taps *can*; `bottle` -> material buttons include *metal can (pantti)*. Any other label (cup, bowl, …) sends the user the wrong way -> counts as wrong. **Side effect:** because `none` is in the answer key, an undetected can is graded *correct*, not *missed* — for a can, "nothing found" is the desired behaviour. So can photos never add to the missed count; report this next to the results so the can doesn't look like it was detected well | `none` only (punishes `bottle`, though it still leads to the right bin); `bottle` only (would count the desired fallback as a miss) |
| 26 Nov | Keep the 4 `none` photos as taken (curtain, texture close-up, empty hand, blank wall) | Time; they still check the basic case. **Limitation:** they are easy scenes with no object-like shapes, so they say little about false alarms at low thresholds — mention this with the results and in LIMITATIONS.md | Retake 2 with a cluttered desk and a tricky non-waste object (remote, etc.) |
| 26 Nov | **Threshold decision rule** (set *before* seeing results): pick the threshold with the fewest wrong labels while still detecting ≥ 75% of the 24 detectable item photos (bottle, glass, carrot, spoon). Tie -> more correct wins | 75% is the detection target already in the testing plan. Cans excluded from the % (graded correct even when not detected, would inflate it); `none` photos excluded (nothing to detect), but their wrong count still counts | 50% (too many scans would end in manual pick); picking the threshold by eye after seeing results (not defensible) |
| 26 Nov | **Confidence threshold = 0.3** (`DEFAULT_CONF` in `src/detect.py`) | Highest detection rate of any threshold (14/24 = 58%, tied with 0.1–0.25) and the only one of those with **0 wrong labels** (0.1–0.25 call `bottle_06` a banana at 0.28). Higher thresholds don't reduce wrong labels further (already 0) and only add misses. The 75% rule could not be met by any threshold, so 0.3 was chosen as the best trade-off; it would win under any % rule. Accepted 58% for this project because of the code freeze; the app's manual-pick fallback covers the misses | 0.25 (same detections, 1 wrong label); 0.4 (2 fewer detections, no gain); trying a bigger model `yolo26s` (no time before code freeze) |
| 26 Nov | RAG sources: 13 English pages — Metsäsairila household guide PDF (hosted on mikkeli.fi) + sorting-instructions page + 8 per-bin pages, Rinki metal packaging, Palpa consumer FAQ, InfoFinland waste page (list in `data/sources.csv`) | Metsäsairila is Mikkeli's own waste company, so its rules come first; Rinki and Palpa add the deposit (pantti) rules that Metsäsairila only hints at; InfoFinland is a newcomer overview. All 5 test items have an answer in these pages | Other municipalities' guides (HSY, Salpakierto…): rules differ by region; Metsäsairila's Finnish-only pages (English versions exist) |
| 26 Nov | Commit **links only**, not copies: `data/sources.csv` + `src/download_sources.py`; `data/raw/*` gitignored | Every site says "© … All rights reserved" with no reuse licence. Copies stay on the laptop, which is enough for the offline demo (the index is built locally) | Committing the files (copyright risk in a public repo) |
| 26 Nov | Chunking: ~500 chars, 100 overlap, cut only at a space/line break; keep line breaks inside chunks | Guides are mostly lists ("Yes: Food cans"); keeping lines keeps them readable. Overlap stops a rule being split across two chunks. Size from the project plan; tested later (300/500/800 experiment) | Chunk per line or per heading (very uneven sizes); no overlap |
| 26 Nov | Per-site CSS selectors for the main content (`CONTENT_SELECTORS` in `ingest.py`) | Removes menus, footers and Metsäsairila's opening-hours box, which would otherwise end up in chunks | Whole page text (menus + opening hours in every chunk); hand-copying text (not reproducible) |
| 26 Nov | Accept 61 chunks (plan said 100–400) | 13 pages hold only ~22,000 chars of real text -> ~60 chunks at 500 chars. The target was a guess made before the documents existed; the point is readable chunks with sources | Adding more pages just to hit a number |
| 26 Nov | `data/chunks.jsonl` is **not** committed (gitignored) | It contains the guides' text word for word, same copyright reason as `data/raw/`. Rebuilt by `download_sources.py` + `ingest.py` | Committing it (as first planned) |
| 5 Dec | `src/config.py` for settings shared by several scripts (embedding model, chunks path, index folder, collection name) | `build_index.py` and `rag.py` must use the **same** embedding model, or question and chunk vectors can't be compared; one place to change it | Constants copied into each script (easy to get out of sync) |
| 5 Dec | Embeddings normalised + Chroma `cosine` distance | Similarity of meaning = angle between vectors; normalising makes vector length irrelevant | Default L2 distance |
| 5 Dec | `build_index.py` deletes and rebuilds `index/` on every run | A rebuild can never mix old and new chunks (e.g. after changing chunk size) | Updating the existing collection (stale chunks could stay) |
| 5 Dec | Keep 500-char chunks although 16/61 exceed the model's 128-token limit | Cut part is at most ~17 tokens at the end, and the 100-char overlap repeats it at the start of the next chunk; revisit with the chunk-size experiment | Smaller chunks now (would change brick 4 before measuring retrieval) |
| 5 Dec | *(Superseded the same day by answer phrases, see below; the principle still holds.)* Retrieval test: a question is a hit if **any** chunk that contains the answer is in the top 4 (`relevant_chunks` lists all of them) | Several sources often say the same thing (e.g. 4 chunks say coffee grounds -> biowaste); any of them lets the LLM answer correctly | One "correct" chunk per question (would punish finding an equally good source) |
| 5 Dec | *(Superseded the same day by answer phrases, see below; the principle still holds.)* Don't add chunks to `relevant_chunks` after seeing the results | Fitting the answer key to the output would inflate Hit@4 (e.g. InfoFinland #6 for the jam jar has only half the rule) | Relabelling near misses as hits |
| 5 Dec | `CHUNK_SIZE`/`CHUNK_OVERLAP` moved to `config.py` | Now used by two scripts (`ingest.py`, recorded by `retrieval_test.py` with every run) | Importing from `ingest.py` |
| 5 Dec | Retrieval answer key = **answer phrases**, not chunk ids (`answer_phrases` in `questions.csv`) | Chunk ids change with chunk size, so an id-based key can't compare chunk sizes. Phrases also caught correct chunks the id labels had missed (labelled from cut-off previews) | Re-labelling ids by hand for every chunk size |
| 5 Dec | **Chunk 500 + page title in front of each chunk when embedding** (`EMBED_WITH_TITLE = True`) | Best Hit@4 of 6 settings (15/16 = 94%, tied with 800 + title). Title gives every chunk its bin/page name back. 500 over 800: at 800 ~40% of each chunk is past the 128-token limit, so its hits partly depend on luck | 800 + title (better Hit@1 11 vs 8, but less explainable); no title (75%) |
| 5 Dec | LLM prompt: answer **only** from the numbered excerpts; bin on the first line, one-sentence reason on the second; exact reply "I'm not sure – check the guide." when the excerpts don't cover the item | Project RAG rules. A small model knows general recycling rules that may not be Mikkeli's (e.g. drinking glasses); a fixed "not sure" text can be checked automatically in tests | Free-form answers; letting the model use its own knowledge |
| 5 Dec | `temperature: 0` for answer generation | Same question -> same answer: needed for repeatable tests and a predictable demo | Default temperature (answers vary between runs) |
| 5 Dec | Sources under the answer come from the code (title + URL of the retrieved chunks), not from the model | The code knows exactly which chunks were given; small 3B models often invent or mix up citation numbers | Asking the model to cite [1]-[4] and parsing it |
| 5 Dec | `LLM_MODEL` and the `NOT_SURE` text in `config.py` | Used by `rag.py`, the app and the evaluation | Hard-coding them in `rag.py` |
| 5 Dec | Test questions split into `tuning` (the 16 used to choose retrieval settings) and `heldout` (written later by the student without looking at the chunks, never used for choosing); results reported per set | The tuning score is optimistic; the held-out score is the honest one | One mixed score |
| 5 Dec | 5 out-of-scope questions (`data/test/out_of_scope.csv`), each with what counts as acceptable: bus engine ("not sure" or "sorting centre"), chair, health centre, cleaning a computer, car (only "not sure") | Two are borderline on purpose (large metal items, small wooden items are in the guides); deciding what is acceptable *before* the run keeps grading fair | Only clearly unrelated questions (too easy) |
| 5 Dec | In-scope answers graded by hand (column `correct` in `results/answers_<date>.csv`); out-of-scope graded automatically (answer contains "I'm not sure") | Testing plan says "correct bin, manual vs guide"; free-text answers can't be matched by code reliably | Keyword matching of bin names (fooled by "No:" lists copied into answers) |
| 5 Dec | Grading rule for answers: 1 = the correct bin/place is named (per the guides), 0 = wrong bin, no bin named, or "not sure" when the guide has the answer. Deposit can -> "metal collection point" graded 0 | The guides send **deposit** cans to a shop's reverse vending machine; metal collection points are for non-deposit cans (Palpa FAQ, Rinki). The 0/1 scale has no half points | Half points for partly right answers |
| 5 Dec | Improve answers with prompt engineering first (prompt v2), switch model (qwen2.5:3b) only if still below 80% | Cheapest change first, one change at a time; prompt v2 adds how to read the guides (headings = bins, Yes/No lists) and one example answer. No recycling facts added to the prompt (would break "answer only from the guides") | Fine-tuning the model (no training data, no time); switching model first |
| 5 Dec | Prompt v3: rule for items whose bin depends on condition (clean/dirty, empty/residue): usual bin on line 1, exception on line 2; stronger "No list" rule; second example (yoghurt cup, not a test question) | Student pointed out that pizza boxes and wrappers go to different bins depending on condition; the expected answers already say so, v2 never did | Re-grading those answers after the run (rejected: grades are not changed after seeing results) |
| 5 Dec | Stop prompt changes after v3; check on new held-out questions instead | 3 prompt versions were tuned on the same 18 questions, so 83% is optimistic; each version also made the model less willing to say "not sure" (4 -> 1 -> 0 in scope) | More prompt rounds on the same questions |
| 5 Dec | **A wrong answer is worse than "I'm not sure"** (student's decision). Answers are graded in 3 groups: correct / not sure or no bin / wrong; the setup with the fewest wrong answers wins, as long as enough are correct | "Not sure" sends the user to the official guide; a wrong bin sends the waste to the wrong place. Same rule as the YOLO threshold in brick 2. By this measure v1/v2/v3 have 3/3/2 wrong answers | Maximising correct answers (v3 got there by guessing more) |
| 5 Dec | Prompt v4 = v3 + caution: answer only if an excerpt names the item or its exact type; never guess, assume or combine facts; "a wrong answer is worse than no answer"; third example whose answer is "not sure" (bicycle helmet, not a test question) | Targets wrong answers (student's measure). The "not sure" example shows the small model that this is an allowed answer | Keeping v3 (2 wrong answers) |
| 5 Dec | Answer files get a `verdict` column (correct / not sure / no bin / wrong) instead of 0/1; v1-v3 files re-graded into it from the same grades | Matches the measure "fewest wrong answers"; "no bin" (right idea, no bin named) is unhelpful but not dangerous | 0/1 only (hides the difference between "not sure" and wrong) |
| 5 Dec | **Safety net: `MAX_DISTANCE = 0.70`** in `config.py`. `rag.ask()` replies "not sure" without calling the model when the best chunk's cosine distance is above it | Best-chunk distances: in scope 0.367–0.672, out of scope 0.596–0.897. 0.70 stops 4/5 out-of-scope questions in code and blocks 0/18 in scope. Works even if the model misbehaves; same idea as the YOLO confidence threshold. Provisional until the held-out questions are checked | 0.75 (wider margin, catches only 2/5); no threshold (relies on the model alone) |
| 5 Dec | `rag.ask(question)` = retrieve -> safety net -> generate, used by both the app and `answer_test.py` | The test measures exactly what the app does | Separate pipeline code in the test |
| 5 Dec | Tried splitting pages into sections at their headings (`SPLIT_SECTIONS` in `config.py`), then turned it **off** | It fixed the pizza box but made both tests worse: retrieval 15 -> 13/16, answers 15/2/1 -> 12/5/1 (correct / no bin / wrong), and coffee grounds became a new wrong answer. Same number of wrong answers, 3 fewer correct ones. Kept as a setting (default off) so the experiment can be repeated | Keeping it for the pizza box; tuning it further on the same 18 questions (overfitting) |
| 6 Dec | `data/item_map.csv` has columns `yolo_label,item,choices`; each choice is a full name ("plastic cup", "metal can with a deposit") and the search question is "How do I sort a/an <choice>?" (template changed to "Where do I put" later the same day, see below) | The first version (material + item) built broken questions such as "metal can with a deposit bottle"; full names always read correctly and are also the button texts in the app | A `materials` column combined with the item (broke for cans) |
| 6 Dec | Choices asked only where the camera can't tell: bottle (material + deposit, incl. metal cans because YOLO sees cans as bottles), cup, bowl, spoon. Food items, drinking glass and book have no choices | The deposit decides between a shop's return machine and a bin; food and glass are clear from the label. Book left without choices so the guides decide (they may not cover it) | Asking for every item (slower for the user) |
| 6 Dec | Bridge question template "Where do I put a/an <choice>?" instead of "How do I sort a/an <choice>?" | Both templates run on all bridge items: 4 wrong answers vs 6 ("How do I sort a drinking glass?" -> Glass packages, wrong). The brick 7 prompt was tuned mostly on "Where do I put" questions | Keeping "How do I sort" |
| 6 Dec | Choice names in the guides' words: "glass cup" -> "drinking glass", "paper cup" -> "cardboard disposable cup" | "glass cup" was answered Glass packages (wrong) with both templates; the guides say drinking glasses are glassware (not glass packages) and cardboard disposable tableware goes to carton packages | Leaving the names and changing the prompt |
| 6 Dec | Removed choices the guides don't cover: plastic cup, plastic bowl, plastic spoon | The model made up "the guide lists plastic spoons/bowls under plastic packages"; a missing choice sends the user to the Ask tab instead, a made-up answer sends waste to the wrong bin | Keeping them (wrong answers) |
| 6 Dec | App loads the models through one `@st.cache_resource` function that imports `bridge`, `detect`, `rag` | Streamlit reruns the whole script after every click; the cached function runs once, so YOLO, MiniLM and the index load once, with a spinner on first start | Importing at the top (works, but no spinner and no visible caching, which the project plan asks for) |
| 6 Dec | Retrieval-only fallback: the app catches `ConnectionError` from Ollama and shows the 4 best guide excerpts with a warning | Required by the RAG rules: the demo must not crash if Ollama fails; the excerpts still contain the answer most of the time (Hit@4 15/16) | Showing an error only |
| 6 Dec | `HF_HUB_OFFLINE=1` set inside `app.py` before the models load | The demo must work without internet; no need to remember an environment variable | Setting it in the terminal before `streamlit run` (easy to forget) |
| 6 Dec | Scan tab choices as `st.radio(..., index=None)` instead of one button per choice | Streamlit reruns the script on every click; a button is only "pressed" during one rerun, a radio keeps its value, so the answer stays on screen. `index=None` = nothing picked until the user chooses | `st.button` per choice (answer disappears on the next click) |
| 6 Dec | Photo upload as a backup in a closed expander under the camera ("Camera not working? Upload a photo instead"); the camera photo wins if both exist | Demo-day safety net if the camera or light fails at the station. Student's choice: the demo uses the live camera, otherwise the point of YOLO is lost, so the upload stays hidden | No upload (no backup); upload as an equal option (would compete with the camera) |
| 6 Dec | `rag.clean_answer()` tidies the answer for display only: removes "[n]", site names in front of the bin ("Metsäsairila: Metal" -> "Metal"), lines that are only a site/page name, lone "Yes"/"No" after line 1, "NO: ..." list lines, repeated lines; an answer with nothing left becomes "not sure" | Rules taken from the real messy answers in the result files; checked on all of them that no rule changes which bin is named. Tests keep the raw answer, so the measured scores stay honest | Asking the model for cleaner answers (another prompt round, tuned on the same questions); showing raw answers |
| 6 Dec | Hint under "not sure" answers ("Try naming the material or type of waste, e.g. vegetable peels"), plus "No close match in the sorting guides" when the safety net answered | Student found every carrot question ended in "not sure" with no way forward; the hint tells the user what to try | No hint |
| 6 Dec | Sidebar: detection confidence slider (default `DEFAULT_CONF` 0.3) and a "Retrieval only" switch; caption with the models and sources | The slider shows the brick 2 trade-off live at the demo; the switch shows the RAG fallback without quitting Ollama. Defaults are the values chosen in the experiments, so the app behaves as tested unless changed | Settings hard-coded (nothing to show the teacher); more settings such as top-k (more ways to break the demo) |
| 6 Dec | One-line instructions at the top of each tab; examples only use items that are answered correctly | Done-when of brick 9 is "a classmate can use it without help"; pizza box was removed from the examples twice because it is the known wrong answer | A separate help page |
| 6 Dec | Held-out set extended to 8 in-scope + 2 out-of-scope questions, written by the student without looking at the guides; answer keys written from the guide text and agreed **before** the run; run once, not tuned afterwards | The tuning scores are optimistic (settings and prompt were chosen on them); the held-out score is the honest one for the teacher. Student first wrote 5 questions, 2 of them not in the guides (blade, car tyres) -> moved to out of scope; 3 clearly covered items added (phones, shoes, pillows) so the in-scope held-out set is not too thin | Using only the first 5 (only 1 clearly in scope); tuning again after seeing the held-out answers |
| 6 Dec | `out_of_scope.csv` got a `set` column (old 5 = tuning, new 2 = heldout) | Report held-out out-of-scope separately, like the in-scope questions | One mixed score |
| 6 Dec | `evaluate.ipynb` reads the saved result files instead of re-running YOLO and the language model | The numbers are then exactly the graded ones in `notes.md` (verdicts are hand-graded and stored in the CSVs); the notebook runs in seconds; re-running the model could change answers and would need re-grading | Re-running every test inside the notebook |
| 6 Dec | Detection reported two ways: all 34 photos (24 correct = 71%) and the detection rate on the 24 photos of detectable items (14 = 58%); the 58% is compared with the 75% target | The can and "none" photos are correct almost automatically and would make the score look better than it is | Only the 34-photo score |
| 6 Dec | End-to-end test recorded by hand in `data/test/end_to_end.csv` (item, expected bin, detected, choice, app answer, verdict, notes); the notebook reports it when filled | The live camera test can't be scripted; a fixed sheet makes the result reproducible and gradable like the other tests | Notes in free text |
| 6 Dec | README written for the teacher and CV readers: what it does, how it works (table), honest results (tuning and held-out), install + run steps that work on a fresh clone, structure, sources, licence note | The showcase brief asks for run instructions; results first-hand so nobody has to open the notebook to see them | Only run instructions |
| 6 Dec | Architecture slide drawn by a script (`docs/make_architecture.py` -> `docs/architecture.png`) | Can be redrawn when something changes; same boxes as the README table | Drawing it by hand in a slide tool (gets out of date) |

**Open decisions**
_(none right now)_

---

## Work log

### Brick 0 — repo, venv, packages, folders (10–11 Nov) (done)
- Created `src/ data/raw/ data/test/ notebooks/ results/ docs/` with `.gitkeep` (git doesn't track empty folders).
- `.gitignore`: added `index/`, `*.pt`, `.DS_Store` and local editor config files.
- `requirements.txt`: 12 packages grouped by pipeline stage, pinned after install.
- Check passed: `import ultralytics, chromadb, streamlit` (first import ~18 s: PyTorch size + bytecode compile + macOS scan).

### Brick 1 — YOLO on one image (19 Nov) (done)
- `src/detect.py`: load `yolo26n.pt`, run on an image from the command line, print `label conf`, save boxed image.
- Sample `bus.jpg`: bus 0.88, people 0.65–0.87 (half-visible person scored lowest).
- Own photo `bottle_01.jpeg`: **bottle 0.91**. Also detected chair 0.63, dining table 0.63 → motivated the waste filter.

### Brick 2 — waste filter + threshold experiment (26 Nov) (done)
- `src/detect.py` split into `all_detections()` → `pick_best(detections, conf)` → `detect(image, conf)`.
  - `WASTE_CLASSES` = bottle, cup, wine glass, bowl, banana, apple, orange, book, carrot, spoon.
  - `DEFAULT_CONF = 0.3`, chosen by the experiment (was a 0.4 placeholder).
- `src/threshold_test.py`: reads `data/test/labels.csv` (`file,item,true_label,scenario`), tries thresholds 0.1–0.9,
  classifies each photo as correct / missed / wrong, saves `results/threshold_photos_<date>.csv` and `results/threshold_summary_<date>.csv`.
- Planned photo set: 6 scenarios (clutter, easy, dim, far, held, odd pose) × 5 items (plastic bottle, energy drink can,
  glass cup, carrot, metal spoon) + 4 "none" photos = 34. Names `<item>_<NN>.jpeg`, NN = scenario number (01 clutter … 06 odd pose).
- 26 Nov: 30 item photos taken (bottle, can, glass, carrot, spoon × 6 scenarios); `labels.csv` filled. 4 `none` photos added later (curtain, texture, empty hand, blank wall).
  - File/`item` name is our name for the object (`glass`); `true_label` uses YOLO's class names (`cup|wine glass`) — COCO has no "glass" class.
  - The 01 "clutter" photos for can/glass/carrot/spoon are *light* clutter (desk, chair, one bowl), less busy than `bottle_01`.
  - `carrot_01` and `spoon_01` contain a black bowl; `bowl` is a waste class, so YOLO may pick it -> would count as wrong (realistic trap, kept on purpose).
- Check on `bottle_01.jpeg`: chair/table filtered out, returns `bottle 0.91`.
- Ran `python src/threshold_test.py` on all 34 photos -> results in the Experiments section below; threshold set to 0.3.

### Brick 3 — collect documents + sources.csv (26 Nov) (done)
- `data/sources.csv` (`file,title,url,language,downloaded_on`): 13 English pages, see decisions table.
- `src/download_sources.py`: reads `sources.csv`, downloads each URL into `data/raw/<file>` with `requests`,
  writes the download date back into `downloaded_on`. A failed URL is printed and skipped, not fatal.
- Run 26 Nov: **13/13 downloaded**. Checked that every page has its own real text (130–1300 words, all different).
- Found while checking: every Metsäsairila page starts with an "opening hours" block (Finnish on one page) ->
  must be stripped in brick 4 (`ingest.py`) or it ends up in chunks.
- Correction from research: in Mikkeli a **drinking glass** goes to **glass and ceramics** (eco-points / sorting stations),
  *not* glass packaging and *not* mixed waste. Rules differ by municipality, which is why the app uses Mikkeli's own guide.
- Student read all 13 pages.

### Brick 4 — clean + chunk (26 Nov) (done)
- `src/ingest.py`: `extract_text()` (pypdf for the PDF, BeautifulSoup + per-site selector for HTML) -> `clean_text()`
  (squash spaces, drop empty lines) -> `chunk_text()` (~500 chars, 100 overlap, no cut words) -> `data/chunks.jsonl`
  with `id, text, file, title, url` per chunk.
- Found the content containers by inspecting each site's HTML: Metsäsairila `.js-hide-asiointi`, Rinki `article`,
  Palpa `.main-content-area`, InfoFinland `#content`.
- Run 26 Nov: **61 chunks** from 13 sources (length 110–499, avg 451 chars). Checked samples by reading them: lists intact,
  no menus or opening hours.
- Known weak spots, to watch in brick 6: chunks from the middle of the long Metsäsairila "Sorting instructions" page
  may lose their bin heading (possible fix: put the page title in front of each chunk when embedding);
  Palpa text keeps the site's hard line breaks mid-sentence; a few short tail chunks mostly repeat the overlap.

### LIMITATIONS.md (27 Nov)
- Created `LIMITATIONS.md` with every limitation found in bricks 1–4: detection rate (58% vs 75% target), missed
  far/held/tilted items, wrong-label risk, no COCO class for cans/cartons, material and deposit not visible,
  small test set with easy "none" photos, Mikkeli-only and possibly outdated sources, copyright (links only),
  layout-dependent extraction, chunks losing their heading, hardware/iCloud. Retrieval and answer limitations follow after bricks 6, 7, 10.


### Brick 5 — embeddings + Chroma (5 Dec) (done)
- `src/config.py`: `EMBED_MODEL`, `CHUNKS_PATH`, `INDEX_DIR`, `COLLECTION`; `ingest.py` now imports `CHUNKS_PATH` from it.
- `src/build_index.py`: loads `chunks.jsonl`, embeds with `paraphrase-multilingual-MiniLM-L12-v2` on `mps`
  (384 numbers per chunk, normalised), deletes the old `index/`, stores ids, texts, embeddings and `file/title/url` metadata in Chroma.
- Run 5 Dec: **61 chunks indexed**, `index/` = 872 KB. First run downloads the model (~470 MB) once.
- Checks: model loads offline with `HF_HUB_OFFLINE=1` (without it, it first tries the internet, then uses the cache);
  16/61 chunks are over the 128-token limit (129–145 tokens) -> their last few tokens are not embedded.
- Smoke test (not the real test): "Where do I put a drinking glass?" -> top 2 were Palpa deposit glass bottles and InfoFinland
  "NO: glassware" (glass packaging); the Metsäsairila glass-and-ceramics chunk was not in the top 2. Retrieval is measured in brick 6.

### Brick 6 — retrieval only (5 Dec) (done)
- `src/rag.py`: `retrieve(question, k=4)` embeds the question with the same model, queries Chroma, returns
  `id, text, title, url, distance` per chunk, best first. Model and collection load once at import.
  Terminal check: `python src/rag.py "your question"`.
- `data/test/questions.csv`: 15 questions (`question, relevant_chunks, expected_answer`), written after reading
  the chunks (wording may be closer to the guides than real users' questions) -> to be reviewed and reworded. Cover the 5 test items + carton, paper, batteries, glass jar,
  toothbrush, paint, deposit rules.
- `src/retrieval_test.py`: Hit@4 + rank of the first relevant chunk; saves `results/retrieval_<date>_chunk<size>.csv` with the settings.
- Run 5 Dec (MiniLM, chunk 500/100, top-4): **Hit@4 = 11/15 = 73%**, Hit@1 = 8/15. Passes the brick target (≥ 7/10),
  below the 80% testing-plan target.
- Student added a 16th question (banana peel). Answer key switched from chunk ids to answer phrases (see decisions).
- Improvement round (goal: ≥ 80%): chunk-size experiment + title prefix -> chosen 500 + title: **Hit@4 = 15/16 = 94%**.
  `config.py` now has `EMBED_WITH_TITLE`; `build_index.py` embeds "<title>: <text>"; results files carry the setting in their name.

### Brick 7 — answer generation with Ollama (5 Dec) (in progress)
- `src/rag.py`: `generate(question, chunks)` sends a system prompt with the answer rules + the 4 numbered excerpts
  (title + text) to Ollama (`llama3.2:3b`, temperature 0) and returns the answer; `sources(chunks)` gives the unique
  title + URL pairs shown under it. `python src/rag.py "question"` prints answer + sources.
- `src/config.py`: `LLM_MODEL`, `NOT_SURE`.
- Without Ollama, `generate()` raises `ConnectionError: Failed to connect to Ollama` -> the app (brick 9) will catch this
  for its "retrieval only" fallback.
- Ollama app installed by the student, `llama3.2:3b` pulled (2.0 GB, Q4 quantised).
- Student wrote 5 out-of-scope questions and 2 new in-scope questions (dying plants, coloured plastic wrapper) -> `heldout` set.
- `src/answer_test.py`: runs every in-scope and out-of-scope question through `retrieve()` + `generate()`, saves
  `results/answers_<date>.csv`; out-of-scope auto-graded, in-scope graded by hand.
- Run 5 Dec (llama3.2:3b, temperature 0, top-4, chunk 500 + title): **out of scope 5/5 "not sure"**; in scope: answers
  saved for grading (preliminary reading about 9/18 correct bins; to be confirmed by hand). 23 questions in 74 s (~3 s each).
- Retrieval held-out check: **2/2** (both rank 2); tuning set unchanged at 15/16.
- Student graded v1: **9/18 correct bins** (tuning 8/16, held-out 1/2). Saved in `results/answers_2026-12-05_v1.csv`.
- Prompt v2 (`PROMPT_VERSION` in `rag.py`, recorded in results and in the file name): explains headings = bins and
  Yes/No lists, one-line bin in the guide's words, one example answer (aluminium foil, not a test question).
- v2 graded: **14/18** (student confirmed toothbrush -> mixed waste, so "Plastic" = 0).
- Prompt v3 (condition rule, stronger No rule, 2nd example): **15/18** (tuning 13/16, held-out 2/2); out of scope 5/5.
- Student decision: wrong answers must be avoided even at the cost of more "not sure" -> measure = fewest wrong answers.
  v1/v2/v3: wrong 3/3/2, not sure or no bin 6/1/1, correct 9/14/15.
- Prompt v4 (caution rules + "not sure" example): **15 correct / 2 no bin / 1 wrong** (v3: 15 / 1 / 2). Germany can now
  answered correctly ("no deposit"); only wrong answer left: pizza box (missing heading in the chunk).
- Safety net: `rag.ask()` + `MAX_DISTANCE = 0.70`. Rerun: answers identical to v4 (23/23), so same verdicts;
  the model is now skipped for 4/5 out-of-scope questions (all but the bus engine, 0.596) and 0/18 in scope.
  File: `results/answers_2026-12-05_v4_maxdist0.7.csv` (has `best_distance`, `used_llm`).
- Section headings in chunks (step 3, for the pizza box): `ingest.py` got `html_sections()`, which splits each page at its
  `<h2>`/`<h3>` headings and bold Yes/No labels ("Glass packages – No") and puts the heading on the first line of every
  chunk; 72 chunks instead of 61. Result: pizza box fixed, but retrieval 13/16 (was 15/16) and answers 12 correct / 5 no bin
  / 1 wrong (was 15 / 2 / 1). Turned off with `SPLIT_SECTIONS = False`; rebuilt index is back to 61 chunks and 15/16.
  Files: `results/retrieval_2026-12-05_chunk500_title_sections.csv`, `results/answers_2026-12-05_v4_maxdist0.7_sections.csv`.
- Result files now include `_sections` in the name when the setting is on, so the two setups can't overwrite each other.
- **Current setup for brick 7:** prompt v4, `MAX_DISTANCE = 0.70`, chunk 500 + title, no sections:
  15 correct / 2 no bin / 1 wrong (pizza box) of 18, out of scope 5/5.
- **Next:** (4) 5 new held-out questions from the student, run once on the current setup; then brick 8.
  Fallback if wrong answers appear: compare qwen2.5:3b on the same measure.

### Brick 8 — bridge detection -> RAG (6 Dec) (done)
- `data/item_map.csv`: one row per class in `WASTE_CLASSES`: YOLO label -> item name in the guides' words
  ("wine glass" -> "drinking glass", "banana" -> "banana peel") + choices for labels whose material or deposit the camera
  can't see. Student added "metal can without a deposit" to the bottle row.
- `src/bridge.py`: `load_item_map()` (CSV -> dict, empty cells read as "" not NaN) and `make_query(name)`
  (first "How do I sort a plastic cup?", now "Where do I put a drinking glass?"; "an" before vowels).
  `python src/bridge.py` prints every possible question (23 at first, 20 after the changes).
- `bridge.py` main: `python src/bridge.py <photo>` runs photo -> `detect()` -> numbered choices (`ask_choice()`, terminal
  version of the app's buttons) -> `make_query()` -> `rag.ask()` -> answer + sources. Without a photo it prints every question.
- Terminal runs on test photos: bottle, glass (detected as cup), carrot, spoon, can (detected as bottle -> "metal can with
  a deposit" -> reverse vending machine) and an empty photo ("No waste item recognised. Type your question instead").
  The deposit-can question the app sends now gets the right answer (open since brick 6).
- Found: the bridge's wording decides between right and wrong answers. Compared two templates on all items, then made three
  changes (student's decision): "Where do I put" template, choice names in the guides' words, choices without guide
  coverage removed (see Decisions and Experiments).
- Final run, once, after the changes: **20 questions, 13 correct / 3 no bin / 4 not sure / 0 wrong**.
  File: `results/bridge_2026-12-06_where.csv` (verdicts by hand).
- Done when "photo -> label -> (question) -> answer works in terminal": met.

**Key ideas of brick 8 (to explain at the demo):**
- *Why the bridge exists:* YOLO only gives a class name ("cup", "bottle"); the RAG part needs a question. The bridge turns
  one into the other, and asks the user only what the camera can't see (material, deposit).
- *Why choices are full names:* each choice is exactly the text that is searched and shown as a button, so what the user
  picks is what the app asks. Joining "material + item" broke for cans ("a metal can with a deposit bottle").
- *Why the wording changes the answer (two reasons):* (1) the search compares the meaning of the question with the chunks,
  so "glass cup" lands near "glass packages" chunks while "drinking glass" lands near the "Glass and ceramics" chunk that
  lists it; (2) the small language model was tuned (prompt v1-v4) mostly on "Where do I put…" questions, and behaves less
  reliably on other wording. A fixed template removes this risk for the Scan tab; typed questions still have it.
- *Why remove choices instead of keeping them:* for plastic cup/bowl/spoon the guides have no rule, and the model invented
  one ("the guide lists plastic spoons under plastic packages"). Same rule as brick 2 and 7: a missing answer is better
  than a wrong one. The user can still type the question.
- *Why `detect` and `rag` are imported inside `if __name__ == "__main__"`:* importing them loads YOLO, the embedding model
  and the Chroma index (several seconds). Printing the question list doesn't need them, so it stays fast.
- *Why `keep_default_na=False`:* pandas reads an empty cell as NaN (a float), and `.split("|")` on a float crashes; this is
  the same crash as the empty cell in `questions.csv` (brick 6).

### Brick 9 — Streamlit app (6 Dec) (in progress)
Plan: 9.1 layout + Ask tab + fallback, 9.2 Scan tab, 9.3 tidy answers, 9.4 sidebar + classmate test.
- 9.1 `app.py`: Scan and Ask tabs, models loaded once (`load_models()` with `@st.cache_resource`), Ask tab answer card
  (line 1 = bin as heading, line 2 = reason, sources as links), retrieval-only fallback when Ollama is not running.
- Checked with Streamlit's `AppTest` (runs the app without a browser): no errors; "Where do I put a pizza box?" gives the
  known wrong answer (LIMITATIONS 4.2), so the example in the question box is coffee grounds instead. With Ollama
  unreachable (`OLLAMA_HOST=127.0.0.1:1`) the warning and 4 excerpts are shown, no crash.
- Student tried the Ask tab: "where do I throw a carrort" -> "not sure". Cause: best chunk at 0.743 > `MAX_DISTANCE` 0.70,
  so the safety net answered without the model (first real in-scope question blocked, as LIMITATIONS 4c.4 warned). Even
  below the threshold the model says "not sure", because the guides only say "fruit and vegetable peels" / "food scraps".
  Other everyday questions (plastic bottle, banana peel, milk carton, coffee grounds) were answered.
- 9.2 Scan tab: `st.camera_input` -> `detect.detect()` -> photo with the box drawn (`draw_box()`, PIL) -> choices as a
  radio (only for bottle, cup, bowl, spoon) -> `bridge.make_query()` -> same answer card as the Ask tab. Nothing detected
  -> message to retry or use the Ask tab. Checked on test photos (bottle, glass -> cup, can -> bottle, carrot, spoon, empty).
- Added a photo upload as a demo backup (closed expander under the camera, same `scan()` path).
- 9.3 `rag.clean_answer()` + hint under "not sure". Before/after checked on every distinct answer in the v4, sections and
  bridge result files, e.g. "[2] Metsäsairila: Glass and ceramics / … / NO: glass objects…" -> "Glass and ceramics / Window
  and mirror glass"; "[1]" -> "not sure". Answers that never named a bin ("Metsäsairila / Empty, clean and dry metal cans…")
  now start with their reason: still no bin, but no longer a page name pretending to be one. App checked with `AppTest`.
- 9.4 sidebar (confidence slider, retrieval-only switch, models caption) and a usage line per tab. The fallback display is
  one function `show_excerpts()` used by both the switch and the Ollama `ConnectionError`. Checked with `AppTest`:
  default 0.3, switch on -> 4 excerpts, switch off -> normal answer, no errors.
- **Still to do for "done":** classmate test (someone else uses the app without help; results below when done).

### Held-out check for bricks 6-7 (6 Dec) (done)
- Student wrote 8 new questions without looking at the guides (hair spray, old clothes, old cables, phones, shoes, old
  pillows, blade, car tyres). Guide text searched for each item first; answer keys proposed and agreed before any run.
  Blade and car tyres are not in the guides -> out-of-scope set.
- Ran `retrieval_test.py` and `answer_test.py` once (prompt v4, `MAX_DISTANCE` 0.70, chunk 500 + title). The 23 old
  questions gave word-for-word the same answers as on 5 Dec, so their verdicts were carried over.
- **Held-out results: retrieval Hit@4 5/8 = 62% (tuning 94%); answers 5 correct / 2 not sure / 1 wrong of 8;
  out of scope 1/2.** Files: `results/retrieval_2026-12-06_chunk500_title.csv`, `results/answers_2026-12-06_v4_maxdist0.7.csv`.
- Not tuned afterwards: fixing these answers now would turn the held-out set into another tuning set.

### Brick 10 — evaluation notebook (6 Dec) (in progress)
- `notebooks/evaluate.ipynb`: one section per test of the testing plan (detection + confusion matrix + per scenario,
  threshold, retrieval chunk-size experiment + tuning/held-out, answers per prompt version + tuning/held-out, out of
  scope, bridge questions, end to end) and a summary table against the targets. Reads `results/*.csv`; saves charts as
  `results/eval_2026-12-06_<name>.png` and the table as `results/eval_2026-12-06_summary.csv`. Run with outputs saved,
  so the charts are visible on GitHub without running it.
- Executed from the terminal with `nbclient` (installed in the venv only for this; VS Code's Run All needs only `ipykernel`).
- Two chart fixes after looking at them: legend moved outside the answers chart (it covered a bar), white numbers on
  dark squares in the confusion matrix.
- `data/test/end_to_end.csv` created (header only).
- **Still to do:** end-to-end test with real items on the camera (student), then run the notebook again.

**Brick 10 explained (to read and learn from; also answers for the demo):**

What the evaluation shows:
- *Light is not the detection problem, distance and angle are.* Per scenario: easy and dim 100%, clutter and held 50%,
  far and odd pose 25%. A nano model trained on COCO sees small, far or tilted items poorly.
- *Every detection miss is a "none", never a wrong label.* The confusion matrix has no numbers outside the diagonal and
  the "none" column. That is why 0.3 was the right threshold: it is the lowest one with 0 wrong labels (0.25 and below
  give 1 wrong label; higher thresholds only lose correct detections).
- *Two detection numbers, on purpose.* 24/34 = 71% on all photos, but the can and "none" photos are correct almost
  automatically, so the honest number is the detection rate on the 24 photos of detectable items: 14/24 = 58%.
- *The page title in the embedding was the biggest single improvement.* Retrieval at 500 characters went from 75% to
  94% with the title, because chunks from the middle of a page no longer lose which bin they are about.
- *Tuning scores are optimistic, held-out scores are honest.* Settings and prompt were chosen on the tuning questions
  (retrieval 94%, answers 81%); on new questions written without looking at the guides: 62% and 62%. Showing both is the
  point: it proves the testing was honest, and it is normal for a system tuned on a small set.
- *Wrong answers are rare but not zero.* 1 of 16 tuning (pizza box), 1 of 8 held-out (hair spray), 0 of 20 bridge
  questions. Both wrong answers followed a retrieval miss: when the right chunk is not found, the small model sometimes
  guesses instead of saying "not sure".
- *Prompt versions:* v1 -> v4 went from 8 to 13 correct and from 2 to 1 wrong on the 16 tuning questions (chart
  `eval_2026-12-06_answers_prompts.png`).

How the notebook works:
- It only **reads** the saved result files in `results/` (made by the test scripts and graded by hand); it does not run
  YOLO or the language model again. So its numbers match the hand-graded verdicts exactly and it runs in seconds.
- Each section: a short explanation (markdown), the code, a chart saved as `results/eval_<date>_<name>.png`.
  The last cell saves the summary table `results/eval_<date>_summary.csv` (test, result, target, met).
- To refresh it: open `notebooks/evaluate.ipynb` in VS Code, choose the `.venv` kernel, click **Run All**.
- Outputs are saved inside the notebook, so the charts are visible on GitHub without running it.

How to do the end-to-end test (`data/test/end_to_end.csv`), about 15 items, default settings, normal room light:

| Column | What to write |
|---|---|
| item | what was held up, e.g. "plastic bottle with deposit" |
| expected_bin | the right answer from the guides, written **before** scanning |
| detected | what the app said it saw ("none" if nothing) |
| choice | what was picked in "Which one is it?", or empty |
| app_answer | line 1 of the answer card |
| verdict | correct / no bin / not sure / wrong |
| notes | anything odd |

Mix the 10 classes the camera knows (bottle, can, glass, cup, bowl, spoon, carrot, banana, apple, orange, book).
If nothing is detected: "none" under detected and verdict "not sure" (unless the Ask tab was used; then say so in notes).
Afterwards run the notebook again; section 7 and the summary pick the results up automatically.

### Brick 12 — README, architecture slide, LIMITATIONS (6 Dec) (done)
- `README.md`: summary, how it works (5 steps + safety measures), results table against targets, install and run steps
  (venv, `ollama pull`, download -> ingest -> build_index, `streamlit run app.py`), terminal checks, structure, sources,
  AGPL note. Checked the offline claim: the embedding model is downloaded by `build_index.py`, the YOLO weights on the
  app's first start; the app itself sets `HF_HUB_OFFLINE=1`.
- `docs/architecture.png` from `docs/make_architecture.py`: live path (photo -> YOLO -> bridge -> question -> embed ->
  retrieve -> generate -> answer card), the safety net and the fallbacks in red, the offline index build below.
  Redrawn twice after looking at it (labels on arrows overlapped the boxes; a note crossed an arrow).
- `LIMITATIONS.md` final check: outdated lines updated (header, held-out results in 4b.1, 4b.4, 4c.1, 4c.2b), new
  section 4e (the app), "Still to be tested" = end-to-end test and classmate test.
- Showcase checklist: prototype (done, offline), repo + README (done), evidence of testing (notebook, charts,
  LIMITATIONS: done except the end-to-end test), architecture slide (done). Still open: end-to-end test, classmate
  test, rehearsed 60-second demo, backup screen recording.

---

## Problems and fixes

| Date | Problem | Cause | Fix |
|---|---|---|---|
| 10 Nov | Import check looked "stuck" | First import of PyTorch-based libraries is slow (~18 s), not a hang | Waited; later imports are faster |
| 26 Nov | `detect.py` hung forever at 0% CPU | Project was in iCloud-synced `~/Documents`; macOS had offloaded OpenCV libraries in `.venv` ("dataless" files), Python waited for iCloud to download them | Cloned repo from GitHub to `~/Developer/sort-it-right`, rebuilt `.venv` from pip cache |
| 26 Nov | VS Code showed an error "';' expected" in `data/raw/infofinland_waste_and_recycling.html` | VS Code's JavaScript checker reads the website's own inline script (Liferay CMS); not our code and not a broken download | Nothing to fix: `ingest.py` removes all `<script>` tags and only keeps visible text. Files in `data/raw/` are never edited by hand |
| 26 Nov | Every Metsäsairila page's text started with a long opening-hours list (Finnish on one page) | The site puts an opening-hours widget inside the main content area | `ingest.py` keeps only the `.js-hide-asiointi` div, which holds the page text without the widget |
| 5 Dec | Loading the embedding model offline printed "Could not reach the Hub" | sentence-transformers checks Hugging Face for a newer model version on every load | Set `HF_HUB_OFFLINE=1`; it then loads straight from the local cache (to be set in the app) |
| 5 Dec | 16/61 chunks are longer than the model's 128-token limit; "Where do I take leftover paint?" found no relevant chunk | MiniLM ignores everything after 128 tokens; "HAZARDOUS WASTE: Paint…" was at the end of the longest chunk (145 tokens) | Chunk 500 + page title in the embedding (paint now found at rank 3); limit documented in LIMITATIONS.md 4.4 |
| 5 Dec | A new test question with only the question filled in would crash `retrieval_test.py` | Empty CSV cell -> pandas `NaN` (a float) -> `.split("|")` raises `AttributeError` | Every row needs all columns; answer chunks can be found by searching `data/chunks.jsonl` |
| 5 Dec | The chunk-id answer key could not compare chunk sizes, and it missed correct chunks | Chunk ids (`file#n`) point to different text for each chunk size; ids were labelled from 420-char previews of 500-char chunks | Switched to answer phrases; checked that they match every labelled chunk (all extra matches were genuine answers) |
| 5 Dec | The first retrieval results file (15 questions, chunk-id key) was overwritten | File name = date + chunk size only; the rerun the same day used the same name | Numbers of that run are kept in Experiments below. File names now also include the title setting |
| 5 Dec | Deposit-can question no longer found after adding page titles | "Energy drink" is close in meaning to "energy-saving"/electrical-equipment chunks | Open: brick 8 tests the query the app itself sends for a can ("metal can with a deposit") |
| 5 Dec | `generate()` failed with `ConnectionError: Failed to connect to Ollama` | Ollama (the app that runs the local model) was not installed; the `ollama` Python package is only a client for it | Install the Ollama app, then `ollama pull llama3.2:3b` |
| 5 Dec | Deposit-can question answered "Return to a metal collection point" (wrong, deposit cans go back to the shop) | Retrieval missed the deposit rule for this wording, and the model filled the gap from "non-deposit cans -> metal" | Open: improve retrieval/prompt; brick 8 tests the app's own can query |
| 5 Dec | Plastic wrapper answered "Mixed waste…" | The model copied a line from a "No:" list in the excerpt | Open: prompt rule on Yes/No lists |
| 5 Dec | Pizza box answered "Paper bags" (prompt v4) | The chunk with "pizza boxes" starts in the middle of the Carton packages list; its heading is in the previous chunk | Tried section headings in every chunk (fixed it, but made other answers worse, see Experiments); still open, documented in LIMITATIONS.md 4.2 |
| 5 Dec | First section-heading version: generic chunks matched every question | Every Metsäsairila bin page has the headings "How to recycle?" and "What's the outcome?"; as own sections they became short chunks that look like any "How do I recycle…" question | Kept those two headings as normal text (`GENERIC_HEADINGS`) |
| 5 Dec | A continuation chunk of "Glass packages" could be read as a Yes list | The "No:" label was in the previous chunk, so drinking glasses looked like glass packages | Bold Yes/No labels also start a section ("Glass packages – No") |
| 5 Dec | The v4 + safety-net results files were overwritten by the section-heading runs | File names did not include the new setting | Section-run files renamed to `_sections`; names now include it automatically. v4 + safety net rerun after turning sections off: 23/23 answers identical to v4, verdicts copied from v4 |
| 6 Dec | First `item_map.csv` built broken questions ("a metal can with a deposit bottle", "a apple core") | The query joined material + item, but a can is not a bottle; no a/an rule | Choices are full names; `make_query()` picks "an" before a vowel |
| 6 Dec | Test loop failed with `data/test/bottle_02 1.jpeg does not exist` | zsh does not split `"bottle_02 1"` into two words like bash does | Wrote the runs as `bottle_02:1` and split on the colon |
| 6 Dec | "Where do I put a glass cup?" and "How do I sort a drinking glass?" answered Glass packages (wrong) | Wording outside the guides' words / outside the wording the prompt was tuned on; the model then read a "No" list as a bin | Template "Where do I put" + choice "drinking glass" |
| 6 Dec | In the app every carrot question got "not sure" | Safety net: "where do I throw a carrot" is 0.743 from the best chunk (limit 0.70); and the guides never say "carrot", so the model's caution rule also says not sure | Open: kept as a safe miss (LIMITATIONS 4c.4, 4d.3); a hint under "not sure" answers planned in 9.3 |
| 6 Dec | Held-out "hair spray" answered "Plastic packages… listed under plastic packages" (wrong, made up) | The hairspray rule ("residues of… pressure (e.g. … hairspray) -> hazardous waste") is in metal-page chunks that were not in the top 4 (retrieval miss); the model then invented a listing instead of saying not sure | Open, not tuned (held-out): LIMITATIONS 4c.5 |
| 6 Dec | Held-out "car tyres" (out of scope) answered with a copied hazardous-waste list | Best chunk 0.61 < 0.70, so the safety net let it through; the model pasted an excerpt instead of saying not sure | Open: LIMITATIONS 4c.5; graded wrong |
| 6 Dec | "phones" counted as a retrieval miss although the answer was correct | The key phrase `phones, radios` is in the Metsäsairila guide; the retrieved InfoFinland chunk says "all electric or battery-powered devices" instead. The key was fixed before the run, so it stays a miss | Kept as is (no changing keys after the run) |
| 6 Dec | "old pillows" answered "Mixed waste / Pillows, pet beds / I'm not sure" | The model named the right bin and then added the not-sure line; the automatic verdict counts any "I'm not sure" as not sure | Kept as "not sure" (rule set before the run); in the app the answer shows Mixed waste followed by a not-sure line |

---

## Experiments

### Confidence threshold (brick 2)
Run: 26 Nov, model `yolo26n.pt`, device mps, 34 photos (`data/test/labels.csv`), thresholds 0.1–0.9.
Files: `results/threshold_photos_2026-11-26.csv` (per photo), `results/threshold_summary_2026-11-26.csv`.

| Threshold | Correct (34) | Missed | Wrong | Detected of 24 detectable items* |
|---|---|---|---|---|
| 0.10–0.25 | 24 | 9 | 1 | 14 = 58% |
| **0.30** | **24** | **10** | **0** | **14 = 58%** |
| 0.40 | 22 | 12 | 0 | 12 = 50% |
| 0.50 | 18 | 16 | 0 | 8 = 33% |
| 0.60 | 17 | 17 | 0 | 7 = 29% |
| 0.70 | 16 | 18 | 0 | 6 = 25% |
| 0.80 | 14 | 20 | 0 | 4 = 17% |
| 0.90 | 11 | 23 | 0 | 1 = 4% |

\*bottle, glass, carrot, spoon (6 each). Cans and `none` photos are left out of the %: cans are graded correct even when
nothing is detected (`none|bottle`), and `none` photos have nothing to detect.

**Chosen: 0.3.** Decision rule (set before the run): fewest wrong labels while detecting ≥ 75%. **No threshold reached 75%**
(max 58%), so the rule had no valid answer. 0.3 still dominates every other threshold: same detections as 0.1–0.25 but
0 wrong instead of 1, and more detections than 0.4+ with the same 0 wrong. Accepted 58% (below the 75% target) because of the code freeze.

Observations:
- **Only wrong label:** `bottle_06` (bottle lying on its side) -> `banana` 0.28. Removed by 0.3.
- **10 detectable photos are never found, at any threshold** (no waste class even at 0.05): far (glass_04, carrot_04, spoon_04),
  held / odd pose (bottle_05, glass_05, glass_06, spoon_06), light clutter (carrot_01, spoon_01). A threshold can't fix these;
  it is a limit of the nano model on small, tilted or hand-held objects.
- Easy shots score low too: bottle_02 0.31, glass_02 0.48 -> the nano model is borderline even on clean photos.
- **Cans:** 2/6 detected as `bottle` (easy 0.40, dim 0.63), 4/6 `none` -> all 6 recoverable by the app (material buttons or manual pick).
  Graded correct by design, so they do not show up as misses.
- The bowl in carrot_01 / spoon_01 was **not** picked up, so the "bowl trap" caused no wrong label.
- `none` photos: 0 false alarms, but they are easy scenes (see decisions).

For LIMITATIONS.md: 58% detection on own photos (target was 75%); far, hand-held and tilted items are often missed;
cans and cartons are not COCO classes; `none` test set is easy. Possible fixes (future work): bigger model (`yolo26s`),
YOLOE-26 open-vocabulary, fine-tuning on own photos; for the demo: hold the item close and upright.

### Retrieval (brick 6), first run
Run: 5 Dec, `paraphrase-multilingual-MiniLM-L12-v2`, chunk 500 / overlap 100, top-4, 61 chunks, 15 questions,
answer key = chunk ids (later replaced by answer phrases). Its results file was overwritten by the rerun (see Problems).

**Hit@4 = 11/15 = 73%, Hit@1 = 8/15.**

Misses and their causes:
- *Drinking glass* and *plastic shampoo bottle*: the words "glass" / "bottle" pull the search towards Palpa's deposit
  bottle chunks; the specific chunks (Metsäsairila glass and ceramics, plastic packages) lose.
- *Glass jam jar*: InfoFinland's rule "YES: glass containers (bottles and jars)" is split across chunks #5 and #6;
  #6 was found but holds only half the rule, so it is not counted (answer key fixed before the run).
- *Leftover paint*: "HAZARDOUS WASTE: Paint, glues…" is at the end of the PDF chunk #3 (145 tokens, the longest),
  past the model's 128-token limit, so "paint" was never embedded. First real case of LIMITATIONS 4.4.

Ideas to test next (one change at a time, same 15 questions): smaller chunks (300) for the chunk-size experiment;
page title in front of each chunk when embedding.

### Chunk size x title prefix (brick 6 improvement round)
Run: 5 Dec, MiniLM, overlap 100, top-4, 16 questions, answer phrases. Files: `results/retrieval_2026-12-05_chunk<size>[_title].csv`.

| Chunk size | Chunks | Title in embedding | Hit@4 | Hit@1 |
|---|---|---|---|---|
| 300 | 117 | no | 10/16 = 62% | 4 |
| 500 | 61 | no | 12/16 = 75% | 8 |
| 800 | 37 | no | 13/16 = 81% | 10 |
| 300 | 117 | yes | 11/16 = 69% | 4 |
| **500** | **61** | **yes** | **15/16 = 94%** | **8** |
| 800 | 37 | yes | 15/16 = 94% | 11 |

- Smaller chunks (300) are worse: each chunk holds too little context, e.g. list items without their bin.
- The title prefix is the biggest single gain (+3 questions at 500): drinking glass, shampoo bottle, jam jar and paint
  now hit, because chunks from per-bin pages start with "Metsäsairila: Glass and ceramics", "…: Plastic packages" etc.
- Regression: the deposit-can question (rank 3 without title) now misses; "energy drink" pulls towards electricity chunks.
  Brick 8 will test the query the app actually sends for a can.
- **Caveat: 6 settings were compared on the same 16 questions and the best kept**, so 94% is optimistic (tuned on the test set).
  Next: 5 new held-out questions written by the student, not used for choosing, to check it.

### Answers (brick 7), first run
Run: 5 Dec, `llama3.2:3b`, temperature 0, top-4, chunk 500 + title, prompt v1. File: `results/answers_2026-12-05.csv`.

- Out of scope: **5/5** answered "I'm not sure – check the guide." (incl. the borderline bus engine and chair, and the
  "clean my computer" trap).
- In scope (18): preliminary reading about **9/18 correct bins** (to be confirmed by hand). Patterns:
  1. **Too cautious (4):** broken mirror, toothbrush, can bought in Germany, leftover paint -> "not sure" although a chunk
     with the answer was retrieved. Safe failure (user is sent to the guide).
  2. **Confidently wrong (2):** deposit can -> "metal collection point" (the one retrieval miss: the deposit rule was not in
     the excerpts, so the model generalised from "non-deposit cans -> metal"); coloured plastic wrapper -> "mixed waste"
     (copied a line from a "No:" list).
  3. **No bin named (3):** pizza box ("the bin marked 'Metsäsairila: Sorting instructions'"), milk carton, newspapers.
     Chunks from the middle of the long "Sorting instructions" page don't contain their heading (e.g. "Carton packages"),
     so the model can't tell which bin a list belongs to. The title prefix fixed this for search, not for the model.
  4. **Format ignored:** answers copy source titles ("Metsäsairila: Metal") and run longer than two lines.

### Answers, prompt v2
Run: 5 Dec, same settings as v1, prompt v2. File: `results/answers_2026-12-05_v2.csv`.

| | v1 | v2 |
|---|---|---|
| In scope, correct bin | 9/18 (50%) | 14/18 (78%) — tuning 13/16, held-out 1/2 |
| In scope, "not sure" | 4 | 1 |
| In scope, confidently wrong | 2 (deposit can, wrapper) | 3 (pizza box -> "paper bags", toothbrush -> plastic, wrapper -> mixed waste) |
| Out of scope, "not sure" | 5/5 | 5/5 |

- Fixed by v2: deposit can (reverse vending machine, although the reason quotes the non-deposit sentence), milk carton,
  newspapers, paint, broken mirror (right bin, but a contradicting second line "NO: broken glass objects").
- Trade-off: fewer "not sure" answers but one more confidently wrong one; the project rule says a wrong answer is worse than a miss.
- Still wrong: two "No:" list misreads (toothbrush, wrapper) despite the new rule; pizza box = missing heading
  ("Pizza boxes" listed in a chunk whose "Carton packages" heading is in the previous chunk).
- Format still not always followed (source titles copied, a list pasted for the pizza box).

### Answers, prompt v3
Run: 5 Dec, same settings, prompt v3. File: `results/answers_2026-12-05_v3.csv`.

| | v1 | v2 | v3 |
|---|---|---|---|
| In scope, correct bin | 9/18 (50%) | 14/18 (78%) | **15/18 (83%)** — tuning 13/16, held-out 2/2 |
| In scope, "not sure" | 4 | 1 | 0 |
| In scope, confidently wrong | 2 | 3 | 2 (pizza box -> "paper bags"; can bought in Germany -> "reverse vending machine") |
| Out of scope, "not sure" | 5/5 | 5/5 | 5/5 |

- Gained: coloured plastic wrapper (now "Plastic packages" first, but followed by a pasted "No:" list).
- Lost: can bought in Germany went from a safe "not sure" to a wrong answer. Each prompt version made the model
  more willing to answer (in-scope "not sure": 4 -> 1 -> 0).
- Toothbrush: "No" (correct that it isn't plastic) but no bin named -> 0.
- Answer quality: contradicting second lines (mirror, wrapper) from pasted "NO:" lines; "Metsäsairila:" sometimes
  in front of the bin (can be stripped by the app). Pizza box = missing heading in the chunk (data problem, not prompt).
- 83% is tuned on these questions; to be checked on new held-out questions.

### Answers, prompt v4 (caution)
Run: 5 Dec, same settings, prompt v4. File: `results/answers_2026-12-05_v4.csv`. All four versions graded in 3 groups:

| | Correct | Not sure / no bin | Wrong | Out of scope "not sure" |
|---|---|---|---|---|
| v1 | 9 | 6 | 3 | 5/5 |
| v2 | 14 | 1 | 3 | 5/5 |
| v3 | 15 | 1 | 2 | 5/5 |
| **v4** | **15 (83%)** | **2** | **1** | **5/5** |

- The caution rule cost no correct answers and fixed the Germany can ("No – deposit only for containers in Palpa's
  system"); the deposit-can answer now also gives the right reason.
- Spoon dropped to "no bin" (line 1 "Metsäsairila", bin only implied by "small metal items"); toothbrush stays "No" without a bin.
- Only wrong answer: pizza box -> "Paper bags" (data problem: the chunk's "Carton packages" heading is in the previous chunk).
- Still tuned on the same 18 questions; held-out check pending.

### Safety-net threshold (best-chunk distance)
Best retrieved chunk's cosine distance per question (MiniLM, chunk 500 + title, 5 Dec):
- In scope (18): 0.367 (milk carton) … 0.672 (leftover paint).
- Out of scope (5): bus engine 0.596, chair 0.710, cleaning a computer 0.717, car 0.766, health centre 0.897.
- The groups overlap: the bus engine is closer than 4 in-scope questions, so no threshold can catch it without blocking
  real questions; the model handles it ("not sure").

| Threshold | Out of scope stopped by code | In scope blocked | Margin above furthest in-scope |
|---|---|---|---|
| **0.70 (chosen, provisional)** | 4/5 | 0/18 | 0.028 (thin) |
| 0.75 | 2/5 | 0/18 | 0.078 |

Chosen 0.70 because a "not sure" is better than a wrong answer; to be checked with the held-out questions
(if real questions get blocked, raise to 0.75).

### Section headings in chunks (step 3, pizza box)
Run: 5 Dec, prompt v4, `MAX_DISTANCE` 0.70, chunk 500 + title, with and without `SPLIT_SECTIONS`.

| | Chunks | Hit@4 tuning | Hit@4 held-out | Correct | Not sure / no bin | Wrong | Out of scope |
|---|---|---|---|---|---|---|---|
| **Without sections (kept)** | 61 | 15/16 | 2/2 | 15 | 2 | 1 (pizza box) | 5/5 |
| With sections | 72 | 13/16 | 2/2 | 12 | 5 | 1 (coffee grounds) | 5/5 |

Answers that changed (with sections):
- Better: pizza box wrong -> correct ("Carton packages"); spoon no bin -> correct ("metal packaging bin", borderline: bin named on line 2).
- Worse: drinking glass, AA batteries ("[1]"), newspapers, plastic wrapper correct -> no bin (the model copied the
  heading line instead of naming a bin); coffee grounds correct -> **wrong** ("Palpa / mixed waste").
- Retrieval misses with sections: deposit can, shampoo bottle and coffee grounds (both rank 5).

Why it got worse (likely): shorter sections give shorter chunks, and a chunk now starts with a heading that is often a
list label rather than a bin, which the small model copies as its answer. Distances for the safety net did not change
the decision (in scope max 0.672, out of scope from 0.596), so 0.70 still holds.

Decision: off. It swaps one wrong answer for another and loses 3 correct answers.

### Bridge question template (brick 8)
Run: 6 Dec, prompt v4, `MAX_DISTANCE` 0.70, chunk 500 + title. Every question the first `item_map.csv` could build (23),
with two templates. Graded by hand against the guides.

| Template | Wrong | Examples of wrong answers |
|---|---|---|
| "How do I sort a/an …?" | 6 | drinking glass and glass cup -> Glass packages; paper cup -> Paper; plastic bottle without deposit -> Mixed waste; book -> biowaste; plastic spoon -> Plastic packages |
| "Where do I put a/an …?" | 4 | glass cup -> Glass packages; paper cup -> Paper; plastic bowl and plastic spoon -> Plastic packages (made up) |

All answers: `results/bridge_2026-12-06_templates.csv`. Grading was checked against the guide text (chunks), agreed with the student:

| Item | What the guides say (source) |
|---|---|
| drinking glass, glass cup, glass bowl | Glassware: "Glass and ceramics, to an ecopoint" (Metsäsairila); NOT glass packages ("NO: glassware", InfoFinland; "Glass dishes (e.g. drinking glasses…)" in the Glass packages No list, Metsäsairila) |
| paper cup | "Disposable tableware made of cardboard" is listed under Carton packages (Metsäsairila sorting instructions), not paper |
| plastic bottle without a deposit | Plastic packages (Metsäsairila); "primarily to a plastic collection point" (Palpa) |
| book | "Books" under mixed waste (Metsäsairila household guide); "Books without covers" under paper; "NO: books" for paper (InfoFinland) |
| ceramic cup / bowl | "Porcelain, ceramics" under Glass and ceramics (ecopoint) and under mixed waste (Metsäsairila) |
| metal bowl, metal spoon | "Small metal items, such as pots, frying pans, cutlery" under Metal |
| plastic cup, bowl, spoon | No rule in the guides (mixed waste lists "plastic products such as toys, toothbrushes, freezer containers", not these) |
| carrot, apple core, banana/orange peel | "Fruit and vegetable peels", "Food scraps" under Biowaste |
| wooden spoon | "Small wooden items" under mixed waste |

After the three changes (template, guide names, removed choices), one final run on the 20 remaining questions:

| Correct | No bin | Not sure | Wrong |
|---|---|---|---|
| 13 | 3 | 4 | **0** |

- No bin: metal can without a deposit (line 1 "Metsäsairila"), cardboard disposable cup (line 1 "Cartons, e.g. milk and
  juice cartons"), ceramic bowl ("Porcelain or ceramics", copied from a list).
- Not sure: apple core, book, carrot, wooden spoon. The guides do cover them in general words ("fruit and vegetable peels",
  "food scraps", "books", "small wooden items"), so these are safe but unhelpful misses.
- Several correct answers are messy (heading lines or "Metsäsairila:" copied into the answer): to be cleaned in the app (brick 9).
- Caveat: the changes were chosen on these same questions; brick 10 tests real items end to end.

### Held-out questions (honest check, 6 Dec)
Settings: prompt v4, `MAX_DISTANCE` 0.70, chunk 500 + title, llama3.2:3b, top-4. Run once, keys fixed before the run.

| Set | Retrieval Hit@4 | Correct | Not sure / no bin | Wrong | Out of scope "not sure" |
|---|---|---|---|---|---|
| Tuning (16 + 5 out of scope) | 15/16 = 94% | 13 | 2 | 1 (pizza box) | 5/5 |
| **Held-out (8 + 2 out of scope)** | **5/8 = 62%** | **5 (62%)** | **2** | **1 (hair spray)** | **1/2** (blade "Metal" acceptable; tyres wrong) |

Per held-out question:

| Question | Retrieval | Answer | Verdict |
|---|---|---|---|
| dying plants | rank 2 | Biowaste | correct |
| coloured plastic wrapper | rank 2 | Plastic packages | correct |
| hair spray | miss | Plastic packages (made up) | **wrong** |
| old clothes | rank 1 | Mixed waste (smelly and dirty textiles) | correct |
| old cables | rank 1 | Electrical equipment | correct |
| phones | miss (key phrase in another chunk) | Electrical equipment | correct |
| shoes | miss | not sure | not sure |
| old pillows | rank 1 | Mixed waste … then "I'm not sure" | not sure |
| blade (out of scope) | – | Metal | correct (acceptable) |
| car tyres (out of scope) | – | copied hazardous-waste list | **wrong** |

What it shows:
- The tuning scores were optimistic, as expected: retrieval 94% -> 62%, correct answers 81% -> 62%. Both are below the
  80% targets of the testing plan.
- Wrong answers stay rare (1 of 8 in scope), and both wrong answers follow a retrieval miss or a near-miss: when the right
  chunk is not found, the small model sometimes guesses instead of saying not sure.
- Casual wording ("where do i dispose …") differs from the "Where do I put…" questions the prompt was tuned on.

### Evaluation summary (brick 10, 6 Dec)
From `notebooks/evaluate.ipynb` (`results/eval_2026-12-06_summary.csv`):

| Test | Result | Target | Met |
|---|---|---|---|
| Detection rate (24 detectable photos, conf 0.3) | 58% | >= 75% | no |
| Wrong labels (34 photos, conf 0.3) | 0 | as few as possible | yes |
| Retrieval Hit@4, tuning (16) | 94% | >= 80% | yes |
| Retrieval Hit@4, held-out (8) | 62% | >= 80% | no |
| Answers correct, tuning (16) | 81% (1 wrong) | >= 80% | yes |
| Answers correct, held-out (8) | 62% (1 wrong) | >= 80% | no |
| Out of scope "not sure", tuning / held-out | 5/5, 1/2 | all | yes / no |
| Bridge questions, wrong bin (20) | 0 | as few as possible | yes |
| End to end (real items) | not run yet | report honestly | - |

Detection per scenario (24 detectable photos): easy 100%, dim 100%, clutter 50%, held 50%, far 25%, odd pose 25%:
light is not the problem, distance and angle are.

