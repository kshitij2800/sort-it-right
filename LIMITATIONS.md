# Limitations

Known limitations of Sort It Right, found while building and testing it. Each entry says what the limitation is,
the evidence, what it means for a user, and what is done about it (now or as future work).
Details of every experiment are in [notes.md](notes.md); raw results are in [results/](results/).

Last updated: 6 Dec 2026 (after bricks 1-10 and 12: detection, sources, chunking, retrieval, answers, bridge, app,
evaluation). The evaluation summary is in [notebooks/evaluate.ipynb](notebooks/evaluate.ipynb).

---

## 1. Object detection (YOLO26n)

### 1.1 Detection rate is below the target
- **What:** On 24 own photos of detectable items (bottle, glass, carrot, spoon; 6 scenarios each), YOLO26n found
  the right item in **14/24 = 58%** at the chosen threshold of 0.3. The target in the project plan was 75%.
  No threshold reached 75%: even at 0.1 the result is 58%.
- **Evidence:** `results/threshold_summary_2026-11-26.csv`, notes.md (Experiments).
- **Impact:** About 4 in 10 scans of a supported item end with "not sure, pick the item" instead of an automatic answer.
- **Handled by:** manual item pick and the typed Ask tab, so the user still gets an answer.
- **Future work:** a bigger model (`yolo26s`), fine-tuning on own photos, or YOLOE-26 open-vocabulary detection.

### 1.2 Far, hand-held and tilted items are often missed completely
- **What:** 10 of the 24 photos were never detected at any threshold (no waste class even at confidence 0.05):
  all far shots except the bottle (glass, carrot, spoon), held or odd-pose shots (bottle held, glass held, glass on its side,
  spoon on its side) and two light-clutter shots (carrot, spoon).
- **Impact:** Lowering the threshold cannot fix these; it is a limit of the smallest ("nano") model on small, tilted
  or partly covered objects. Even easy shots scored low (bottle 0.31, glass 0.48).
- **Handled by:** demo instruction: hold the item close to the camera, upright, against a plain background.

### 1.3 Wrong labels are possible
- **What:** A bottle lying on its side was labelled **banana** (confidence 0.28). The 0.3 threshold removes this case,
  but a confident wrong label on another object cannot be ruled out with 34 photos.
- **Impact:** A wrong label is the worst error: the app would confidently show the wrong bin.
- **Handled by:** threshold chosen to give 0 wrong labels on the test set; the detected label is shown to the user,
  who can correct it.

### 1.4 Many waste items are not YOLO classes at all
- **What:** YOLO26n is trained on the 80 COCO classes. There is no class for **can, carton, paper, cardboard box,
  plastic bag, battery or jar**. The app's filter keeps 10 classes that can be household waste
  (bottle, cup, wine glass, bowl, banana, apple, orange, book, carrot, spoon).
- **Evidence:** the energy drink can was detected as "bottle" in 2/6 photos and as nothing in 4/6.
- **Impact:** These items cannot be recognised by the camera.
- **Handled by:** manual item pick and the Ask tab. In the test, a can counts as correct if the result is "none"
  (manual pick follows) or "bottle" (the material question offers "metal can"), because the app recovers in both cases.
  This means can photos never count as "missed"; the 58% above is measured without cans for that reason.

### 1.5 The camera cannot tell the material or the deposit
- **What:** COCO has one `bottle` and one `cup` class for every material. The bin depends on material
  (plastic, glass, metal) and on whether the package has a deposit (pantti), which YOLO cannot see.
- **Handled by:** the app asks the user for the material with buttons when an item can be more than one material.

---

## 2. Detection test set

### 2.1 Small and from one setting
- **What:** 34 photos: 5 items × 6 scenarios + 4 photos with no item. One example object per item, one home,
  one camera, one person, taken on one day.
- **Impact:** The 58% is a rough estimate. Different objects (a PET bottle with a label, a different can),
  lighting or backgrounds can give different results.

### 2.2 The "no item" photos are easy
- **What:** The 4 "none" photos are a curtain, a texture close-up, an empty hand and a blank wall. None of them
  contains an object that looks like waste (e.g. a TV remote on a cluttered desk).
- **Impact:** 0 false alarms in this set says little about false alarms in real, cluttered scenes.

### 2.3 Test items were partly chosen for availability
- **What:** Banana and a paper coffee cup from the original plan were replaced (items not available);
  an egg carton was replaced by a metal spoon because cartons have no COCO class.
- **Impact:** Paper and carton items are not covered by the detection test.

---

## 3. Knowledge sources (RAG documents)

### 3.1 Only valid for Mikkeli
- **What:** Sorting rules differ between Finnish municipalities. Example: in Mikkeli a drinking glass goes to
  **glass and ceramics** (eco-point), while some other regions put it in mixed waste. The main sources are
  Metsäsairila (Mikkeli's waste company); Rinki, Palpa and InfoFinland are national.
- **Impact:** Answers can be wrong for users outside the Mikkeli region.

### 3.2 Small document set, English only
- **What:** 13 English pages (Metsäsairila guide + 9 pages, Rinki metal packaging, Palpa FAQ, InfoFinland).
  Finnish-only pages and the Metsäsairila A–Ö search tool are not included. Hazardous waste, electronics, batteries
  and textiles have no dedicated page in the set (only short mentions in the household guide).
- **Impact:** Questions about items not in these pages should get "I'm not sure – check the guide".

### 3.3 Snapshot of the rules, possibly outdated
- **What:** Pages were downloaded on 26 Nov 2026. Some show old dates in the footer (Metsäsairila © 2020,
  Palpa FAQ © 2014–2015), so parts may not be up to date, and English pages may lag behind the Finnish ones.
- **Impact:** If a rule changes, the app keeps answering with the old rule until the sources are downloaded again.

### 3.4 Deposit rule for cans comes from national sources
- **What:** Metsäsairila's pages only say that **non-deposit** cans go to metal. The rule "return deposit cans to
  the shop's reverse vending machine" comes from Rinki and Palpa.
- **Impact:** The answer for the most common recycled item relies on retrieving the right national page.

### 3.5 Copyright: documents are not in the repository
- **What:** All sites say "© … All rights reserved", so the repository stores only the links (`data/sources.csv`).
  The documents and the chunks made from them are downloaded and rebuilt locally
  (`src/download_sources.py`, `src/ingest.py`).
- **Impact:** Setting up the project needs internet once. If a page is moved or removed, it can no longer be downloaded.

---

## 4. Text extraction and chunking

### 4.1 Extraction depends on each website's layout
- **What:** The main text is cut out of each page with a CSS selector per site (`CONTENT_SELECTORS` in `ingest.py`).
- **Impact:** If a site changes its HTML, extraction can silently return little or no text (or menus again).
  The output must be checked after every new download.

### 4.2 Chunks can lose their context
- **What:** Chunks from the middle of the long Metsäsairila "Sorting instructions" page can list items
  ("Yes: Food cans") without the bin heading ("Metal") that came before them.
- **Impact:** Retrieval may find a chunk that does not say which bin it is about. The page title in the embedding (brick 6)
  helps the search, but the model still only sees the chunk text: the pizza box is answered "Paper bags" (wrong) because
  "pizza boxes" sits in a chunk whose "Carton packages" heading is in the previous chunk.
- **Tried:** splitting pages at their headings and putting the heading on every chunk (`SPLIT_SECTIONS`). It fixed the
  pizza box but lowered retrieval (15 -> 13/16) and correct answers (15 -> 12) and made coffee grounds wrong, so it is off.
- **Future work:** give the model the neighbouring chunk as well, or a chunking that follows the page structure tested on
  more questions than the 18 used here.

### 4.3 Smaller index than planned
- **What:** 61 chunks instead of the planned 100–400, because the 13 pages contain only about 22,000 characters of text.
  Some chunks are short tails (110–214 characters) that mostly repeat the previous chunk; the Palpa text keeps
  line breaks in the middle of sentences.
- **Impact:** Small effect expected; noted for the chunk-size experiment.

### 4.4 Part of some chunks is invisible to the search
- **What:** The embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) reads at most 128 tokens. 16 of the 61 chunks
  are longer (129–145 tokens), so their last few words are not part of the embedding.
- **Impact:** The 100-character overlap usually repeats a chunk's end at the start of the next chunk, but not always.
  It happened in the retrieval test: "HAZARDOUS WASTE: Paint…" sits at the end of the longest PDF chunk (145 tokens),
  so the question "Where do I take leftover paint?" found no relevant chunk. The full text is still stored and shown.
- **Possible fix:** smaller chunks (tested in the chunk-size experiment) or a model with a longer input limit.

## 4b. Retrieval (finding the right chunks)

### 4b.1 Retrieval score is tuned on its own test questions
- **What:** With 500-character chunks and the page title added to each chunk's embedding, a chunk containing the answer
  was in the top 4 for **15/16 test questions (94%)** (75% before the title was added). This setting was the best of 6
  tried **on the same 16 questions**, so the score is optimistic.
- **Evidence:** `results/retrieval_2026-12-05_chunk*.csv`, notes.md (Experiments).
- **Handled by:** a held-out check with new questions that were not used to choose the setting (6 Dec): **5/8 = 62%**,
  below the 80% target (see 4c.5).

### 4b.2 Common words outweigh the specific item
- **What:** Without page titles, "drinking glass" and "plastic shampoo bottle" retrieved Palpa's deposit bottle chunks:
  the words "glass" and "bottle" dominated. Titles fixed these two, but "energy drink can with a deposit" still pulls
  towards electrical-equipment chunks ("energy-saving" lamps), so the deposit rule for cans is not found for that wording.
- **Impact:** Items whose name contains a common packaging word can get the rules for a different bin.

### 4b.3 Rules split across two chunks
- **What:** InfoFinland's "YES: glass containers (bottles and jars)" is split across two chunks, so neither has the
  whole rule (jam jar question missed).

### 4b.4 Small test set written after reading the chunks
- **What:** 16 tuning questions, each worth about 6%, written after reading the chunks, which may make their wording
  closer to the guides than real users' questions. The 8 held-out questions were written without reading the guides,
  but 8 questions are still too few for a precise score (one question = 12.5%).

## 4c. Answer generation (llama3.2:3b)

### 4c.1 Out-of-scope questions are handled well
- **What:** 5/5 questions the guides don't cover (bus engine, chair, health centre opening hours, cleaning a computer,
  a car) got "I'm not sure – check the guide." On 2 held-out out-of-scope questions only 1 did: "car tyres" got a copied
  hazardous-waste list (see 4c.5), so this is less reliable than the first 5 suggest.

### 4c.2 Answer quality depends on the prompt and is tuned on the test questions
- **What:** Correct bin for 9/18 in-scope questions with the first prompt, 14/18 with v2 and **15/18 (83%) with v3**.
  All three versions were compared on the same questions, so 83% is optimistic until checked on new questions.
- **Impact:** Some correct answers are messy: a second line pasted from a "No:" list can contradict the bin
  (broken mirror, plastic wrapper), and "Metsäsairila:" sometimes appears in front of the bin name.
- **How it is handled:** the app cleans the answer before showing it (`rag.clean_answer()`: removes "[n]", site names,
  copied "No" labels and "NO:" lists). It only removes text, it cannot add a missing bin, so "no bin" answers stay
  unhelpful. The test results are measured on the raw answers.

### 4c.2b Trade-off between answering and being careful
- **What:** Prompts v2 and v3 made the model answer more often ("not sure" on in-scope questions went 4 -> 1 -> 0), and v3
  answered a question it could not support (can bought in Germany). Prompt v4 adds caution rules; it has 1 wrong answer
  out of 18 (v3: 2) without losing correct ones.
- **Impact:** A small model's caution depends on the prompt wording; it is not guaranteed. A distance threshold in the
  code was added as a safety net that does not depend on the model (4c.4).

### 4c.3 Confident wrong answer for the deposit can (fixed by prompt v2)
- **What:** "Energy drink can with a deposit" was answered "Return to a metal collection point". The deposit rule
  (return to the shop's reverse vending machine) was not among the retrieved excerpts, and the model filled the gap.
- **Impact:** With prompt v2/v3 the answer became "Return to a reverse vending machine" (correct), but its reason still
  quotes the sentence about non-deposit cans, so it is partly luck. A small local model does not reliably say "not sure"
  when the excerpts are only partly relevant.

### 4c.4 The safety-net threshold rests on a thin margin
- **What:** The app says "not sure" without asking the model when the best chunk is further than 0.70 (cosine distance)
  from the question. On the test questions the furthest in-scope question was at 0.672 and the nearest out-of-scope
  question at 0.596 (bus engine), so the two groups overlap and the margin above the in-scope questions is small.
- **Impact:** New questions worded differently could be blocked ("not sure" although the guide has the answer),
  and out-of-scope questions close to waste topics (bus engine) still depend on the model saying "not sure".
- **Seen in the app (6 Dec):** "where do I throw a carrot" was blocked (0.743) and "where do I throw a carrort" (typo, 0.711).
  Casual wording ("throw") and typos move a question further from the guide text.

---

## 5. Hardware and setup

### 5.1 Runs on one laptop, offline
- **What:** Developed and demonstrated on an Apple M2 with 8 GB RAM. YOLO and embeddings use the Apple GPU (`mps`)
  with a CPU fallback; the language model runs locally with Ollama (a small 3B model).
- **Impact:** A small local model may give weaker answers than a large cloud model; speed on other machines is untested.

### 5.2 Offline use needs the model downloaded once
- **What:** The embedding model (~470 MB) is downloaded from Hugging Face on the first run. Afterwards it loads from
  the local cache, but only skips the internet check when `HF_HUB_OFFLINE=1` is set.
- **Impact:** A fresh machine needs internet once; without the setting, an offline start can be slower and print warnings.

### 5.3 Project must not live in an iCloud-synced folder
- **What:** When the project was in `~/Documents`, macOS offloaded parts of the virtual environment to iCloud
  and imports hung forever.
- **Handled by:** the project was moved to `~/Developer`. Anyone running it on a Mac should avoid iCloud-synced folders.

### 4c.5 Held-out scores are lower than the tuning scores
- **What:** On 8 new questions written by the student (6 Dec), retrieval found the right chunk for 5/8 (62%, tuning 94%)
  and the answer named the right bin for 5/8 (62%, tuning 81%); 1 wrong answer (hair spray -> "Plastic packages", with a
  made-up listing). Of 2 new out-of-scope questions, car tyres got a copied hazardous-waste list instead of "not sure".
- **Impact:** The honest accuracy is about 60%, below the 80% target. Wrong answers are still rare but happen when the
  right chunk is not retrieved: the model's caution rule does not always hold.
- **Why not fixed:** changing settings after seeing these answers would make them tuning questions too. Possible future
  work: a larger embedding model or more chunks per question for retrieval, a stronger model (e.g. qwen2.5:3b) for
  following the "not sure" rule, and a larger test set.

## 4d. Bridge from detection to question

### 4d.1 The answer depends on the exact wording of the question
- **What:** "How do I sort a drinking glass?" was answered "Glass packages" (wrong), "Where do I put a drinking glass?"
  "Glass and ceramics" (correct). With "How do I sort" the bridge's questions got 6 wrong answers, with "Where do I put" 4.
- **Impact:** Typed questions in the Ask tab can be worded in any way, so their answers are less reliable than the
  bridge's fixed questions. The prompt was tuned mostly on "Where do I put" questions.
- **How it is handled:** the bridge uses the template with fewer wrong answers and the guides' own item names.

### 4d.2 Only a few materials can be chosen
- **What:** Plastic cup, plastic bowl and plastic spoon were removed from the choices, because the guides don't cover them and
  the model made up answers. Cup, bowl and spoon now only offer materials the guides cover.
- **Impact:** A user with a plastic cup has to type the question; the answer may then be "not sure".

### 4d.3 Some common items get "not sure"
- **What:** Apple core, carrot, book and wooden spoon are answered "not sure", although the guides cover them in general words
  ("food scraps", "fruit and vegetable peels", "books", "small wooden items").
- **Impact:** Safe (no wrong bin) but unhelpful. A possible fix is naming them as the guides do (e.g. "carrot" ->
  "vegetable peels"), which was not done to avoid tuning further on the same questions.

---

## 4e. The app

### 4e.1 Cleaning the answer can't add a missing bin
- **What:** `rag.clean_answer()` removes copied text ("[1]", "Metsäsairila:", "No" labels, "NO:" lists) before the answer
  is shown. It only removes text, so an answer that never named a bin (3 of 20 bridge questions) starts with its reason.
- **Impact:** some answer cards have a sentence instead of a bin as the heading.

### 4e.2 Mixed answers are shown as they are
- **What:** the model sometimes names a bin and then adds "I'm not sure" (held-out "old pillows": "Mixed waste / Pillows,
  pet beds / I'm not sure").
- **Impact:** the card shows a bin and a not-sure line together; the user has to check the source.

### 4e.3 Runs on one computer
- **What:** the app runs on `localhost` on the laptop that has the models; the camera is the laptop's webcam.
- **Impact:** not usable on a phone or by several people at once. Fine for the showcase; a real service would need a
  server.

### 4e.4 Usability not yet tested with other people
- **What:** the brick 9 goal "a classmate can use it without help" has not been tested yet.

---

## Still to be tested

- End to end with real items on the camera (`data/test/end_to_end.csv`, then re-run `notebooks/evaluate.ipynb`).
- A classmate using the app without help (brick 9).
