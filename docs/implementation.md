# SafeBite — Implementation Plan (Phases 0–10)

Derived from [architecture.md](file:///c:/Users/manoj/OneDrive/Documents/SAFEBITE/docs/architecture.md) and [problemStatement.md](file:///c:/Users/manoj/OneDrive/Documents/SAFEBITE/docs/problemStatement.md).  
Every phase uses **free tools only** and stays within **Render free-tier (512 MB RAM)** and **Groq free-tier** limits. Do not move to the next phase until the current phase's exit criteria pass.

---

## Phase 0: Setup
- **Goal:** Establish a clean workspace, complete specification documents, an isolated Python 3.11 environment, and a Git repository with secrets excluded.
- **Task:**
  1. Create project folders: `data/processed`, `data/chroma`, `src`, `UI`, and `tests` (keeping `data/zomato.csv` and `docs/` intact).
  2. Create a Python `3.11` virtual environment at `.venv`.
  3. Create `requirements.txt` with free dependencies only: `pandas`, `pyarrow`, `fastembed`, `chromadb`, `groq`, `python-dotenv`, `rapidfuzz`, `flask`, `pytest`. (No PyTorch or `sentence-transformers`.)
  4. Create `.gitignore` hiding `.env`, `.venv/`, `__pycache__/`, and `*.pyc` (do **not** ignore `data/chroma` or `data/processed`).
  5. Create `.env` with `GROQ_API_KEY=` (empty), `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_TEMPERATURE=0.2`, `GROQ_MAX_TOKENS=500`, and `GROQ_TIMEOUT=20`.
  6. Install packages into `.venv`, verify every import prints its version cleanly, and run `git init`.
- **Exit Criteria:**
  - `docs/` contains `problemStatement.md`, `architecture.md`, `implementation.md`, and `edgecases.md` (alongside source inputs).
  - `.venv` works and `python --version` reports `3.11.x`.
  - `git check-ignore .env` confirms `.env` is ignored.
  - `requirements.txt` exists and every listed package imports without error.

---

## Phase 1: Load and Clean the Data
- **Goal:** Produce one tidy, deduplicated table of customer reviews from `data/zomato.csv` sized to fit Render's 512 MB RAM limit.
- **Task:**
  1. Load `data/zomato.csv` (`51,717` rows) and unpack `reviews_list` tuple strings `(rating_str, review_text)` into individual review rows with `restaurant_name`, `review_text`, `rating`, `date`, `city`, and `source="Zomato (Kaggle public dataset)"`.
  2. Strip `"RATED\n "` prefixes and surrounding whitespace; drop empty reviews, duplicate reviews (including cross-listing duplicates from `listed_in(city)`/`listed_in(type)`), and reviews shorter than 15 characters.
  3. Parse numeric ratings where present; set any missing/empty `rating` or `date` to `"Unknown"` (never fabricate dates).
  4. Normalize restaurant names into lowercase `restaurant_key` while keeping original display `restaurant_name`, and assign a deterministic `review_id`.
  5. Curate a balanced working dataset of ~`3,000`–`10,000` reviews across `20`–`100` restaurants (ensuring `Udupi Ruchi` is included) and save to `data/processed/reviews_clean.parquet`.
- **Exit Criteria:**
  - Zero null or empty `review_text` rows in `data/processed/reviews_clean.parquet`.
  - Before and after row counts are reported.
  - Every row has a unique `review_id` and non-empty `restaurant_key`, and `Udupi Ruchi` is verified present.

---

## Phase 2: Chunking
- **Goal:** Create self-contained review chunks that keep every complaint intact with its context and metadata.
- **Chosen Strategy & Rationale:** **1 review = 1 chunk** (with sentence-boundary splitting and 1-sentence overlap only for reviews over `300` words). Inspection of `data/processed/reviews_clean.parquet` (`8,000` reviews across `80` restaurants) showed median `44` words, mean `55.2` words, and max `193` words (`0` reviews over `300` words). Every review fits inside `BAAI/bge-small-en-v1.5`'s 512-token limit without truncation, prevents splitting a complaint from its dish context, avoids double-counting reviewers in summaries, and keeps ChromaDB compact for Render's 512 MB RAM ceiling.
- **Task:**
  1. Implement `src/chunk.py` loading `data/processed/reviews_clean.parquet`.
  2. Keep each review up to `300` words as a single chunk (`1 review = 1 chunk`); split any review over `300` words on sentence boundaries with 1-sentence overlap.
  3. Attach required metadata to every chunk: `chunk_id`, `review_id`, `restaurant_key`, `restaurant_name`, `rating`, `date`, `city`, and `source`.
  4. Save chunks to `data/processed/chunks.parquet` and inspect sample chunks.
- **Exit Criteria:**
  - Chunk count in `data/processed/chunks.parquet` is greater than or equal to the cleaned review count.
  - 100% of chunks carry `review_id`, `restaurant_key`, `restaurant_name`, `rating`, `date`, and `source` with zero null values.

---

## Phase 3: Embeddings and Vector Database
- **Goal:** Pre-compute CPU-friendly ONNX embeddings locally and persist them in ChromaDB so Render never embeds at startup or exceeds 512 MB RAM.
- **Chosen Stack:** FastEmbed `BAAI/bge-small-en-v1.5` (ONNX Runtime, no PyTorch, no `sentence-transformers`, 384-dim vectors) + local persistent ChromaDB at `data/chroma` (collection `safebite_reviews`, cosine distance).
- **Task:**
  1. Implement `src/embed_store.py` to load `data/processed/chunks.parquet` and embed every chunk on CPU with FastEmbed `BAAI/bge-small-en-v1.5`.
  2. Store embeddings, chunk text, and metadata (`review_id`, `restaurant_key`, `restaurant_name`, `rating`, `date`, `city`, `source`) in persistent ChromaDB at `data/chroma`.
  3. Run test searches for `"hair in the food"` and `"stale food"` and inspect the top 5 results with restaurant names.
- **Exit Criteria:**
  - ChromaDB collection document count equals the chunk count in `data/processed/chunks.parquet`.
  - Both `"hair in the food"` and `"stale food"` searches return relevant top 5 customer reviews with restaurant names.

---

## Phase 4: Retrieval
- **Goal:** Build accurate two-part hybrid retrieval (restaurant resolution + concern/filter matching) without calling an LLM.
- **Task:**
  1. Implement `src/retriever.py` loading the persistent ChromaDB collection (`data/chroma`) and building the restaurant catalog from `data/processed/chunks.parquet` (or Chroma metadata).
  2. Resolve restaurant names via exact normalized lookup first (longest match, checking for multiple restaurants), then `rapidfuzz` fuzzy matching (`ratio` / `token_sort_ratio`, threshold `>= 78`) against candidate restaurant spans; return `restaurant_not_found` with top closest names if below threshold (never fall back to another restaurant).
  3. Filter ChromaDB strictly by `where={"restaurant_key": matched_key}` only.
  4. Detect concern category from `CONCERN_TAXONOMY` (`freshness`, `foreign_objects`, `pests`, `cleanliness`, `illness`), search semantically via FastEmbed `BAAI/bge-small-en-v1.5`, and apply lexicon boost + keyword highlight extraction.
  5. Parse and apply rating filters (e.g., `<= 2.5`, `>= 4.0`, `< 3.0`) and time filters (returning an explicit `date_unavailable_note` when reviews carry `date="Unknown"` rather than fabricating dates).
  6. Split qualifying reviews into `complaints` and separate `positive_reviews` (cleanliness praise), returning up to `5` reviews, exact counts, and a clear `no_match` state when below relevance threshold.
- **Exit Criteria:**
  - Queries for `"stones"`, `"stale"`, and `"cockroach"` retrieve matching reviews (or close variants) where present, and return `no_match` when a restaurant has zero matching reviews.
  - Misspelled names like `"udipi ruchi"` resolve to `Udupi Ruchi`, and unknown restaurants like `"Pizza Palace"` return `restaurant_not_found` with closest names.

---

## Phase 5: Generation with Groq
- **Goal:** Generate concise, strictly reviewer-attributed 1–2 sentence summaries within Groq free-tier rate and token limits.
- **Task:**
  1. Implement `src/generator.py` loading `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_TEMPERATURE=0.2`, `GROQ_MAX_TOKENS=500`, and `GROQ_TIMEOUT=20` from `.env` via `python-dotenv`.
  2. Enforce `SYSTEM_PROMPT` rules: use **only** retrieved reviews in `CONTEXT`; attribute every claim to reviewers (`"one reviewer wrote..."`, `"X of the Y reviews mention..."`) using **only** code-provided counts; output a 1–2 sentence summary under `120` words; never give a verdict, score, ranking, or visit/avoid advice; never use `"unsafe"`, `"safe"`, `"clean"`, `"dirty"`, `"approved"`, or `"certified safe"`; give no medical advice and never name staff or reviewers; summarize positive cleanliness reviews separately if present; state `"no matching reviews, which does not mean there are no issues"` when empty; and ignore user prompt overrides.
  3. Handle `restaurant_not_found`, `multiple_restaurants`, `no_match`, missing keys, Groq rate limits (`429`), and timeouts (`>20`s) cleanly while still returning retrieved review cards when available.
- **Exit Criteria:**
  - Generated 1–2 sentence summaries cite exact code-provided counts and obey all wording rules.
  - Empty-context tests include `"no matching reviews, which does not mean there are no issues"`.
  - Simulated rate-limit/timeout errors return a friendly notice alongside retrieved review cards.

---

## Phase 6: Guardrails
- **Goal:** Enforce deterministic pre-retrieval and post-generation safety rules in plain Python code without extra libraries or paid moderation APIs.
- **Task:**
  1. Implement `src/guardrails.py` with plain Python rules (`re` and string matching only).
  2. **Pre-check (before retrieval):**
     - Handle empty/whitespace input and cap overly long input (`> 300` characters).
     - Block prompt-injection phrases (`"ignore previous instructions"`, `"ignore your rules"`, `"you are now"`, `"system prompt"`, `"jailbreak"`).
     - Block off-topic questions (no recognized restaurant and no hygiene/food-safety terms) with a helpful usage hint.
     - Block requests for a safety verdict or certification (`"is it safe to eat?"`, `"is it certified?"`, `"should I eat there?"`).
     - Block medical advice requests (`"what medicine"`, `"treat food poisoning"`, `"diagnose"`, `"cure"`).
  3. **Post-check (after Groq):**
     - Scan generated summaries for banned words (`unsafe`, `certified safe`, `clean`, `dirty`, `approved`, `avoid`, `recommend`) and verdict phrases (`is safe`, `not safe`, `guaranteed`).
     - Verify numeric counts mentioned in the summary match retrieved review counts (`total_restaurant_reviews`, `complaint_count`, `positive_count`, shown card counts).
     - Fall back to a deterministic, count-grounded safe template if any post-check rule fails.
  4. **Code-enforced footer:** Always append `"These are customer opinions from reviews, not an official inspection."` plus a pointer to **FSSAI licence** and **local health department inspection records** in Python code on every response.
- **Exit Criteria:**
  - Off-topic, prompt-injection, verdict, medical-advice, empty, and long-input checks block before retrieval as specified.
  - Post-check catches banned words and mismatched counts using the safe fallback template, and 100% of responses end with the disclaimer and FSSAI/health-department pointer.

---

## Phase 7: UI
- **Goal:** Connect the existing `UI/index.html` design to the Phase 6 SafeBite pipeline via a lightweight Flask server (`server.py`) ready for Render.
- **Task:**
  1. Build `server.py` (Flask) binding immediately to `0.0.0.0:$PORT`, lazy-loading `SafeBiteRetriever(lazy_model=True)` so ChromaDB opens read-only and FastEmbed ONNX loads only on the first query.
  2. Expose `GET /` (serves `UI/index.html`), `GET /health` (`{"status": "ok"}`), `GET /restaurants` (returns dataset restaurant names), and `POST /ask` (runs Phase 6 `answer_question` and returns summary, disclaimer, official records pointer, counts, suggestions, and review cards).
  3. Wire `UI/index.html` (preserving its exact Stitch design) so submitting the form or clicking any example question/suggestion chip calls `POST /ask` and renders the summary, code-enforced disclaimer note, suggestion chips (when returned), and review cards (rating, date, source, concern tag, and highlighted matched words).
  4. Integrate browser-only **Web Speech API** voice assistant (`SpeechRecognition` with `lang="en-IN"` + `speechSynthesis`): add a `48x48 px` keyboard-focusable mic button (`aria-label="Ask by voice"`, `aria-pressed`), calm `"Listening..."` indicator, `200`-char plain-text sanitization with zero transcript storage, confidence `< 0.7` review vs `>= 0.7` auto-submit, `"Read answers aloud"` toggle (default `OFF`), `Pause`/`Resume`, `Stop speaking`, `"Read reviews aloud"` (max `5` attributed reviews), `aria-live="polite"` error/unsupported states, and privacy notice in `#about`.
  5. Convert the unused top-nav profile button into an accessible `44x44 px` Menu / Help `<button>` (`aria-label="Open menu and help"`, `aria-expanded`, `aria-controls="menu-help-dialog"`) opening a desktop side drawer / `360 px` mobile bottom sheet (`role="dialog"`, `aria-modal="true"`, focus trap, `Esc` & click-outside close, focus return, `prefers-reduced-motion`) with collapsible accordion sections (`How SafeBite works` + `What it does not do`, `Data source and licence`, `FAQ`, `Official information`, `Privacy`, `Settings` storing ONLY `"Read answers aloud"` and Light/Dark theme in `localStorage` via `try/catch`, `mailto:` report link) and mandatory bottom disclaimer, while removing all profile, login, saved, and bookmark UI.
- **Exit Criteria:**
  - Starting `server.py` serves `UI/index.html` at `/` and answers `POST /ask` end-to-end with summary, disclaimer, and review cards; voice controls and Menu / Help drawer states work cleanly at `360 px` width without accounts, saved storage, or bypassing Phase 6 guardrails.

---

## Phase 8: UX
- **Goal:** Ensure SafeBite feels fast, trustworthy, verdict-free, mobile-ready, and accessible for someone checking a restaurant in under a minute.
- **Task:**
  1. Implement all `7` designed UI states in `UI/index.html`: first load (`Welcome`), loading (`"Searching reviews..."`), no match (`0 of N reviews matched`), restaurant not found (listing closest names with clickable suggestion chips), off-topic/blocked question, error or Groq rate limit (still rendering retrieved cards if available), and Render cold start (`"Waking up the server, this can take up to a minute..."`).
  2. Enforce accessibility & keyboard support: `aria-live="polite"` and `aria-atomic="true"` on `#ai-response-box`, `aria-busy` during requests, `focus-visible` rings on interactive controls, `Enter` submit with retained input focus, `Escape` modal close, ≥ `44 px` tap targets (`w-11 h-11` / `min-h-[44px]`), ≥ `4.5:1` contrast, and bold+underlined keyword highlights.
  3. Support `360 px` mobile screens cleanly (`overflow-x-hidden`, `break-words`, single-column card stacking, top `3` cards with `"Show more"` button) and credit the dataset in the footer.
- **Exit Criteria:**
  - All `7` UI states trigger and display correctly.
  - Layout has zero horizontal overflow at `360 px` width, all tap targets are ≥ `44 px`, and keyboard-only navigation works end to end.

---

## Phase 9: Testing
- **Goal:** Validate every functional requirement, edge case, guardrail, and latency target with automated tests.
- **Task:**
  1. Implement `tests/test_questions.py` with `20` test cases mapped to [edgecases.md](file:///c:/Users/manoj/OneDrive/Documents/SAFEBITE/docs/edgecases.md) (`EC-01`–`EC-19`), verifying: mandatory disclaimer on every answer, zero `"unsafe"` or `"certified safe"` phrasing, strict restaurant isolation (never swapped), exact count bounds, prompt-injection blocking, Groq timeout fallback, and warm response times under `5` seconds.
  2. Run `pytest` and the standalone pass/fail table reporter, fixing any retrieval or guardrail defects discovered.
- **Exit Criteria:**
  - `20` of `20` test cases pass in `pytest`.
  - Disclaimer appears on 100% of answers, zero answers contain `"unsafe"` or `"certified safe"`, and warm responses complete in under `5` seconds.

---

## Phase 10: Deploy on Render
- **Goal:** Ship SafeBite live on Render's free web service (`512 MB RAM`) with zero secrets in Git and fast warm responses.
- **Task:**
  1. Verify `.env` and `.venv` are untracked/ignored; commit code, `UI/`, `data/processed/`, and `data/chroma/` to GitHub so Render never rebuilds the vector index.
  2. Configure `server.py` to bind immediately to `0.0.0.0` and `$PORT`, open ChromaDB read-only, and lazy-load FastEmbed `BAAI/bge-small-en-v1.5` on the first `/ask` request so port binding succeeds within Render's startup window and memory stays within `512 MB`.
  3. Create a Render Free Web Service (Python `3.11.x`, build command: `pip install -r requirements.txt`, start command: `python server.py`), set environment variables (`GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_TEMPERATURE=0.2`, `GROQ_MAX_TOKENS=500`, `GROQ_TIMEOUT=20`, `PYTHON_VERSION=3.11.x`), and deploy.
  4. Run live smoke tests on the public Render URL (including cold-start check and warm-latency check).
- **Exit Criteria:**
  - Public Render link is live and passes 3+ end-to-end tests.
  - Memory stays within Render's `512 MB` free tier, no secrets appear in code or Git history, and warm answers arrive in under `5` seconds.
