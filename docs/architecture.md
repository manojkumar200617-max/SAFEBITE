# SafeBite — System Architecture

Derived from [problemStatement.md](file:///c:/Users/manoj/OneDrive/Documents/SAFEBITE/docs/problemStatement.md).  
SafeBite splits processing into **Offline Ingestion** (local data preparation) and **Online Retrieval & Generation** (lightweight serving on Render free tier within 512 MB RAM).

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion Local"]
        A["data/zomato.csv<br/>51,717 rows"] --> B["Load and Clean<br/>Unpack tuples and deduplicate"]
        B --> C["data/processed/reviews_clean.parquet<br/>3,000 to 10,000 reviews"]
        C --> D["Chunking<br/>1 review equals 1 chunk"]
        D --> E["data/processed/chunks.parquet<br/>With metadata"]
        E --> F["FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
        F --> G["Persistent ChromaDB<br/>data/chroma"]
    end

    subgraph Online["Online Retrieval and Generation Render Free 512 MB"]
        U["User Browser<br/>UI/index.html"] -->|"Question via POST /ask"| S["Python Web Server<br/>0.0.0.0 and PORT"]
        S --> G1["Pre-Check Guardrails<br/>Length, injection, off-topic, verdict"]
        G1 --> R["Hybrid Retriever<br/>Name match, filters, vector, lexicon"]
        G -.->|"Read-only query by restaurant_key"| R
        R --> L["Groq Free Tier<br/>openai/gpt-oss-20b"]
        L --> G2["Post-Check Guardrails<br/>Verdict block, count check, disclaimer"]
        G2 -->|"JSON summary and up to 5 cards"| U
    end
```

---

## 2. Offline Ingestion Pipeline

Runs locally during Phases 1–3. Because `data/zomato.csv` contains `51,717` rows (`8,792` unique restaurant names and `1,320,051` raw tuples), offline ingestion unpacks, cleans, deduplicates, and curates ~`3,000`–`10,000` reviews across `20`–`100` restaurants (always including `Udupi Ruchi`). The resulting `data/processed/` and `data/chroma/` files are committed to Git so the deployed app never rebuilds embeddings at runtime.

```mermaid
flowchart TD
    D0["Raw Dataset<br/>data/zomato.csv"] --> D1["Unpack reviews_list tuples<br/>Extract rating and review_text"]
    D1 --> D2["Clean and Normalize<br/>Strip RATED prefix, drop under 15 chars, deduplicate"]
    D2 --> D3["Normalize Restaurant and Missing Fields<br/>lowercase restaurant_key, missing date or rating as Unknown"]
    D3 --> D4["Save Cleaned Reviews<br/>data/processed/reviews_clean.parquet"]
    D4 --> D5["Chunk Reviews<br/>Up to 300 words intact, split long reviews with overlap"]
    D5 --> D6["Attach Chunk Metadata<br/>review_id, restaurant_key, restaurant_name, rating, date, source"]
    D6 --> D7["Save Chunks<br/>data/processed/chunks.parquet"]
    D7 --> D8["Compute CPU Embeddings<br/>FastEmbed BAAI/bge-small-en-v1.5 ONNX"]
    D8 --> D9["Persist Vector Store<br/>ChromaDB at data/chroma"]
```

### Offline Component Notes
- **Data Cleaning (`Phase 1`):** Strips `"RATED\n "` prefixes, drops empty or under-15-character reviews, deduplicates across Zomato's repeated `listed_in(city)` / `listed_in(type)` rows, maps missing `rating` or `date` to `"Unknown"`, and keeps a deterministic `review_id` plus `restaurant_key`.
- **Chunking (`Phase 2`):** Keeps 1 review = 1 chunk for reviews up to 300 words so complaints stay intact with their context; splits reviews over 300 words by sentence boundaries with small overlap.
- **Embeddings & Vector DB (`Phase 3`):** Uses FastEmbed `BAAI/bge-small-en-v1.5` (ONNX Runtime, no PyTorch, no `sentence-transformers`) and persists vectors + metadata in ChromaDB at `data/chroma`.

---

## 3. Online Retrieval & Generation Pipeline

Runs inside the Python web server bound immediately to `0.0.0.0:$PORT`. FastEmbed is lazy-loaded on the first query (never at boot) to keep startup fast and memory within Render's 512 MB limit.

```mermaid
flowchart TD
    Q["User Question"] --> P1["Pre-Check Guardrails"]
    P1 -->|"Empty or over length limit"| E1["Return friendly prompt or length message"]
    P1 -->|"Prompt injection detected"| E2["Return polite refusal and disclaimer"]
    P1 -->|"Off-topic question"| E3["Decline with usage hint and disclaimer"]
    P1 -->|"Hygiene or Verdict Question"| N1["Resolve Restaurant Name<br/>Exact match then rapidfuzz"]

    N1 -->|"Multiple restaurants"| M1["Ask user to pick one restaurant"]
    N1 -->|"Not in dataset"| M2["Return restaurant_not_found with closest names"]
    N1 -->|"Matched restaurant_key"| F1["Parse Optional Filters<br/>Concern type, time period, rating"]

    F1 --> H1["Hybrid Retrieval in ChromaDB<br/>Filter by restaurant_key plus semantic search"]
    H1 --> H2["Lexicon Boost and Concern Tagging<br/>freshness, foreign objects, pests, cleanliness, illness"]
    H2 -->|"Best score below threshold"| NM["Flag no_match<br/>Suggest widening filter and add disclaimer"]
    H2 -->|"Up to 5 matching reviews"| LLM["Groq Free Tier Call<br/>openai/gpt-oss-20b, temp 0.2, max 500"]

    LLM -->|"Rate limit or timeout"| FB["Friendly error plus retrieved review cards"]
    LLM -->|"Generated summary"| P2["Post-Check Guardrails<br/>Block verdict words, verify counts, separate positive reviews"]
    P2 --> OUT["Append Disclaimer in Code<br/>Return JSON summary, cards, highlights, and source credit"]
```

### Online Component Responsibilities
1. **Pre-Check Guardrails (`Phase 6`):**
   - Rejects or trims empty / overly long input.
   - Blocks prompt-injection patterns (`"ignore your rules"`, `"you are now"`, `"system prompt"`).
   - Declines off-topic questions (no restaurant and no hygiene/food-safety context) with example prompts.
   - Detects verdict questions (`"is it safe?"`, `"is it certified?"`) and prepares official FSSAI / health-department pointers alongside customer review retrieval.
2. **Restaurant Resolution & Filters (`Phase 4`):**
   - Resolves restaurant name via exact match then `rapidfuzz` fuzzy matching against the dataset catalog; returns `restaurant_not_found` with closest names when unmatched (never guesses another restaurant).
   - Extracts optional filters for concern category (`freshness`, `foreign_objects`, `pests`, `cleanliness`, `illness`), time period, and rating.
3. **Hybrid Retrieval (`Phase 4`):**
   - Filters ChromaDB strictly by `restaurant_key` metadata, runs FastEmbed semantic search, and boosts exact complaint terms (`stale`, `stones`, `cockroach`, `hair`, `dirty`, `food poisoning`) via `CONCERN_LEXICON`.
   - Returns up to 5 supporting reviews (plus any positive cleanliness reviews separated for display), or `no_match` with a suggestion to widen the time period or concern type.
4. **Generation (`Phase 5`):**
   - Prompts Groq (`openai/gpt-oss-20b`, `temperature=0.2`, `max_tokens=500`, `timeout=20`s) using **only** the retrieved reviews and exact count $N$.
   - On rate limit or timeout, returns a friendly notice while still displaying the retrieved review cards.
5. **Post-Check & UI Payload (`Phases 6–8`):**
   - Rejects/rewrites any output containing forbidden verdict words (`"unsafe"`, `"certified safe"`, `"clean"`, `"dirty"`, `"approved"`, `"avoid"`), verifies cited counts ≤ $N$, and unconditionally appends `"These are customer opinions from reviews, not an official inspection."` in code.
   - Returns calm, verdict-free JSON for `UI/index.html` with summary first, review cards second (rating, date, concern tag, highlighted matched words, source), and footer data credit.
