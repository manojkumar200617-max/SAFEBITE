"""Phase 4: Full-dataset hybrid retrieval with safe restaurant resolution and negation filtering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
from fastembed import TextEmbedding
from rapidfuzz import fuzz, process

from src.embed_store import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL_NAME
from src.ingest import make_restaurant_key

RESTAURANTS_PARQUET_PATH = Path("data/processed/restaurants.parquet")
FUZZY_THRESHOLD = 78.0
LEXICON_BOOST = 0.22
GENERAL_MIN_SCORE = 0.62
SPECIFIC_MIN_SCORE = 0.78
MAX_RETURNED_REVIEWS = 5

CONCERN_TAXONOMY: dict[str, list[str]] = {
    "freshness": [
        "stale",
        "spoiled",
        "rotten",
        "old food",
        "reheated",
        "undercooked",
        "cold food",
        "sour",
        "bad smell",
        "foul smell",
        "expired",
        "rancid",
    ],
    "foreign_objects": [
        "stone",
        "stones",
        "pebble",
        "pebbles",
        "hair",
        "hairs",
        "plastic",
        "insect",
        "insects",
        "glass",
        "thread",
        "metal",
        "worm",
        "worms",
        "unwanted object",
        "unwanted objects",
    ],
    "pests": [
        "cockroach",
        "cockroaches",
        "rat",
        "rats",
        "rodent",
        "rodents",
        "mouse",
        "mice",
        "flies",
        "fly",
        "ants",
        "ant",
        "pest",
        "pests",
        "bug",
        "bugs",
    ],
    "cleanliness": [
        "dirty",
        "dirty table",
        "dirty tables",
        "dirty kitchen",
        "unclean plates",
        "sticky",
        "washroom",
        "restroom",
        "toilet",
        "unclean",
        "unhygienic",
        "poor sanitation",
        "filthy",
        "plates",
        "utensils",
        "kitchen",
        "oily",
        "poor packing",
    ],
    "illness": [
        "food poisoning",
        "poisoning",
        "stomach upset",
        "upset stomach",
        "stomach ache",
        "stomach pain",
        "vomiting",
        "vomit",
        "diarrhea",
        "diarrhoea",
        "nausea",
        "fell sick",
        "sick",
    ],
}

CLEANLINESS_QUERY_TRIGGERS = {
    "dirty",
    "sticky",
    "washroom",
    "restroom",
    "toilet",
    "unclean",
    "unhygienic",
    "filthy",
    "plates",
    "utensils",
    "kitchen",
    "clean",
    "cleanliness",
    "sanitation",
}

POSITIVE_CLEANLINESS_TERMS = [
    "clean",
    "hygienic",
    "hygenic",
    "hygiene is good",
    "well maintained",
    "neat",
    "tidy",
    "spotless",
    "sanitized",
]

NEGATIVE_HYGIENE_CUES = {
    "not clean",
    "not hygienic",
    "unclean",
    "unhygienic",
    "dirty",
    "filthy",
    "sticky",
    "oily",
    "extremely oiled",
    "poor packing",
    "poor sanitation",
    "stale",
    "spoiled",
    "rotten",
    "stone",
    "stones",
    "hair",
    "cockroach",
    "cockroaches",
    "rat",
    "rats",
    "rodent",
    "flies",
    "ants",
    "poisoning",
    "stomach",
    "vomiting",
    "no hygiene",
    "lack of hygiene",
}

NEGATION_PREFIX_RE = re.compile(
    r"(?:no|not|never|without|zero|free of|neither|hardly|didn't|did not|wasn't|was not|weren't|were not|no sign of)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

GENERIC_NON_RESTAURANT_WORDS = {
    "food",
    "kitchen",
    "clean",
    "cleanliness",
    "hygiene",
    "hygienic",
    "restaurant",
    "restaurants",
    "hotel",
    "cafe",
    "palace",
    "pizza",
    "mystery",
    "eat",
    "safe",
    "hot",
    "cold",
    "fresh",
    "good",
    "bad",
    "worst",
    "best",
    "taste",
    "spicy",
    "ice",
    "water",
    "rice",
    "table",
    "tables",
    "plate",
    "plates",
    "here",
    "there",
    "reported",
    "customers",
    "customer",
    "mentioned",
    "related",
}

FILLER_WORDS = {
    "any",
    "are",
    "there",
    "is",
    "it",
    "safe",
    "to",
    "eat",
    "at",
    "about",
    "for",
    "in",
    "of",
    "on",
    "the",
    "a",
    "an",
    "have",
    "has",
    "customers",
    "customer",
    "diners",
    "people",
    "reported",
    "mentioned",
    "related",
    "complaints",
    "complaint",
    "issues",
    "issue",
    "problems",
    "problem",
    "reviews",
    "review",
    "hygiene",
    "hygienic",
    "food",
    "safety",
    "quality",
    "certified",
    "clean",
    "cleanliness",
    "dirty",
    "check",
    "tell",
    "me",
    "how",
    "what",
    "do",
    "say",
    "regarding",
    "with",
    "from",
    "restaurant",
    "restaurants",
    "last",
    "month",
    "year",
    "week",
    "recent",
    "recently",
    "star",
    "stars",
    "rating",
    "rated",
    "low",
    "high",
    "below",
    "above",
    "under",
    "over",
    "compare",
    "and",
}

ALL_CONCERN_WORDS = {
    word
    for words in CONCERN_TAXONOMY.values()
    for token in words
    for word in token.split()
}

TIME_FILTER_RE = re.compile(
    r"\b(last\s+(?:week|month|year|\d+\s+(?:days|weeks|months|years))|"
    r"this\s+(?:week|month|year)|recent|recently|20\d{2})\b",
    re.IGNORECASE,
)


def _term_pattern(term: str) -> re.Pattern[str]:
    return re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)


def _has_unnegated_term(text: str, term: str) -> bool:
    """Return True if term appears in text without an immediate negation prefix."""
    for match in _term_pattern(term).finditer(text):
        window_start = max(0, match.start() - 35)
        prefix = text[window_start : match.start()]
        # Limit negation check to the same clause
        clause_prefix = re.split(r"[.!?;,]", prefix)[-1]
        if not NEGATION_PREFIX_RE.search(clause_prefix):
            return True
    return False


class SafeBiteRetriever:
    """Two-stage hybrid retriever backed by the complete ChromaDB & restaurant catalog."""

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        model_name: str = EMBED_MODEL_NAME,
        restaurants_path: Path = RESTAURANTS_PARQUET_PATH,
        lazy_model: bool = True,
    ) -> None:
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.model_name = model_name
        self._model: TextEmbedding | None = None if lazy_model else TextEmbedding(model_name=model_name)
        self.restaurants_path = restaurants_path
        self.chunks_path = Path("data/processed/chunks.parquet")
        self.restaurants_df, self.catalog, self.restaurant_ids = self._load_restaurant_catalog()

    def ensure_restaurant_indexed(self, restaurant_key: str) -> int:
        """Guarantee all chunks for restaurant_key exist in ChromaDB (on-demand fallback if partial index)."""
        existing = self.collection.get(where={"restaurant_key": restaurant_key}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids or not self.chunks_path.exists():
            return len(existing_ids)

        df = pd.read_parquet(
            self.chunks_path,
            filters=[("restaurant_key", "==", restaurant_key)],
        )
        if df.empty:
            return 0

        texts = df["chunk_text"].astype(str).tolist()
        ids = df["chunk_id"].astype(str).tolist()
        embeddings = [vec.tolist() for vec in self.model.embed(texts, batch_size=32)]
        metadatas = [
            {
                "review_id": str(row["review_id"]),
                "restaurant_id": str(row["restaurant_id"]),
                "restaurant_key": str(row["restaurant_key"]),
                "restaurant_name": str(row["restaurant_name"]),
                "rating": str(row["rating"]),
                "date": str(row["date"]),
                "city": str(row["city"]),
                "cuisines": str(row.get("cuisines", "Unknown")),
                "source": str(row["source"]),
            }
            for row in df.to_dict(orient="records")
        ]
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        return len(ids)

    @property
    def model(self) -> TextEmbedding:
        """Lazy-load FastEmbed ONNX model on first query to keep server startup fast."""
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def _load_restaurant_catalog(self) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
        """Load complete restaurant catalog instantaneously from Parquet (or fallback to Chroma)."""
        if self.restaurants_path.exists():
            df = pd.read_parquet(self.restaurants_path)
            catalog = dict(zip(df["restaurant_key"].astype(str), df["restaurant_name"].astype(str)))
            rest_ids = dict(zip(df["restaurant_key"].astype(str), df["restaurant_id"].astype(str)))
            return df, dict(sorted(catalog.items())), rest_ids

        meta_batch = self.collection.get(include=["metadatas"])
        catalog = {}
        rest_ids = {}
        for meta in meta_batch.get("metadatas") or []:
            key = str(meta.get("restaurant_key", "")).strip()
            name = str(meta.get("restaurant_name", "")).strip()
            rid = str(meta.get("restaurant_id", "")).strip()
            if key and name and key not in catalog:
                catalog[key] = name
                rest_ids[key] = rid
        return pd.DataFrame(), dict(sorted(catalog.items())), rest_ids

    def list_restaurants(self) -> list[str]:
        """Return sorted display names of all restaurants in the dataset."""
        return sorted(self.catalog.values(), key=str.lower)

    def _extract_candidate_phrases(self, query: str) -> tuple[list[str], bool]:
        """Extract candidate restaurant name spans and flag whether a restaurant slot was named."""
        candidates: list[str] = []
        explicit_slot = False
        norm_full = make_restaurant_key(query)

        prep_patterns = [
            r"\b(?:about|at|for|regarding|from|of)\s+([a-z0-9\s'&-]+)",
            r"\bis\s+([a-z0-9\s'&-]+?)\s+(?:safe|clean|hygienic|certified|good|bad)\b",
        ]
        for pat in prep_patterns:
            for match in re.finditer(pat, query, flags=re.IGNORECASE):
                phrase = make_restaurant_key(match.group(1))
                tokens = phrase.split()
                while tokens and tokens[-1] in FILLER_WORDS.union(ALL_CONCERN_WORDS):
                    tokens.pop()
                if tokens:
                    cand = " ".join(tokens)
                    if not all(t in FILLER_WORDS.union(ALL_CONCERN_WORDS) for t in tokens):
                        explicit_slot = True
                        candidates.append(cand)

        stripped_tokens = [
            tok for tok in norm_full.split() if tok not in FILLER_WORDS and tok not in ALL_CONCERN_WORDS
        ]
        if stripped_tokens:
            candidates.append(" ".join(stripped_tokens))

        seen: set[str] = set()
        unique: list[str] = []
        for cand in candidates:
            if cand and cand not in seen:
                seen.add(cand)
                unique.append(cand)
        return unique, explicit_slot

    def resolve_restaurant(self, query: str) -> dict[str, Any]:
        """Resolve exact/fuzzy restaurant_key, detect multiple restaurants, or route global concern queries."""
        norm_query = make_restaurant_key(query)
        if not norm_query:
            return {"status": "restaurant_not_found", "suggestions": []}

        candidates, explicit_slot = self._extract_candidate_phrases(query)

        # 1. Exact candidate match (when an explicit restaurant phrase is extracted)
        for cand in candidates:
            if cand in self.catalog:
                return {
                    "status": "resolved",
                    "restaurant_id": self.restaurant_ids.get(cand, ""),
                    "restaurant_key": cand,
                    "restaurant_name": self.catalog[cand],
                    "match_type": "exact",
                    "match_score": 100.0,
                }

        # 2. Exact non-overlapping scan across catalog (skipping generic 1-word English nouns unless explicitly named)
        exact_matches: list[tuple[str, int, int]] = []
        for key in sorted(self.catalog.keys(), key=len, reverse=True):
            if " " not in key and key in GENERIC_NON_RESTAURANT_WORDS:
                continue
            if " " not in key and len(key) < 4:
                continue
            m = re.search(r"\b" + re.escape(key) + r"\b", norm_query)
            if not m:
                continue
            start, end = m.span()
            if any(not (end <= s or start >= e) for _, s, e in exact_matches):
                continue
            exact_matches.append((key, start, end))

        if len(exact_matches) >= 2:
            names = [self.catalog[k] for k, _, _ in exact_matches]
            return {
                "status": "multiple_restaurants",
                "matched_restaurants": names,
            }

        if len(exact_matches) == 1:
            key = exact_matches[0][0]
            # Avoid partial word hijack when user explicitly named a multi-word unknown restaurant like "Pizza Palace"
            if explicit_slot and candidates and len(key) < len(candidates[0]) and key in candidates[0]:
                leftover = [w for w in candidates[0].replace(key, " ").split() if w not in FILLER_WORDS]
                if leftover:
                    exact_matches = []

        if len(exact_matches) == 1:
            key = exact_matches[0][0]
            return {
                "status": "resolved",
                "restaurant_id": self.restaurant_ids.get(key, ""),
                "restaurant_key": key,
                "restaurant_name": self.catalog[key],
                "match_type": "exact",
                "match_score": 100.0,
            }

        # 3. If no restaurant name/phrase was provided at all (e.g. "Have customers reported stale food?"), search dataset-wide
        if not candidates:
            return {"status": "resolved_global", "scope": "dataset_wide"}

        # 4. Fast C++ rapidfuzz search across all 6,944 catalog keys
        keys = list(self.catalog.keys())
        best_key: str | None = None
        best_score = 0.0
        best_phrase = candidates[0]

        for cand in candidates:
            top_hits = process.extract(cand, keys, scorer=fuzz.token_sort_ratio, limit=8)
            for key, _, _ in top_hits:
                score = 0.5 * fuzz.ratio(cand, key) + 0.5 * fuzz.token_sort_ratio(cand, key)
                if score > best_score:
                    best_score = score
                    best_key = key
                    best_phrase = cand

        if best_key and best_score >= FUZZY_THRESHOLD:
            return {
                "status": "resolved",
                "restaurant_id": self.restaurant_ids.get(best_key, ""),
                "restaurant_key": best_key,
                "restaurant_name": self.catalog[best_key],
                "match_type": "fuzzy",
                "match_score": round(best_score, 1),
            }

        # 5. Unknown restaurant -> return closest names without guessing
        extracted = process.extract(best_phrase, keys, scorer=fuzz.token_sort_ratio, limit=4)
        suggestions = [self.catalog[k] for k, _, _ in extracted]
        return {
            "status": "restaurant_not_found",
            "query_phrase": best_phrase,
            "suggestions": suggestions,
        }

    def detect_concerns(self, query: str) -> list[str]:
        """Detect requested concern categories; empty list means general hygiene query."""
        detected: list[str] = []
        for category, terms in CONCERN_TAXONOMY.items():
            check_terms = CLEANLINESS_QUERY_TRIGGERS if category == "cleanliness" else terms
            for term in check_terms:
                if _term_pattern(term).search(query):
                    detected.append(category)
                    break
        return detected

    def _build_concern_query(self, query: str, rest_key: str | None, target_concerns: list[str]) -> str:
        """Build a concern-only query string (without restaurant name) for semantic search."""
        if not target_concerns:
            return (
                "hygiene complaints stale spoiled food stone hair plastic "
                "cockroach rat flies dirty washroom unclean food poisoning clean hygienic"
            )
        norm = make_restaurant_key(query)
        if rest_key:
            norm = re.sub(r"\b" + re.escape(rest_key) + r"\b", " ", norm)
        strip_words = {
            "any", "are", "there", "about", "at", "in", "for", "of", "the", "is",
            "have", "has", "customers", "customer", "diners", "people", "reported",
            "mentioned", "what", "do", "say", "related", "complaints", "complaint",
        }
        tokens = [t for t in norm.split() if t not in strip_words]
        if "foreign_objects" in target_concerns:
            tokens.extend(["found", "pebble", "hair", "plastic", "foreign"])
        concern_text = " ".join(tokens).strip()
        return concern_text or " ".join(target_concerns)

    def parse_filters(self, query: str) -> dict[str, Any]:
        """Extract optional rating and time-period constraints from the user query."""
        filters: dict[str, Any] = {
            "min_rating": None,
            "max_rating": None,
            "time_phrase": None,
        }
        q_lower = query.lower()
        m_above = re.search(r"\b(?:above|over|at least|>=?)\s*([1-5](?:\.\d+)?)\s*(?:stars?|rating)?\b", q_lower)
        m_below = re.search(r"\b(?:below|under|less than|<=?)\s*([1-5](?:\.\d+)?)\s*(?:stars?|rating)?\b", q_lower)
        m_exact = re.search(r"\b([1-5](?:\.\d+)?)\s*stars?\b", q_lower)

        if m_above:
            filters["min_rating"] = float(m_above.group(1))
        elif m_below:
            filters["max_rating"] = float(m_below.group(1))
        elif m_exact:
            val = float(m_exact.group(1))
            filters["min_rating"] = max(0.0, val - 0.5)
            filters["max_rating"] = min(5.0, val + 0.5)
        elif re.search(r"\blow\s+rat(?:ed|ings?)\b", q_lower):
            filters["max_rating"] = 2.5

        m_time = TIME_FILTER_RE.search(query)
        if m_time:
            filters["time_phrase"] = m_time.group(0)
        return filters

    @staticmethod
    def _passes_rating_filter(rating_str: str, filters: dict[str, Any]) -> bool:
        min_r = filters.get("min_rating")
        max_r = filters.get("max_rating")
        if min_r is None and max_r is None:
            return True
        try:
            val = float(rating_str)
        except (TypeError, ValueError):
            return False
        if min_r is not None and val < min_r:
            return False
        if max_r is not None and val > max_r:
            return False
        return True

    @staticmethod
    def _tag_and_match_terms(text: str, target_concerns: list[str]) -> tuple[str, list[str], bool]:
        """Identify primary concern_tag, unnegated matched keywords, and positive cleanliness flag."""
        matched_by_cat: dict[str, list[str]] = {}
        for category, terms in CONCERN_TAXONOMY.items():
            hits = [term for term in terms if _has_unnegated_term(text, term)]
            if hits:
                matched_by_cat[category] = hits

        pos_hits = [term for term in POSITIVE_CLEANLINESS_TERMS if _has_unnegated_term(text, term)]
        has_negative_cue = any(_has_unnegated_term(text, cue) for cue in NEGATIVE_HYGIENE_CUES)

        is_positive = bool(pos_hits) and not has_negative_cue and not any(
            cat in matched_by_cat for cat in ("freshness", "foreign_objects", "pests", "illness")
        )

        primary_tag = "general"
        for cat in target_concerns:
            if cat in matched_by_cat:
                primary_tag = cat
                break
        if primary_tag == "general" and matched_by_cat:
            primary_tag = next(iter(matched_by_cat.keys()))
        if is_positive:
            primary_tag = "positive_cleanliness"

        all_matched: list[str] = []
        for terms in matched_by_cat.values():
            for t in terms:
                if t not in all_matched:
                    all_matched.append(t)
        for t in pos_hits:
            if t not in all_matched:
                all_matched.append(t)

        return primary_tag, all_matched, is_positive

    def retrieve(self, query: str, top_k: int = MAX_RETURNED_REVIEWS) -> dict[str, Any]:
        """Run full hybrid retrieval (single-restaurant isolated OR dataset-wide concern search)."""
        try:
            resolution = self.resolve_restaurant(query)
        except Exception as exc:
            return {"status": "retrieval_error", "error": type(exc).__name__, "reviews": [], "positive_reviews": []}

        if resolution["status"] in {"restaurant_not_found", "multiple_restaurants"}:
            return resolution

        is_global = resolution["status"] == "resolved_global"
        rest_key = None if is_global else resolution["restaurant_key"]
        rest_name = "Dataset-wide reviews" if is_global else resolution["restaurant_name"]
        rest_id = "" if is_global else resolution.get("restaurant_id", "")

        target_concerns = self.detect_concerns(query)
        filters = self.parse_filters(query)

        try:
            if is_global:
                total_rest_reviews = self.collection.count()
                n_fetch = 120
                query_kwargs: dict[str, Any] = {"n_results": n_fetch, "include": ["documents", "metadatas", "distances"]}
            else:
                self.ensure_restaurant_indexed(rest_key)
                rest_all = self.collection.get(
                    where={"restaurant_key": rest_key},
                    include=["metadatas"],
                )
                all_metas = rest_all.get("metadatas") or []
                total_rest_reviews = len(rest_all.get("ids") or [])

                if filters["time_phrase"]:
                    has_known_dates = any(str(m.get("date", "Unknown")) != "Unknown" for m in all_metas)
                    if not has_known_dates:
                        return {
                            "status": "no_match",
                            "scope": "restaurant",
                            "restaurant_id": rest_id,
                            "restaurant_key": rest_key,
                            "restaurant_name": rest_name,
                            "match_type": resolution["match_type"],
                            "match_score": resolution["match_score"],
                            "target_concerns": target_concerns or ["general"],
                            "filters_applied": filters,
                            "date_unavailable_note": (
                                f"Per-review dates are 'Unknown' in this dataset, so the time filter "
                                f"('{filters['time_phrase']}') could not match dated reviews. "
                                f"Try removing the time period filter."
                            ),
                            "total_restaurant_reviews": total_rest_reviews,
                            "matched_count": 0,
                            "complaint_count": 0,
                            "positive_count": 0,
                            "reviews": [],
                            "positive_reviews": [],
                        }

                n_fetch = min(max(total_rest_reviews, 1), 60)
                query_kwargs = {
                    "n_results": n_fetch,
                    "where": {"restaurant_key": rest_key},
                    "include": ["documents", "metadatas", "distances"],
                }

            search_text = self._build_concern_query(query, rest_key, target_concerns)
            query_vec = next(self.model.embed([search_text])).tolist()
            res = self.collection.query(query_embeddings=[query_vec], **query_kwargs)
        except Exception as exc:
            return {
                "status": "retrieval_error",
                "error": type(exc).__name__,
                "restaurant_name": rest_name if not is_global else None,
                "reviews": [],
                "positive_reviews": [],
            }

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        scored_items: list[dict[str, Any]] = []
        min_threshold = SPECIFIC_MIN_SCORE if target_concerns else GENERAL_MIN_SCORE

        for doc, meta, dist in zip(docs, metas, dists):
            if not self._passes_rating_filter(str(meta.get("rating", "Unknown")), filters):
                continue

            semantic_score = 1.0 - float(dist)
            tag, matched_words, is_positive = self._tag_and_match_terms(doc, target_concerns)

            if target_concerns:
                target_terms = [
                    term
                    for cat in target_concerns
                    for term in CONCERN_TAXONOMY.get(cat, [])
                ]
                if "cleanliness" in target_concerns:
                    target_terms.extend(POSITIVE_CLEANLINESS_TERMS)
                target_hit = any(_has_unnegated_term(doc, term) for term in target_terms)
                relevant = target_hit or semantic_score >= min_threshold
                boost = LEXICON_BOOST if target_hit else 0.0
            else:
                any_hygiene_hit = bool(matched_words)
                relevant = any_hygiene_hit or semantic_score >= min_threshold
                boost = LEXICON_BOOST if any_hygiene_hit else 0.0

            if not relevant:
                continue

            hybrid_score = round(semantic_score + boost, 4)
            rating_str = str(meta.get("rating", "Unknown"))
            try:
                rating_num = float(rating_str)
            except ValueError:
                rating_num = None

            polarity = "positive" if (is_positive and (rating_num is None or rating_num >= 3.5)) else "complaint"

            scored_items.append(
                {
                    "review_id": str(meta.get("review_id", "")),
                    "restaurant_id": str(meta.get("restaurant_id", rest_id)),
                    "restaurant_name": str(meta.get("restaurant_name", rest_name)),
                    "restaurant_key": str(meta.get("restaurant_key", rest_key or "")),
                    "text": doc,
                    "rating": rating_str,
                    "date": str(meta.get("date", "Unknown")),
                    "city": str(meta.get("city", "Unknown")),
                    "cuisines": str(meta.get("cuisines", "Unknown")),
                    "source": str(meta.get("source", "")),
                    "concern_tag": tag,
                    "matched_words": matched_words,
                    "polarity": polarity,
                    "semantic_score": round(semantic_score, 4),
                    "score": hybrid_score,
                }
            )

        scored_items.sort(key=lambda x: x["score"], reverse=True)
        complaints = [item for item in scored_items if item["polarity"] == "complaint"]
        positives = [item for item in scored_items if item["polarity"] == "positive"]

        if not complaints and not positives:
            return {
                "status": "no_match",
                "scope": "dataset_wide" if is_global else "restaurant",
                "restaurant_id": rest_id,
                "restaurant_key": rest_key,
                "restaurant_name": rest_name,
                "match_type": resolution.get("match_type", "global"),
                "match_score": resolution.get("match_score", 100.0),
                "target_concerns": target_concerns or ["general"],
                "filters_applied": filters,
                "total_restaurant_reviews": total_rest_reviews,
                "matched_count": 0,
                "complaint_count": 0,
                "positive_count": 0,
                "reviews": [],
                "positive_reviews": [],
            }

        top_complaints = complaints[:top_k]
        remaining_slots = max(0, top_k - len(top_complaints))
        top_positives = positives[: max(remaining_slots, 2)] if positives else []

        return {
            "status": "ok",
            "scope": "dataset_wide" if is_global else "restaurant",
            "restaurant_id": rest_id,
            "restaurant_key": rest_key,
            "restaurant_name": rest_name,
            "match_type": resolution.get("match_type", "global"),
            "match_score": resolution.get("match_score", 100.0),
            "target_concerns": target_concerns or ["general"],
            "filters_applied": filters,
            "total_restaurant_reviews": total_rest_reviews,
            "matched_count": len(complaints) + len(positives),
            "complaint_count": len(complaints),
            "positive_count": len(positives),
            "reviews": top_complaints,
            "positive_reviews": top_positives,
        }
