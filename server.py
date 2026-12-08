"""Phase 7: Lightweight Flask server connecting UI/index.html to the complete SafeBite dataset & pipeline."""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

from src.guardrails import DISCLAIMER_TEXT, OFFICIAL_RECORDS_POINTER, answer_question
from src.ingest import clean_review_text
from src.retriever import SafeBiteRetriever

load_dotenv()

UI_DIR = Path(__file__).resolve().parent / "UI"
RESTAURANTS_PATH = Path("data/processed/restaurants.parquet")
CHUNKS_PATH = Path("data/processed/chunks.parquet")
FEATURED_PATH = Path("data/processed/featured_evidence.json")
STATS_PATH = Path("data/processed/ingest_stats.json")

app = Flask(__name__, static_folder=str(UI_DIR), static_url_path="")


ALL_RESTAURANT_IMAGES = [
    "/images/south_indian.jpg",
    "/images/south_indian_vada.jpg",
    "/images/north_indian.jpg",
    "/images/curry_naan_detail.jpg",
    "/images/indian_thali_meal.jpg",
    "/images/biryani_mughlai.jpg",
    "/images/dum_biryani_pot.jpg",
    "/images/pizza_italian.jpg",
    "/images/pizza_slice_closeup.jpg",
    "/images/pizza_crust_herbs.jpg",
    "/images/chinese_asian.jpg",
    "/images/indo_chinese.jpg",
    "/images/hakka_fried_rice_chili.jpg",
    "/images/cafe_dessert.jpg",
    "/images/espresso_croissant.jpg",
    "/images/cafe_sandwich_brunch.jpg",
    "/images/milkshake_bottles.jpg",
    "/images/bakery_sweets.jpg",
    "/images/gulab_jamun_dessert.jpg",
    "/images/ice_cream_sundae.jpg",
    "/images/waffle_brownie_dessert.jpg",
    "/images/fast_food.jpg",
    "/images/wings_fries.jpg",
    "/images/kathi_roll_momos.jpg",
    "/images/seafood_coastal.jpg",
    "/images/pub_bar_dining.jpg",
    "/images/gourmet_sliders.jpg",
]

CUISINE_IMAGE_POOLS: list[tuple[tuple[str, ...], list[str]]] = [
    (("south indian", "udupi", "dosa", "idli", "kerala", "andhra", "chettinad"), ["/images/south_indian.jpg", "/images/south_indian_vada.jpg"]),
    (("biryani", "hyderabadi", "mughlai", "awadhi", "lucknowi"), ["/images/biryani_mughlai.jpg", "/images/dum_biryani_pot.jpg", "/images/curry_naan_detail.jpg"]),
    (("seafood", "coastal", "mangalorean", "goan", "fish"), ["/images/seafood_coastal.jpg"]),
    (("pizza", "italian", "pasta", "mediterranean"), ["/images/pizza_italian.jpg", "/images/pizza_slice_closeup.jpg", "/images/pizza_crust_herbs.jpg"]),
    (("chinese", "asian", "thai", "japanese", "momos", "korean", "tibetan"), ["/images/chinese_asian.jpg", "/images/indo_chinese.jpg", "/images/hakka_fried_rice_chili.jpg", "/images/kathi_roll_momos.jpg"]),
    (("ice cream", "sundae", "gelato", "waffle"), ["/images/ice_cream_sundae.jpg", "/images/waffle_brownie_dessert.jpg", "/images/bakery_sweets.jpg"]),
    (("milkshake", "beverages", "juices", "smoothie"), ["/images/milkshake_bottles.jpg", "/images/espresso_croissant.jpg", "/images/cafe_dessert.jpg"]),
    (("bakery", "desserts", "dessert", "mithai", "sweet"), ["/images/bakery_sweets.jpg", "/images/gulab_jamun_dessert.jpg", "/images/waffle_brownie_dessert.jpg", "/images/ice_cream_sundae.jpg"]),
    (("cafe", "coffee", "tea", "sandwich"), ["/images/cafe_dessert.jpg", "/images/espresso_croissant.jpg", "/images/cafe_sandwich_brunch.jpg", "/images/milkshake_bottles.jpg"]),
    (("fast food", "burger", "street food", "rolls", "wraps", "american"), ["/images/fast_food.jpg", "/images/wings_fries.jpg", "/images/gourmet_sliders.jpg", "/images/kathi_roll_momos.jpg", "/images/cafe_sandwich_brunch.jpg"]),
    (("pub", "bar", "lounge", "microbrewery", "finger food", "bbq", "kebab", "continental"), ["/images/pub_bar_dining.jpg", "/images/gourmet_sliders.jpg", "/images/wings_fries.jpg", "/images/pizza_crust_herbs.jpg"]),
    (("north indian",), ["/images/north_indian.jpg", "/images/curry_naan_detail.jpg", "/images/indian_thali_meal.jpg", "/images/biryani_mughlai.jpg"]),
]


def _pick_restaurant_image(
    cuisines: str,
    rest_type: str,
    restaurant_key: str = "",
    used_counts: dict[str, int] | None = None,
) -> str:
    """Map every restaurant to a cuisine-matched local image while minimizing repeats across pages."""
    primary = str(cuisines or "").split(",")[0].strip().lower()
    full_text = f"{cuisines} {rest_type}".lower()
    seed = sum(ord(ch) for ch in restaurant_key)

    cuisine_candidates: list[str] = []
    for text in (primary, full_text):
        for keywords, pool in CUISINE_IMAGE_POOLS:
            if any(k in text for k in keywords):
                for idx in range(len(pool)):
                    img = pool[(seed + idx) % len(pool)]
                    if img not in cuisine_candidates:
                        cuisine_candidates.append(img)

    if not cuisine_candidates:
        for idx in range(len(ALL_RESTAURANT_IMAGES)):
            img = ALL_RESTAURANT_IMAGES[(seed + idx) % len(ALL_RESTAURANT_IMAGES)]
            if img not in cuisine_candidates:
                cuisine_candidates.append(img)

    if used_counts is not None:
        # Prefer least-used cuisine-matched image first; only expand to global unused if fewer than 2 cuisine matches exist
        chosen = min(cuisine_candidates, key=lambda img: used_counts.get(img, 0))
        if used_counts.get(chosen, 0) > 0 and len(cuisine_candidates) < 3:
            unused_global = [
                ALL_RESTAURANT_IMAGES[(seed + idx) % len(ALL_RESTAURANT_IMAGES)]
                for idx in range(len(ALL_RESTAURANT_IMAGES))
                if used_counts.get(ALL_RESTAURANT_IMAGES[(seed + idx) % len(ALL_RESTAURANT_IMAGES)], 0) == 0
            ]
            if unused_global:
                chosen = unused_global[0]
        used_counts[chosen] = used_counts.get(chosen, 0) + 1
        return chosen

    return cuisine_candidates[0]

_retriever_lock = threading.Lock()
_retriever_instance: SafeBiteRetriever | None = None
_catalog_lock = threading.Lock()
_restaurants_df: pd.DataFrame | None = None
_featured_cache: list[dict[str, Any]] | None = None


def get_retriever() -> SafeBiteRetriever:
    """Thread-safe lazy singleton so Render binds 0.0.0.0:$PORT immediately."""
    global _retriever_instance
    if _retriever_instance is None:
        with _retriever_lock:
            if _retriever_instance is None:
                _retriever_instance = SafeBiteRetriever(lazy_model=True)
    return _retriever_instance


def get_restaurants_df() -> pd.DataFrame:
    """Load the full 6,944-restaurant catalog Parquet once into memory."""
    global _restaurants_df
    if _restaurants_df is None:
        with _catalog_lock:
            if _restaurants_df is None:
                if RESTAURANTS_PATH.exists():
                    df = pd.read_parquet(RESTAURANTS_PATH)
                    # Keep Udupi Ruchi immediately discoverable on default landing view, then sort by review_count
                    df["_is_demo"] = df["restaurant_key"].eq("udupi ruchi")
                    df = df.sort_values(
                        by=["_is_demo", "review_count", "votes", "restaurant_name"],
                        ascending=[False, False, False, True],
                    ).drop(columns=["_is_demo"]).reset_index(drop=True)
                    _restaurants_df = df
                else:
                    _restaurants_df = pd.DataFrame()
    return _restaurants_df


def _build_featured_evidence() -> list[dict[str, Any]]:
    """Return 3 real hygiene-flagged customer reviews from featured cache or chunks.parquet."""
    global _featured_cache
    if _featured_cache is not None:
        return _featured_cache

    if FEATURED_PATH.exists():
        try:
            _featured_cache = json.loads(FEATURED_PATH.read_text(encoding="utf-8"))
            return _featured_cache
        except json.JSONDecodeError:
            pass

    if not CHUNKS_PATH.exists():
        return []

    chunks_df = pd.read_parquet(
        CHUNKS_PATH,
        columns=[
            "review_id",
            "restaurant_id",
            "restaurant_key",
            "restaurant_name",
            "rating",
            "date",
            "city",
            "source",
            "chunk_text",
        ],
    )
    targets = [
        ("freshness", "Food Quality", re.compile(r"\b(?:stale|spoiled|rotten)\b", re.IGNORECASE)),
        ("pests", "Pest Concerns", re.compile(r"\b(?:cockroach|cockroaches|rat|flies)\b", re.IGNORECASE)),
        ("foreign_objects", "Foreign Objects", re.compile(r"\b(?:stone|stones|hair|plastic)\b", re.IGNORECASE)),
    ]
    selected: list[dict[str, Any]] = []
    used_restaurants: set[str] = set()

    # Check Udupi Ruchi first for foreign_objects, then scan rows lazily stopping early
    udupi_rows = chunks_df[chunks_df["restaurant_key"] == "udupi ruchi"].to_dict(orient="records")
    all_rows = udupi_rows + chunks_df.head(15000).to_dict(orient="records")

    for tag, label, pat in targets:
        for row in all_rows:
            r_key = str(row["restaurant_key"])
            if r_key in used_restaurants:
                continue
            text = str(row["chunk_text"])
            if not (30 <= len(text) <= 260):
                continue
            m = pat.search(text)
            if not m:
                continue
            used_restaurants.add(r_key)
            selected.append(
                {
                    "review_id": str(row["review_id"]),
                    "restaurant_id": str(row["restaurant_id"]),
                    "restaurant_name": clean_review_text(row["restaurant_name"]),
                    "concern_tag": tag,
                    "concern_label": label,
                    "matched_words": [m.group(0)],
                    "rating": str(row["rating"]),
                    "date": str(row["date"]),
                    "city": clean_review_text(row["city"]),
                    "source": str(row["source"]),
                    "text": text,
                }
            )
            break

    if selected:
        FEATURED_PATH.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    _featured_cache = selected
    return selected


@app.get("/")
def index() -> Any:
    """Serve the SafeBite single-page UI."""
    return send_from_directory(str(UI_DIR), "index.html")


@app.get("/health")
def health() -> Any:
    """Lightweight health check endpoint for Render."""
    return jsonify({"status": "ok"})


@app.get("/api/stats")
def api_stats() -> Any:
    """Return verified dataset and ChromaDB indexing statistics."""
    stats: dict[str, Any] = {}
    if STATS_PATH.exists():
        stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    df = get_restaurants_df()
    stats["restaurants_catalog_count"] = int(len(df))
    stats["source"] = "Zomato (Kaggle public dataset)"
    return jsonify(stats)


@app.get("/api/featured-evidence")
def featured_evidence() -> Any:
    """Return 3 real customer review excerpts from the dataset."""
    return jsonify({"reviews": _build_featured_evidence()})


@app.get("/restaurants")
def list_restaurants() -> Any:
    """Search, filter, and paginate all restaurants from data/zomato.csv."""
    df = get_restaurants_df()
    if df.empty:
        return jsonify({"total": 0, "filtered_total": 0, "restaurants": [], "items": [], "cuisines": []})

    q = request.args.get("q", "").strip().lower()
    cuisine = request.args.get("cuisine", "").strip()
    keys_param = request.args.get("keys", "").strip()
    limit = min(max(int(request.args.get("limit", 15)), 1), 100)
    offset = max(int(request.args.get("offset", 0)), 0)

    work = df
    if keys_param:
        wanted_keys = {k.strip() for k in keys_param.split(",") if k.strip()}
        work = work[work["restaurant_key"].isin(wanted_keys)]
    if cuisine and cuisine.lower() not in {"all", "saved"}:
        work = work[work["cuisines"].str.contains(re.escape(cuisine), case=False, na=False)]
    if q:
        mask = (
            work["restaurant_name"].str.contains(re.escape(q), case=False, na=False)
            | work["city"].str.contains(re.escape(q), case=False, na=False)
            | work["cuisines"].str.contains(re.escape(q), case=False, na=False)
        )
        work = work[mask]

    filtered_total = int(len(work))
    prefix_and_page = work.iloc[0 : offset + limit].to_dict(orient="records")
    used_counts: dict[str, int] = {}
    items = []
    for idx, row in enumerate(prefix_and_page):
        img_url = _pick_restaurant_image(
            str(row["cuisines"]),
            str(row["rest_type"]),
            str(row["restaurant_key"]),
            used_counts=used_counts,
        )
        if idx < offset:
            continue
        items.append(
            {
                "id": str(row["restaurant_key"]),
                "restaurant_id": str(row["restaurant_id"]),
                "restaurant_key": str(row["restaurant_key"]),
                "name": clean_review_text(row["restaurant_name"]),
                "location": f"{clean_review_text(row['city'])}, Bengaluru" if row["city"] != "Unknown" else "Bengaluru",
                "city": clean_review_text(row["city"]),
                "address": clean_review_text(row["address"]),
                "cuisine": clean_review_text(str(row["cuisines"]).split(",")[0].strip()) if row["cuisines"] != "Unknown" else "Restaurant",
                "cuisines": clean_review_text(row["cuisines"]),
                "rest_type": str(row["rest_type"]),
                "rating": str(row["overall_rating"]),
                "votes": int(row["votes"]),
                "reviews": int(row["review_count"]),
                "hygiene_mentions": int(row["hygiene_mention_count"]),
                "sample_review": str(row["sample_review"])[:260],
                "image": img_url,
                "source": str(row["source"]),
            }
        )

    return jsonify(
        {
            "total": int(len(df)),
            "filtered_total": filtered_total,
            "cuisines": ["South Indian", "North Indian", "Chinese", "Fast Food", "Cafe"],
            "items": items,
            "restaurants": [item["name"] for item in items],
        }
    )


@app.post("/ask")
def ask() -> Any:
    """Run the full Phase 6 pipeline on the submitted question."""
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", ""))
    retriever = get_retriever()
    result = answer_question(question, retriever=retriever)

    return jsonify(
        {
            "status": result.get("status"),
            "blocked": bool(result.get("blocked")),
            "block_reason": result.get("block_reason"),
            "scope": result.get("scope", "restaurant"),
            "restaurant_id": result.get("restaurant_id", ""),
            "restaurant_name": result.get("restaurant_name"),
            "counts": result.get("counts"),
            "summary": result.get("summary", ""),
            "disclaimer": result.get("disclaimer", DISCLAIMER_TEXT),
            "official_pointer": result.get("official_pointer", OFFICIAL_RECORDS_POINTER),
            "reviews": result.get("reviews", []),
            "positive_reviews": result.get("positive_reviews", []),
            "suggestions": result.get("suggestions", []),
            "matched_restaurants": result.get("matched_restaurants", []),
            "error": result.get("error"),
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
