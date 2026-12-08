"""Phase 1: Load, clean, normalize, and persist ALL valid restaurant reviews from data/zomato.csv."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

csv.field_size_limit(10**7)

RAW_CSV_PATH = Path("data/zomato.csv")
OUT_PARQUET_PATH = Path("data/processed/reviews_clean.parquet")
OUT_RESTAURANTS_PATH = Path("data/processed/restaurants.parquet")
OUT_STATS_PATH = Path("data/processed/ingest_stats.json")
SOURCE_LABEL = "Zomato (Kaggle public dataset)"
MIN_REVIEW_CHARS = 15

HYGIENE_KEYWORDS_RE = re.compile(
    r"\b(?:"
    r"stale|spoiled|rotten|reheated|undercooked|"
    r"stone|stones|pebble|hair|plastic|insect|glass|"
    r"cockroach|cockroaches|rat|rats|rodent|rodents|flies|ants|pest|bugs|"
    r"dirty|sticky|washroom|unclean|hygiene|hygienic|unhygienic|clean|cleanliness|sanitation|"
    r"food poisoning|stomach|vomit|vomiting"
    r")\b",
    re.IGNORECASE,
)


def make_restaurant_key(name: str) -> str:
    """Return a lowercase, punctuation-free key for restaurant matching."""
    cleaned = name.lower().replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return " ".join(cleaned.split())


def make_restaurant_id(restaurant_key: str) -> str:
    """Generate a deterministic 12-character restaurant ID from restaurant_key."""
    return "rest_" + hashlib.sha1(restaurant_key.encode("utf-8")).hexdigest()[:12]


def make_review_id(restaurant_key: str, review_text: str) -> str:
    """Generate a deterministic 16-character ID for a cleaned review."""
    digest = hashlib.sha1(f"{restaurant_key}||{review_text}".encode("utf-8")).hexdigest()
    return digest[:16]


def clean_review_text(raw_text: object) -> str:
    """Strip Zomato's RATED prefix, fix common encoding glitches, and trim whitespace."""
    if raw_text is None:
        return ""
    text = str(raw_text)
    text = re.sub(r"^\s*RATED\s*", "", text, flags=re.IGNORECASE)
    for _ in range(8):
        if not any(ch in text for ch in ("Ã", "Â", "â")):
            break
        repaired = None
        for enc in ("cp1252", "latin-1"):
            try:
                candidate = text.encode(enc).decode("utf-8")
                repaired = candidate
                break
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        if repaired is None or repaired == text:
            break
        text = repaired
    return " ".join(text.split())


def normalise_rating(raw_rating: object) -> str:
    """Extract numeric rating string (e.g., '4.0') or return 'Unknown'."""
    if raw_rating is None:
        return "Unknown"
    match = re.search(r"([0-5](?:\.\d+)?)", str(raw_rating))
    if not match:
        return "Unknown"
    value = float(match.group(1))
    if value < 0 or value > 5:
        return "Unknown"
    return f"{value:.1f}"


def normalise_date(raw_date: object) -> str:
    """Normalise a date value to YYYY-MM-DD, or return 'Unknown' when missing."""
    if raw_date is None:
        return "Unknown"
    text = " ".join(str(raw_date).split())
    if not text or text.lower() in {"nan", "none", "null", "unknown", "n/a"}:
        return "Unknown"
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%b %d, %Y", "%d %b %Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return "Unknown"
    return parsed.strftime("%Y-%m-%d")


def _clean_field(value: object, default: str = "Unknown") -> str:
    text = " ".join(str(value or "").split())
    if not text or text.lower() in {"nan", "none", "null", "new", "-"}:
        return default
    return text


def _parse_votes(value: object) -> int:
    try:
        return max(0, int(str(value or "0").replace(",", "").strip()))
    except ValueError:
        return 0


def unpack_zomato_reviews(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read EVERY valid row from data/zomato.csv, unpack reviews_list, clean, and deduplicate."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {csv_path}")

    total_csv_rows = 0
    rows_missing_name = 0
    rows_empty_reviews_list = 0
    rows_invalid_reviews_list = 0
    raw_tuple_count = 0
    invalid_or_short_reviews = 0
    duplicate_reviews_dropped = 0

    seen_keys: set[tuple[str, str]] = set()
    records: list[dict[str, Any]] = []

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total_csv_rows += 1
            restaurant_name = " ".join((row.get("name") or "").split())
            restaurant_key = make_restaurant_key(restaurant_name)
            if not restaurant_key:
                rows_missing_name += 1
                continue

            raw_list = (row.get("reviews_list") or "").strip()
            if not raw_list or raw_list == "[]":
                rows_empty_reviews_list += 1
                continue

            try:
                tuples = ast.literal_eval(raw_list)
            except (SyntaxError, ValueError):
                rows_invalid_reviews_list += 1
                continue

            if not isinstance(tuples, list):
                rows_invalid_reviews_list += 1
                continue

            restaurant_id = make_restaurant_id(restaurant_key)
            city = _clean_field(row.get("location") or row.get("listed_in(city)"), "Unknown")
            address = _clean_field(row.get("address"), "Unknown")
            cuisines = _clean_field(row.get("cuisines"), "Unknown")
            rest_type = _clean_field(row.get("rest_type"), "Unknown")
            overall_rating = normalise_rating(row.get("rate"))
            votes = _parse_votes(row.get("votes"))
            url = str(row.get("url") or "").strip()
            row_date = normalise_date(row.get("date"))

            for item in tuples:
                if not isinstance(item, (tuple, list)) or len(item) < 2:
                    invalid_or_short_reviews += 1
                    continue
                raw_tuple_count += 1
                rating_raw, text_raw = item[0], item[1]
                review_text = clean_review_text(text_raw)
                if len(review_text) < MIN_REVIEW_CHARS:
                    invalid_or_short_reviews += 1
                    continue

                dedup_key = (restaurant_key, review_text.lower())
                if dedup_key in seen_keys:
                    duplicate_reviews_dropped += 1
                    continue
                seen_keys.add(dedup_key)

                records.append(
                    {
                        "review_id": make_review_id(restaurant_key, review_text),
                        "restaurant_id": restaurant_id,
                        "restaurant_key": restaurant_key,
                        "restaurant_name": restaurant_name,
                        "review_text": review_text,
                        "rating": normalise_rating(rating_raw),
                        "date": row_date,
                        "city": city,
                        "address": address,
                        "cuisines": cuisines,
                        "rest_type": rest_type,
                        "overall_rating": overall_rating,
                        "votes": votes,
                        "url": url,
                        "source": SOURCE_LABEL,
                    }
                )

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.sort_values(by=["restaurant_key", "review_id"]).reset_index(drop=True)

    stats = {
        "total_csv_rows": total_csv_rows,
        "rows_missing_name": rows_missing_name,
        "rows_empty_reviews_list": rows_empty_reviews_list,
        "rows_invalid_reviews_list": rows_invalid_reviews_list,
        "raw_review_tuples": raw_tuple_count,
        "invalid_or_short_reviews": invalid_or_short_reviews,
        "duplicate_reviews_dropped": duplicate_reviews_dropped,
        "valid_unique_reviews": len(df),
        "total_restaurants": int(df["restaurant_key"].nunique()) if not df.empty else 0,
    }
    return df, stats


def assign_restaurant_image(cuisines: str, rest_type: str, restaurant_key: str = "") -> str:
    """Assign a local cuisine-matched editorial image path for each restaurant."""
    primary = str(cuisines or "").split(",")[0].strip().lower()
    full_text = f"{cuisines} {rest_type}".lower()
    variant = sum(ord(ch) for ch in restaurant_key) % 2
    for text in (primary, full_text):
        if any(k in text for k in ("south indian", "udupi", "dosa", "idli", "kerala", "andhra", "chettinad")):
            return "/images/south_indian.jpg"
        if any(k in text for k in ("biryani", "hyderabadi", "mughlai", "awadhi", "lucknowi")):
            return "/images/biryani_mughlai.jpg"
        if any(k in text for k in ("seafood", "coastal", "mangalorean", "goan", "fish")):
            return "/images/seafood_coastal.jpg"
        if any(k in text for k in ("pizza", "italian", "pasta", "mediterranean")):
            return "/images/pizza_italian.jpg"
        if any(k in text for k in ("chinese", "asian", "thai", "japanese", "momos", "korean", "tibetan")):
            return "/images/chinese_asian.jpg"
        if any(k in text for k in ("bakery", "desserts", "dessert", "mithai", "ice cream", "sweet")):
            return "/images/bakery_sweets.jpg"
        if any(k in text for k in ("cafe", "coffee", "tea", "beverages", "juices")):
            return "/images/cafe_dessert.jpg"
        if any(k in text for k in ("fast food", "burger", "sandwich", "street food", "rolls", "wraps", "american")):
            return "/images/fast_food.jpg"
        if any(k in text for k in ("pub", "bar", "lounge", "microbrewery", "finger food", "bbq", "kebab", "continental")):
            return "/images/pub_bar_dining.jpg"
        if "north indian" in text:
            return "/images/north_indian.jpg" if variant == 0 else "/images/pub_bar_dining.jpg"
    pool = ("/images/north_indian.jpg", "/images/pub_bar_dining.jpg", "/images/biryani_mughlai.jpg", "/images/cafe_dessert.jpg")
    return pool[sum(ord(ch) for ch in restaurant_key) % len(pool)]


def build_restaurants_catalog(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-restaurant metadata catalog from ALL cleaned reviews."""
    if reviews_df.empty:
        return pd.DataFrame()

    work = reviews_df.copy()
    work["_has_hygiene"] = work["review_text"].str.contains(HYGIENE_KEYWORDS_RE, regex=True)

    catalog = (
        work.groupby("restaurant_key", as_index=False)
        .agg(
            restaurant_id=("restaurant_id", "first"),
            restaurant_name=("restaurant_name", "first"),
            city=("city", "first"),
            address=("address", "first"),
            cuisines=("cuisines", "first"),
            rest_type=("rest_type", "first"),
            overall_rating=("overall_rating", "first"),
            votes=("votes", "max"),
            review_count=("review_id", "count"),
            hygiene_mention_count=("_has_hygiene", "sum"),
            sample_review=("review_text", "first"),
            url=("url", "first"),
            source=("source", "first"),
        )
        .sort_values(by=["review_count", "votes", "restaurant_name"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    catalog["image"] = catalog.apply(
        lambda row: assign_restaurant_image(str(row["cuisines"]), str(row["rest_type"]), str(row["restaurant_key"])),
        axis=1,
    )
    return catalog


def run_phase1(
    csv_path: Path = RAW_CSV_PATH,
    out_path: Path = OUT_PARQUET_PATH,
    restaurants_path: Path = OUT_RESTAURANTS_PATH,
    stats_path: Path = OUT_STATS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Execute complete Phase 1 ingestion across ALL valid rows in data/zomato.csv."""
    reviews_df, stats = unpack_zomato_reviews(csv_path)
    restaurants_df = build_restaurants_catalog(reviews_df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    reviews_df.to_parquet(out_path, index=False)
    restaurants_df.to_parquet(restaurants_path, index=False)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return reviews_df, restaurants_df, stats


if __name__ == "__main__":
    final_df, catalog_df, report = run_phase1()
    print("=== Complete Phase 1 Ingestion Report ===")
    for k, v in report.items():
        print(f"{k}: {v}")
    udupi_rows = final_df[final_df["restaurant_key"] == "udupi ruchi"]
    print(f"udupi_ruchi_exists: {not udupi_rows.empty} (reviews={len(udupi_rows)})")
    print(f"restaurants_catalog_rows: {len(catalog_df)}")
