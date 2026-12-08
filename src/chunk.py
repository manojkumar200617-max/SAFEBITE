"""Phase 2: Chunk ALL cleaned reviews into self-contained segments with full metadata."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

CLEAN_PARQUET_PATH = Path("data/processed/reviews_clean.parquet")
CHUNKS_PARQUET_PATH = Path("data/processed/chunks.parquet")
MAX_WORDS_PER_CHUNK = 300
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_long_review(text: str, max_words: int = MAX_WORDS_PER_CHUNK) -> list[str]:
    """Keep reviews <= max_words intact; split longer reviews by sentence with 1-sentence overlap."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        overlap = 30
        step = max(1, max_words - overlap)
        return [" ".join(words[i : i + max_words]) for i in range(0, len(words), step)]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sent_words = len(sentence.split())
        if current and current_words + sent_words > max_words:
            chunks.append(" ".join(current))
            last_sentence = current[-1]
            if len(last_sentence.split()) < max_words // 2:
                current = [last_sentence, sentence]
                current_words = len(last_sentence.split()) + sent_words
            else:
                current = [sentence]
                current_words = sent_words
        else:
            current.append(sentence)
            current_words += sent_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(df: pd.DataFrame) -> pd.DataFrame:
    """Transform cleaned reviews dataframe into chunk rows preserving full metadata."""
    records: list[dict[str, object]] = []
    for row in df.to_dict(orient="records"):
        parts = split_long_review(str(row["review_text"]))
        for idx, chunk_text in enumerate(parts):
            records.append(
                {
                    "chunk_id": f"{row['review_id']}_{idx}",
                    "chunk_index": idx,
                    "chunk_text": chunk_text,
                    "review_id": str(row["review_id"]),
                    "restaurant_id": str(row["restaurant_id"]),
                    "restaurant_key": str(row["restaurant_key"]),
                    "restaurant_name": str(row["restaurant_name"]),
                    "rating": str(row["rating"]),
                    "date": str(row["date"]),
                    "city": str(row.get("city", "Unknown")),
                    "cuisines": str(row.get("cuisines", "Unknown")),
                    "source": str(row["source"]),
                }
            )
    return pd.DataFrame.from_records(records)


def run_phase2(
    in_path: Path = CLEAN_PARQUET_PATH,
    out_path: Path = CHUNKS_PARQUET_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run Phase 2 chunking across ALL reviews and save data/processed/chunks.parquet."""
    reviews_df = pd.read_parquet(in_path)
    chunks_df = build_chunks(reviews_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_df.to_parquet(out_path, index=False)

    required_cols = [
        "review_id",
        "restaurant_id",
        "restaurant_key",
        "restaurant_name",
        "rating",
        "date",
        "source",
        "chunk_text",
    ]
    null_counts = int(chunks_df[required_cols].isna().sum().sum())
    stats = {
        "input_reviews": len(reviews_df),
        "output_chunks": len(chunks_df),
        "restaurants": int(chunks_df["restaurant_key"].nunique()) if not chunks_df.empty else 0,
        "required_metadata_nulls": null_counts,
    }
    return chunks_df, stats


if __name__ == "__main__":
    chunks, report = run_phase2()
    print("=== Complete Phase 2 Chunking Report ===")
    for k, v in report.items():
        print(f"{k}: {v}")
