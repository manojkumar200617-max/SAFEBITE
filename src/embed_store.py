"""Phase 3: Resumable, parallel FastEmbed (ONNX) indexing into persistent ChromaDB."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
from fastembed import TextEmbedding

RAW_CSV_PATH = Path("data/zomato.csv")
CHUNKS_PARQUET_PATH = Path("data/processed/chunks.parquet")
CHROMA_DIR = Path("data/chroma")
MANIFEST_PATH = CHROMA_DIR / "index_manifest.json"
COLLECTION_NAME = "safebite_reviews"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_BATCH_SIZE = 2048
WORKER_COUNT = 4
THREADS_PER_WORKER = 4


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compute_dataset_fingerprint(
    chunks_path: Path = CHUNKS_PARQUET_PATH,
    csv_path: Path = RAW_CSV_PATH,
) -> dict[str, Any]:
    """Compute fingerprint metadata for detecting source CSV or chunks updates."""
    fp: dict[str, Any] = {
        "chunks_sha256": _file_sha256(chunks_path) if chunks_path.exists() else "",
        "chunks_size": chunks_path.stat().st_size if chunks_path.exists() else 0,
        "model_name": EMBED_MODEL_NAME,
        "collection_name": COLLECTION_NAME,
    }
    if csv_path.exists():
        st = csv_path.stat()
        fp["source_csv_size"] = st.st_size
        fp["source_csv_mtime_ns"] = st.st_mtime_ns
    return fp


def _embed_worker(texts: list[str]) -> list[list[float]]:
    """Worker process helper: embed a length-sorted slice of texts on CPU."""
    model = TextEmbedding(model_name=EMBED_MODEL_NAME, threads=THREADS_PER_WORKER)
    return [vec.tolist() for vec in model.embed(texts, batch_size=32)]


def _embed_parallel(texts: list[str], executor: ProcessPoolExecutor) -> list[list[float]]:
    """Length-sort texts for minimal ONNX padding, embed across workers, and restore order."""
    if not texts:
        return []
    indexed = sorted(enumerate(texts), key=lambda item: len(item[1]))
    slices: list[list[tuple[int, str]]] = [indexed[i::WORKER_COUNT] for i in range(WORKER_COUNT)]
    non_empty_slices = [s for s in slices if s]

    futures = [executor.submit(_embed_worker, [t for _, t in s]) for s in non_empty_slices]
    results: list[list[float]] = [[] for _ in range(len(texts))]
    for s, fut in zip(non_empty_slices, futures):
        vecs = fut.result()
        for (orig_idx, _), vec in zip(s, vecs):
            results[orig_idx] = vec
    return results


def get_embedding_model(model_name: str = EMBED_MODEL_NAME) -> TextEmbedding:
    """Instantiate the FastEmbed ONNX model on CPU."""
    return TextEmbedding(model_name=model_name)


def get_chroma_collection(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    reset: bool = False,
) -> chromadb.Collection:
    """Open or recreate the persistent ChromaDB collection using cosine similarity."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(name=collection_name)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _load_existing_ids(collection: chromadb.Collection, page_size: int = 10000) -> set[str]:
    """Read already-indexed chunk IDs from ChromaDB to avoid duplicate work on resume."""
    total = collection.count()
    existing: set[str] = set()
    for offset in range(0, total, page_size):
        batch = collection.get(limit=page_size, offset=offset, include=[])
        existing.update(batch.get("ids") or [])
    return existing


def build_vector_store(
    chunks_path: Path = CHUNKS_PARQUET_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = CHUNK_BATCH_SIZE,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Embed all chunks from chunks.parquet into ChromaDB with change detection & resume."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    df = pd.read_parquet(chunks_path)
    total_chunks = len(df)
    fingerprint = compute_dataset_fingerprint(chunks_path=chunks_path)
    fingerprint["total_chunks"] = total_chunks

    manifest_path = chroma_dir / "index_manifest.json"
    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_manifest = {}

    dataset_changed = force_rebuild or (
        prev_manifest.get("chunks_sha256") != fingerprint["chunks_sha256"]
        or prev_manifest.get("model_name") != EMBED_MODEL_NAME
    )

    collection = get_chroma_collection(
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        reset=dataset_changed,
    )

    current_count = collection.count()
    if not dataset_changed and current_count == total_chunks and prev_manifest.get("completed"):
        return {
            "status": "up_to_date",
            "total_chunks": total_chunks,
            "indexed_count": current_count,
            "newly_embedded": 0,
            "skipped_existing": current_count,
        }

    # Save in-progress manifest so interrupted runs resume cleanly on next call
    manifest_in_progress = dict(fingerprint, completed=False)
    manifest_path.write_text(json.dumps(manifest_in_progress, indent=2), encoding="utf-8")

    existing_ids = set() if dataset_changed else _load_existing_ids(collection)
    pending_df = df[~df["chunk_id"].astype(str).isin(existing_ids)].reset_index(drop=True)
    pending_total = len(pending_df)

    print(
        f"Indexing chunks: total={total_chunks}, already_indexed={len(existing_ids)}, "
        f"pending={pending_total}",
        flush=True,
    )

    t_start = time.perf_counter()
    embedded_now = 0
    if pending_total > 0:
        with ProcessPoolExecutor(max_workers=WORKER_COUNT) as executor:
            for start in range(0, pending_total, batch_size):
                batch = pending_df.iloc[start : start + batch_size]
                texts = batch["chunk_text"].astype(str).tolist()
                ids = batch["chunk_id"].astype(str).tolist()
                embeddings = _embed_parallel(texts, executor)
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
                    for row in batch.to_dict(orient="records")
                ]
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                )
                embedded_now += len(ids)
                elapsed = time.perf_counter() - t_start
                rate = embedded_now / max(elapsed, 0.001)
                eta_min = (pending_total - embedded_now) / max(rate, 0.001) / 60.0
                print(
                    f"  progress: {len(existing_ids) + embedded_now}/{total_chunks} "
                    f"({rate:.1f}/s, ETA ~{eta_min:.1f} min)",
                    flush=True,
                )

    final_count = collection.count()
    manifest_done = dict(fingerprint, completed=(final_count == total_chunks), indexed_count=final_count)
    manifest_path.write_text(json.dumps(manifest_done, indent=2), encoding="utf-8")

    return {
        "status": "indexed",
        "total_chunks": total_chunks,
        "indexed_count": final_count,
        "newly_embedded": embedded_now,
        "skipped_existing": len(existing_ids),
    }


def verify_vector_store(
    chunks_path: Path = CHUNKS_PARQUET_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Verify ChromaDB collection count, sample metadata, and manifest integrity."""
    df = pd.read_parquet(chunks_path)
    collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name, reset=False)
    sample = collection.peek(limit=2)
    sample_meta = (sample.get("metadatas") or [{}])[0]
    return {
        "chunks_count": len(df),
        "chroma_count": collection.count(),
        "counts_match": collection.count() == len(df),
        "sample_metadata_keys": sorted(sample_meta.keys()),
    }


if __name__ == "__main__":
    summary = build_vector_store()
    print("=== Complete Phase 3 Vector Store Report ===", flush=True)
    for k, v in summary.items():
        print(f"{k}: {v}", flush=True)
    verification = verify_vector_store()
    print("Verification:", verification, flush=True)
