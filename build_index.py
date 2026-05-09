# -*- coding: utf-8 -*-
"""
Step 2: Build Vector Index
===========================
Reads catalog.json, embeds each assessment using
sentence-transformers (free, no API key needed),
and saves a FAISS index + metadata.

Usage:
    pip install sentence-transformers faiss-cpu numpy
    python build_index.py
"""

import json
import numpy as np
import faiss
import pickle
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

CATALOG_FILE = "catalog.json"
INDEX_FILE   = "catalog.faiss"
META_FILE    = "catalog_meta.pkl"

# Free embedding model - no API key needed, runs locally
EMBED_MODEL  = "all-MiniLM-L6-v2"   # fast + good quality, 384 dims


def load_catalog(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    log.info(f"Loaded {len(data)} assessments from {path}")
    return data


def build_index(catalog: list):
    from sentence_transformers import SentenceTransformer

    log.info(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    # Use embed_text field (name + types + levels + description combined)
    texts = [item.get("embed_text") or item.get("name", "") for item in catalog]

    log.info(f"Embedding {len(texts)} assessments...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via dot product
    )
    embeddings = np.array(embeddings, dtype="float32")

    # Build FAISS index (inner product = cosine similarity since normalized)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    log.info(f"FAISS index built: {index.ntotal} vectors, dim={dim}")

    # Save index
    faiss.write_index(index, INDEX_FILE)
    log.info(f"Saved FAISS index to '{INDEX_FILE}'")

    # Save metadata (catalog items in same order as index)
    meta = [
        {
            "name":             item.get("name", ""),
            "url":              item.get("url", ""),
            "test_types":       item.get("test_types", []),
            "test_type_codes":  item.get("test_type_codes", []),
            "job_levels":       item.get("job_levels", []),
            "description":      item.get("description", ""),
            "duration_minutes": item.get("duration_minutes"),
            "remote_testing":   item.get("remote_testing", False),
            "adaptive_irt":     item.get("adaptive_irt", False),
            "embed_text":       item.get("embed_text", ""),
        }
        for item in catalog
    ]
    with open(META_FILE, "wb") as f:
        pickle.dump(meta, f)
    log.info(f"Saved metadata to '{META_FILE}'")

    return index, meta


def test_search(index, meta, query: str, top_k: int = 5):
    """Quick sanity check - search the index with a sample query."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)

    q_vec = model.encode([query], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")

    scores, indices = index.search(q_vec, top_k)

    log.info(f"\nTest search: '{query}'")
    log.info("-" * 50)
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
        item = meta[idx]
        log.info(f"  #{rank}  [{score:.3f}]  {item['name']}")
        log.info(f"         Types: {', '.join(item['test_types'])}")
        log.info(f"         URL:   {item['url']}")


def main():
    catalog = load_catalog(CATALOG_FILE)

    if not catalog:
        log.error("catalog.json is empty! Run shl_scraper.py first.")
        return

    index, meta = build_index(catalog)

    # Sanity checks
    test_search(index, meta, "Java developer mid level technical skills")
    test_search(index, meta, "sales manager personality leadership")
    test_search(index, meta, "graduate cognitive ability reasoning")

    log.info("\nAll done! Files created:")
    log.info(f"  {INDEX_FILE}     <- FAISS vector index")
    log.info(f"  {META_FILE}  <- assessment metadata")
    log.info("\nNext step: run  python main.py  to start the FastAPI server")


if __name__ == "__main__":
    main()
