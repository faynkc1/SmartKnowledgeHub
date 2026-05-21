"""BM25Indexer: builds and queries inverted index with IDF."""

from __future__ import annotations

import json
import math
import os
import pickle

from src.observability.logger import get_logger

_log = get_logger(__name__)

_DB_DIR = os.path.join("data", "db", "bm25")


class BM25Indexer:
    """Builds and persists a BM25 inverted index from chunk term statistics."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self._k1 = k1
        self._b = b
        # term -> {idf, postings: [{chunk_id, tf, doc_length}]}
        self._index: dict = {}
        self._doc_count = 0
        self._avg_doc_length = 0.0
        # chunk_id -> full doc length
        self._doc_lengths: dict[str, int] = {}
        os.makedirs(_DB_DIR, exist_ok=True)

    def build(self, chunk_ids: list[str], sparse_vectors: list[dict[str, float]]) -> None:
        """Build BM25 index from chunk term frequency vectors.

        Args:
            chunk_ids: List of chunk IDs (same order as sparse_vectors).
            sparse_vectors: List of term->TF dicts.
        """
        N = len(chunk_ids)
        total_terms = 0
        term_doc_freq: dict[str, int] = {}

        # First pass: collect document frequencies
        postings: dict[str, list[dict]] = {}
        for cid, tf_dict in zip(chunk_ids, sparse_vectors):
            doc_len = sum(1 for _ in tf_dict)  # number of unique terms
            total_terms += doc_len
            self._doc_lengths[cid] = len(tf_dict)
            for term, tf in tf_dict.items():
                term_doc_freq[term] = term_doc_freq.get(term, 0) + 1
                if term not in postings:
                    postings[term] = []
                postings[term].append({"chunk_id": cid, "tf": tf, "doc_length": doc_len})

        self._doc_count = N
        self._avg_doc_length = total_terms / N if N > 0 else 0.0

        # Second pass: compute IDF and build final index
        self._index = {}
        for term, df in term_doc_freq.items():
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            self._index[term] = {
                "idf": round(idf, 6),
                "postings": postings[term],
            }

        _log.info("BM25Indexer.build: %d docs, %d terms", N, len(self._index))

    def add(self, chunk_ids: list[str], sparse_vectors: list[dict[str, float]]) -> None:
        """Add more chunks to an existing (or empty) BM25 index incrementally.

        Args:
            chunk_ids: List of chunk IDs (same order as sparse_vectors).
            sparse_vectors: List of term->TF dicts.
        """
        N_new = len(chunk_ids)
        total_terms = 0

        # First pass: collect document frequencies from new data
        new_postings: dict[str, list[dict]] = {}
        new_term_df: dict[str, int] = {}
        for cid, tf_dict in zip(chunk_ids, sparse_vectors):
            doc_len = sum(1 for _ in tf_dict)
            total_terms += doc_len
            self._doc_lengths[cid] = len(tf_dict)
            for term, tf in tf_dict.items():
                new_term_df[term] = new_term_df.get(term, 0) + 1
                if term not in new_postings:
                    new_postings[term] = []
                new_postings[term].append({"chunk_id": cid, "tf": tf, "doc_length": doc_len})

        # Merge into existing index
        old_N = self._doc_count
        self._doc_count = old_N + N_new
        total_all_terms = (self._avg_doc_length * old_N) + total_terms
        self._avg_doc_length = total_all_terms / self._doc_count if self._doc_count > 0 else 0.0

        for term, df_add in new_term_df.items():
            if term in self._index:
                self._index[term]["postings"].extend(new_postings[term])
                # Recompute IDF with new document count (approximate: total df = old_df + df_add)
                old_df = len(self._index[term]["postings"]) - len(new_postings[term])
                total_df = old_df + df_add
                idf = math.log((self._doc_count - total_df + 0.5) / (total_df + 0.5) + 1.0)
                self._index[term]["idf"] = round(idf, 6)
            else:
                idf = math.log((self._doc_count - df_add + 0.5) / (df_add + 0.5) + 1.0)
                self._index[term] = {
                    "idf": round(idf, 6),
                    "postings": new_postings[term],
                }

        _log.info("BM25Indexer.add: +%d docs, total=%d docs, %d terms", N_new, self._doc_count, len(self._index))

    def query(self, keywords: list[str], top_k: int = 20) -> list[dict]:
        """Query the BM25 index with a list of keywords.

        Returns:
            List of {chunk_id, score} sorted by descending score.
        """
        scores: dict[str, float] = {}
        for term in keywords:
            entry = self._index.get(term.lower())
            if not entry:
                continue
            idf = entry["idf"]
            for posting in entry["postings"]:
                cid = posting["chunk_id"]
                tf = posting["tf"]
                dl = posting["doc_length"]
                # BM25 score for this term
                numerator = tf * (self._k1 + 1)
                denominator = tf + self._k1 * (1 - self._b + self._b * dl / max(self._avg_doc_length, 1))
                score = idf * numerator / denominator
                scores[cid] = scores.get(cid, 0.0) + score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{"chunk_id": cid, "score": round(s, 6)} for cid, s in ranked[:top_k]]

    def save(self, collection: str = "default") -> str:
        """Persist index to disk. Returns the save path."""
        path = os.path.join(_DB_DIR, f"{collection}.pkl")
        with open(path, "wb") as fh:
            pickle.dump({
                "index": self._index,
                "doc_count": self._doc_count,
                "avg_doc_length": self._avg_doc_length,
                "doc_lengths": self._doc_lengths,
                "k1": self._k1,
                "b": self._b,
            }, fh)
        _log.info("BM25Indexer.save: %s", path)
        return path

    def load(self, collection: str = "default") -> bool:
        """Load index from disk. Returns True if successful."""
        path = os.path.join(_DB_DIR, f"{collection}.pkl")
        if not os.path.exists(path):
            _log.warning("BM25Indexer.load: file not found: %s", path)
            return False
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        self._index = data["index"]
        self._doc_count = data["doc_count"]
        self._avg_doc_length = data["avg_doc_length"]
        self._doc_lengths = data["doc_lengths"]
        self._k1 = data.get("k1", 1.5)
        self._b = data.get("b", 0.75)
        _log.info("BM25Indexer.load: %d docs", self._doc_count)
        return True

    def remove_document(self, chunk_ids: list[str]) -> int:
        """Remove chunk IDs from the index. Returns count of removed postings."""
        removed = 0
        for term, entry in list(self._index.items()):
            before = len(entry["postings"])
            entry["postings"] = [p for p in entry["postings"] if p["chunk_id"] not in chunk_ids]
            after = len(entry["postings"])
            removed += before - after
            if after == 0:
                del self._index[term]
        for cid in chunk_ids:
            self._doc_lengths.pop(cid, None)
        self._doc_count = max(0, self._doc_count - len(chunk_ids))
        return removed
