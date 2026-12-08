"""Original exact-cosine search and version cutoffs, adapted to an explicit ticker.

Calendar/forecaster integration is outside this public extract.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
import unicodedata

import numpy as np

from .source import PIT_STATUS
from .store import checked_vector, deserialize, open_index, timestamp


@dataclass(frozen=True)
class ArticleEmbedding:
    metadata: dict
    normalized_embedding: np.ndarray


SELECT = """
SELECT a.*,v.vector,v.token_count,v.chunk_count
FROM articles a JOIN vectors v ON a.text_hash=v.text_hash AND a.source_status='ELIGIBLE'
"""
VERSION_ORDER = {
    "published_proxy": "a.version_observed_at ASC NULLS LAST,a.version_id ASC",
    "observed": "a.version_observed_at DESC NULLS LAST,a.version_id DESC",
}


class NewsEmbeddingIndex:
    def __init__(self, index_path, *, ticker, encoder=None):
        self.path = Path(index_path).resolve(strict=True)
        with open_index(self.path) as db:
            self.identity = json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
            self.namespace = db.execute("SELECT value FROM metadata WHERE key='namespace'").fetchone()[0]
        self.encoder = encoder
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("An explicit ticker is required")
        self.ticker = ticker.strip().upper()
        if encoder is not None:
            reference = self.identity["encoder"]
            # CPU/CUDA/MPS can query the same verified checkpoint, without
            # mixing their stored vectors or silently switching model revisions.
            for key in ("embedding_model", "model_revision", "tokenizer_revision",
                        "pooling", "normalization", "chunking", "chunk_aggregation",
                        "query_instruction"):
                if encoder.spec.get(key) != reference.get(key):
                    raise ValueError(f"Text-query encoder differs from the stored index at {key}")

    @staticmethod
    def _conditions(ticker, start_time, end_time, as_of, availability):
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("An explicit ticker is required")
        ticker = ticker.strip().upper()
        if availability not in ("published_proxy", "observed"):
            raise ValueError("availability must be published_proxy or observed")
        cutoff = timestamp(as_of) if as_of is not None else None
        if availability == "observed" and cutoff is None:
            raise ValueError("Observed-time availability requires as_of")
        clauses = ["a.ticker=?", "a.published_at IS NOT NULL"]
        args = [ticker]
        if start_time is not None:
            clauses.append("a.published_at>?")
            args.append(timestamp(start_time))
        if end_time is not None or cutoff is not None:
            end = timestamp(end_time) if end_time is not None else cutoff
            clauses.append("a.published_at<=?")
            args.append(min(end, cutoff) if cutoff else end)
        if availability == "observed":
            clauses += ["a.version_observed_at<=?", "a.ticker_associated_at<=?",
                        "json_extract(a.provenance,'$.first_seen_at')<=?"]
            args += [cutoff, cutoff, cutoff]
        return clauses, args

    def _metadata(self, row):
        metadata = json.loads(row["provenance"])
        model = self.identity["encoder"]
        return {
            **metadata, "article_id": row["article_id"], "article_version_id": row["version_id"],
            "ticker": row["ticker"], "published_at": row["published_at"],
            "embedding_model": model["embedding_model"], "model_revision": model["model_revision"],
            "embedding_dimension": self.identity["dimension"], "namespace": self.namespace,
            "token_count": row["token_count"], "chunk_count": row["chunk_count"],
            "processing_status": "OK", "truncated": False,
        }

    def _article(self, row):
        return ArticleEmbedding(self._metadata(row), deserialize(row["vector"]))

    def get_article_embedding(self, article_id, version_id):
        with open_index(self.path) as db:
            row = db.execute(SELECT + " WHERE a.article_id=? AND a.version_id=? AND a.ticker=?", (article_id, version_id, self.ticker)).fetchone()
            return self._article(row) if row else None

    def get_embeddings_for_window(self, ticker, start_time, end_time, as_of=None, *,
                                  availability="observed") -> Iterator[ArticleEmbedding]:
        """Return every version in (start_time, min(end_time, as_of)]."""
        clauses, args = self._conditions(ticker, start_time, end_time, as_of, availability)
        with open_index(self.path) as db:
            sql = SELECT + " WHERE " + " AND ".join(clauses) + " ORDER BY a.published_at,a.article_id,a.version_id"
            for row in db.execute(sql, args):
                yield self._article(row)

    def _search(self, vector, top_k, as_of, availability, start_time=None, exclude=None,
                distinct_articles=True):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        vector = checked_vector(vector)
        clauses, args = self._conditions(self.ticker, start_time, None, as_of, availability)
        if exclude is not None:
            clauses.append("a.article_id<>?")
            args.append(exclude)
        where = " AND ".join(clauses)
        with open_index(self.path) as db:
            if distinct_articles:
                sql = f"""
                    WITH ranked AS (
                        SELECT a.article_id,a.version_id,a.text_hash,a.source_status,
                               ROW_NUMBER() OVER (
                                   PARTITION BY a.article_id ORDER BY {VERSION_ORDER[availability]}
                               ) AS version_rank
                        FROM articles a WHERE {where}
                    )
                    SELECT a.article_id,a.version_id,v.vector
                    FROM ranked a JOIN vectors v ON a.text_hash=v.text_hash AND a.source_status='ELIGIBLE'
                    WHERE a.version_rank=1
                """
            else:
                sql = (
                    "SELECT a.article_id,a.version_id,v.vector FROM articles a JOIN vectors v "
                    "ON a.text_hash=v.text_hash AND a.source_status='ELIGIBLE' WHERE " + where
                )
            cursor = db.execute(sql, args)

            def candidates():
                while batch := cursor.fetchmany(2048):
                    matrix = np.vstack([deserialize(row["vector"]) for row in batch])
                    scores = np.clip(matrix @ vector, -1.0, 1.0)
                    for row, score in zip(batch, scores, strict=True):
                        yield -float(score), row["article_id"], row["version_id"]

            matches = []
            for negative_score, article_id, version_id in heapq.nsmallest(top_k, candidates()):
                row = db.execute(SELECT + " WHERE a.article_id=? AND a.version_id=?",
                                 (article_id, version_id)).fetchone()
                matches.append({**self._metadata(row), "similarity": -negative_score,
                                "availability": availability, "as_of": timestamp(as_of) if as_of is not None else None,
                                "pit_verified": False})
            return matches

    def search_similar_articles(self, article_id, top_k, as_of=None, *, version_id=None,
                                availability="observed", distinct_articles=True):
        clauses, args = self._conditions(self.ticker, None, None, as_of, availability)
        clauses.append("a.article_id=?")
        args.append(article_id)
        if version_id is not None:
            clauses.append("a.version_id=?")
            args.append(version_id)
        # With only a publication proxy, use the earliest archived version
        # of a UUID by default. Explicit version selection remains available.
        with open_index(self.path) as db:
            query_row = db.execute(
                "SELECT a.article_id,a.version_id FROM articles a WHERE " + " AND ".join(clauses)
                + f" ORDER BY {VERSION_ORDER[availability]} LIMIT 1",
                args,
            ).fetchone()
            if query_row is None:
                raise LookupError("No qualifying query article exists at this cutoff")
            row = db.execute(SELECT + " WHERE a.article_id=? AND a.version_id=?", tuple(query_row)).fetchone()
            if row is None:
                raise LookupError("The qualifying query version has no usable embedding")
        return self._search(deserialize(row["vector"]), top_k, as_of, availability,
                            exclude=article_id, distinct_articles=distinct_articles)

    def search_by_text(self, query, top_k, as_of=None, *, availability="observed",
                       start_time=None, distinct_articles=True):
        if self.encoder is None:
            raise ValueError("search_by_text requires a compatible encoder")
        text = " ".join(unicodedata.normalize("NFC", query).split())
        if not text:
            raise ValueError("Query text is empty")
        value = self.encoder.encode([text], batch_size=1)[0]
        return self._search(value.vector, top_k, as_of, availability, start_time=start_time,
                            distinct_articles=distinct_articles)
