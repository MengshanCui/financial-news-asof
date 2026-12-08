"""A versioned SQLite index with transactional float32 vector checkpoints."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sqlite3

import numpy as np


DIMENSION = 768
INDEX_NAME = "index.sqlite3"
SCHEMA_VERSION = 1
APPLICATION_ID = 0x464E534D
SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE articles (
    article_id TEXT NOT NULL, version_id INTEGER NOT NULL, ticker TEXT NOT NULL,
    published_at TEXT, version_observed_at TEXT, ticker_associated_at TEXT,
    text_hash TEXT, source_status TEXT NOT NULL, provenance TEXT NOT NULL,
    PRIMARY KEY(article_id, version_id)
);
CREATE INDEX articles_window ON articles(ticker, published_at, article_id, version_id);
CREATE INDEX articles_text ON articles(text_hash) WHERE source_status='ELIGIBLE';
CREATE TABLE inputs (
    text_hash TEXT PRIMARY KEY, text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK(status IN ('PENDING','OK','FAILED')),
    attempts INTEGER NOT NULL DEFAULT 0, last_run TEXT, error TEXT
);
CREATE TABLE vectors (
    text_hash TEXT PRIMARY KEY REFERENCES inputs(text_hash),
    vector BLOB NOT NULL CHECK(length(vector)=3072),
    token_count INTEGER NOT NULL CHECK(token_count > 0),
    chunk_count INTEGER NOT NULL CHECK(chunk_count > 0)
);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT,
    phase TEXT NOT NULL, details TEXT NOT NULL
);
"""


def now():
    return timestamp(datetime.now(timezone.utc))


def timestamp(value):
    """A stable, UTC, microsecond-precision sortable timestamp."""
    if not isinstance(value, datetime):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def identity(encoder_spec, text_policy):
    spec = {
        "schema_version": SCHEMA_VERSION, "encoder": encoder_spec,
        "text_field_policy": text_policy, "vector_storage": "little_endian_float32",
        "dimension": DIMENSION,
    }
    return "semantic-v1-" + sha256(canonical(spec).encode()).hexdigest()[:24], spec


def checked_vector(vector):
    vector = np.asarray(vector, dtype="<f4")
    if vector.shape != (DIMENSION,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite 768-dimensional vector")
    if not np.isclose(np.linalg.norm(vector), 1.0, atol=2e-5, rtol=0):
        raise ValueError("Expected a nonzero unit-norm vector")
    return vector


def deserialize(blob):
    return np.frombuffer(blob, dtype="<f4")


def _verify_index(db):
    if db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
        raise ValueError("The selected database is not a financial-news-asof semantic index")
    if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
        raise ValueError("Unsupported embedding index schema")


@contextmanager
def open_index(path):
    path = Path(path).resolve(strict=True)
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        _verify_index(db)
        db.execute("PRAGMA query_only=ON")
        with db:
            db.execute("BEGIN")
            yield db
    finally:
        db.close()


class EmbeddingStore:
    def __init__(self, root, encoder_spec, text_policy):
        self.namespace, self.spec = identity(encoder_spec, text_policy)
        self.directory = Path(root).resolve() / self.namespace
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / INDEX_NAME
        if self.path.exists():
            with open_index(self.path):
                pass
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.row_factory = sqlite3.Row
        try:
            if not self.db.execute("PRAGMA application_id").fetchone()[0]:
                self.db.executescript(
                    f"BEGIN IMMEDIATE; PRAGMA application_id={APPLICATION_ID};"
                    f"PRAGMA user_version={SCHEMA_VERSION};" + SCHEMA
                )
                self.db.execute("INSERT INTO metadata VALUES ('identity', ?)", (canonical(self.spec),))
                self.db.execute("INSERT INTO metadata VALUES ('namespace', ?)", (self.namespace,))
                self.db.commit()
            _verify_index(self.db)
            stored = self.db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if stored is None or stored[0] != canonical(self.spec):
                raise ValueError("Index identity differs from the requested model configuration")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA cache_size=-16384")
            self.db.execute("PRAGMA journal_size_limit=16777216")
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def register(self, batch):
        """Keep every raw version and share work only by exact prepared-text hash."""
        with self.db:
            for item in batch:
                record = asdict(item)
                prepared = record.pop("text")
                key = record["text_hash"]
                status = record.pop("processing_status")
                if status == "ELIGIBLE":
                    if not prepared or sha256(prepared.encode()).hexdigest() != key:
                        raise ValueError("Embedding text does not match its source hash")
                    self.db.execute(
                        "INSERT OR IGNORE INTO inputs(text_hash,text) VALUES (?,?)", (key, prepared)
                    )
                    if self.db.execute("SELECT text FROM inputs WHERE text_hash=?", (key,)).fetchone()[0] != prepared:
                        raise ValueError("Prepared-text hash collision")
                published = timestamp(item.published_at) if item.published_at else None
                observed = timestamp(item.version_observed_at) if item.version_observed_at else None
                first_seen = timestamp(item.first_seen_at) if item.first_seen_at else None
                if not isinstance(item.ticker, str) or not item.ticker.strip():
                    raise ValueError("An explicit ticker is required")
                ticker = item.ticker.strip().upper()
                record.update(published_at=published, version_observed_at=observed,
                              first_seen_at=first_seen, ticker=ticker)
                associated = record.get("ticker_associated_at")
                associated = timestamp(associated) if associated else None
                row = (
                    item.article_id, item.article_version_id, ticker, published, observed,
                    associated, key, status, canonical(record),
                )
                self.db.execute(
                    "INSERT OR IGNORE INTO articles VALUES (?,?,?,?,?,?,?,?,?)", row,
                )
                existing = self.db.execute(
                    "SELECT * FROM articles WHERE article_id=? AND version_id=?", row[:2],
                ).fetchone()
                existing_record = json.loads(existing["provenance"])
                if (existing_record["content_hash"] != item.content_hash
                        or existing["text_hash"] != key or existing["source_status"] != status
                        or existing["published_at"] != published
                        or existing["version_observed_at"] != observed
                        or existing["ticker"] != ticker
                        or existing_record["first_seen_at"] != first_seen):
                    raise ValueError("An archived article version changed its immutable source fields")
                # A later collector observation can improve the association evidence.
                prior_association = existing["ticker_associated_at"]
                associated = min(prior_association, associated) if prior_association and associated else prior_association or associated
                record["ticker_associated_at"] = associated
                provenance = canonical(record)
                self.db.execute(
                    "UPDATE articles SET ticker_associated_at=?,provenance=? "
                    "WHERE article_id=? AND version_id=? AND provenance<>?",
                    (associated, provenance, *row[:2], provenance),
                )

    def next_inputs(self, run_id, size):
        return self.db.execute(
            "SELECT text_hash,text,status FROM inputs WHERE status<>'OK' AND last_run IS NOT ? "
            "ORDER BY rowid LIMIT ?", (run_id, size),
        ).fetchall()

    def save(self, run_id, results, failures):
        """Commit each work unit and its progress together, or neither."""
        with self.db:
            for key, encoding in results:
                vector = checked_vector(encoding.vector)
                self.db.execute(
                    "INSERT INTO vectors VALUES (?,?,?,?)",
                    (key, vector.tobytes(), int(encoding.token_count), int(encoding.chunk_count)),
                )
                self.db.execute(
                    "UPDATE inputs SET status='OK',attempts=attempts+1,last_run=?,error=NULL WHERE text_hash=?",
                    (run_id, key),
                )
            self.db.executemany(
                "UPDATE inputs SET status='FAILED',attempts=attempts+1,last_run=?,error=? WHERE text_hash=?",
                ((run_id, error, key) for key, error in failures),
            )

    def start_run(self, run_id, details):
        with self.db:
            self.db.execute("INSERT INTO runs VALUES (?,?,NULL,'RUNNING',?)", (run_id, now(), canonical(details)))

    def finish_run(self, run_id, phase, details):
        with self.db:
            self.db.execute("UPDATE runs SET ended_at=?,phase=?,details=? WHERE run_id=?",
                            (now(), phase, canonical(details), run_id))

    def stats(self):
        return index_stats(self.db)


def index_stats(db):
    versions, uuids, first, last = db.execute(
        "SELECT COUNT(*),COUNT(DISTINCT article_id),MIN(published_at),MAX(published_at) FROM articles"
    ).fetchone()
    counts = dict(db.execute("""
        SELECT CASE WHEN a.source_status='ELIGIBLE' THEN COALESCE(i.status,'PENDING')
                    ELSE a.source_status END,COUNT(*)
        FROM articles a LEFT JOIN inputs i USING(text_hash) GROUP BY 1
    """))
    inputs = dict(db.execute("SELECT status,COUNT(*) FROM inputs GROUP BY status"))
    return {
        "article_versions": versions, "unique_articles": uuids,
        "first_publication": first, "last_publication": last,
        "versions_by_status": counts, "distinct_inputs_by_status": inputs,
        "successful_versions": counts.get("OK", 0), "unique_vectors": inputs.get("OK", 0),
        "reused_exact_text_versions": counts.get("OK", 0) - inputs.get("OK", 0),
        "multi_chunk_vectors": db.execute("SELECT COUNT(*) FROM vectors WHERE chunk_count>1").fetchone()[0],
    }
