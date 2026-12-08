"""Independent, entirely invented semantic-index contracts; no learned-model benchmark."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sqlite3
import unittest
from unittest.mock import patch
import numpy as np

from financial_news_asof.semantic import BGEEncoder, FakeEncoder, NewsEmbeddingIndex, prepare_article, run_records
from financial_news_asof.semantic.encoder import _unit_vectors, EMBEDDING_DIMENSION
from financial_news_asof.semantic.source import DEFAULT_TEXT_POLICY, BODY_TEXT_POLICY
from financial_news_asof.semantic.store import EmbeddingStore, checked_vector, open_index
from financial_news_asof.semantic.pipeline import single_writer, encode_with_recovery


def version(article_id="a", number=1, ticker="DEMO", **changes):
    fields = dict(published_at="2025-01-01T09:00:00Z", first_seen_at="2025-01-02T10:00:00Z",
                  version_observed_at="2025-01-02T10:00:00Z", ticker_associated_at="2025-01-02T10:00:00Z",
                  title="Synthetic solar battery", description="Invented energy research")
    fields.update(changes)
    return prepare_article(article_id, number, ticker, **fields)


class TokenizerFixture:
    def __call__(self, texts, **options):
        self.options = options
        return {"input_ids": [list(range(len(text.split()))) for text in texts]}


class ChunkFixture(BGEEncoder):
    """Exercise original BGE encode/chunk scheduling with no Torch/model/tokenizer files."""
    def __init__(self):
        self.device = SimpleNamespace(type="cpu")
        self.tokenizer = TokenizerFixture()
        self.content_tokens, self.max_tokens = 510, 512
        self.seen = []

    def _chunk_vectors(self, chunks, padded_length=None, padded_rows=None):
        self.seen.extend(chunks)
        matrix = np.zeros((len(chunks), EMBEDDING_DIMENSION), dtype=np.float32)
        for i, ids in enumerate(chunks):
            matrix[i, 0 if len(ids) == 510 else 1] = 1
        return matrix


class EncoderContracts(unittest.TestCase):
    def test_float32_normalization_and_invalid_vectors(self):
        result = _unit_vectors(np.asarray([[3, 4]], dtype=np.float64))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, [[0.6, 0.8]], atol=1e-7)
        for bad in [np.zeros(3), np.array([np.nan, 1]), np.array([np.inf, 1])]:
            with self.assertRaises(ValueError): _unit_vectors(bad)
        for bad in [np.zeros(768), np.ones(768), np.ones(7)]:
            with self.assertRaises(ValueError): checked_vector(bad)

    def test_long_document_preserves_every_token_without_overlap(self):
        encoder = ChunkFixture()
        result = encoder.encode(["word " * 1023], batch_size=2)[0]
        self.assertEqual((result.token_count, result.chunk_count), (1023, 3))
        self.assertEqual(sorted(token for chunk in encoder.seen for token in chunk), list(range(1023)))
        self.assertEqual(sorted(map(len, encoder.seen)), [3, 510, 510])
        self.assertFalse(encoder.tokenizer.options["truncation"])
        self.assertFalse(encoder.tokenizer.options["add_special_tokens"])

    def test_token_weighted_aggregation_and_original_article_order(self):
        encoder = ChunkFixture()
        long, short = encoder.encode(["word " * 512, "word " * 3], batch_size=1)
        expected = np.zeros(768); expected[:2] = [510, 2]; expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(long.vector, expected, atol=1e-7)
        self.assertEqual(short.vector[1], 1)
        self.assertEqual((long.chunk_count, short.chunk_count), (2, 1))

    def test_local_bge_snapshot_is_explicit_and_never_downloaded(self):
        with patch("socket.create_connection", side_effect=AssertionError("Network forbidden")):
            with self.assertRaisesRegex(ValueError, "does not download"):
                BGEEncoder()

    def test_batch_memory_recovery_halves_batch_size(self):
        class MemoryFixture(FakeEncoder):
            sizes = []
            def encode(self, texts, batch_size=32):
                self.sizes.append(batch_size)
                if batch_size > 1: raise MemoryError("synthetic out of memory")
                return super().encode(texts, batch_size)
        encoder = MemoryFixture()
        rows = [{"text_hash": "fixture-a", "text": "solar"}, {"text_hash": "fixture-b", "text": "rail"}]
        results, failed = encode_with_recovery(encoder, rows, 4, 0, lambda *a, **k: None)
        self.assertEqual(encoder.sizes, [4, 2, 1])
        self.assertEqual((len(results), failed), (2, []))


class SemanticContracts(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.encoder = FakeEncoder()
        self.network = patch("requests.sessions.Session.request", side_effect=AssertionError("Real HTTP forbidden"))
        self.network.start()

    def tearDown(self):
        self.network.stop(); self.temp.cleanup()

    def build(self, records, encoder=None):
        encoder = encoder or self.encoder
        manifest, report = run_records(records, self.root, encoder, retries=0,
                                       checkpoint_size=2, source_id="synthetic-test")
        return NewsEmbeddingIndex(manifest.parent / report["index"], ticker="DEMO", encoder=encoder), report

    def test_text_preparation_preserves_facts_and_normalizes_unicode_whitespace(self):
        item = version(title=" Cafe\u0301  Not 12.5% ", description="  No\nchange ", snippet="unused")
        self.assertEqual(item.text, "Café Not 12.5%\n\nNo change")
        self.assertEqual(item.text_fields, ("title", "description"))
        body = version(description="summary", body="Body text", text_policy=BODY_TEXT_POLICY)
        self.assertEqual(body.text_fields, ("title", "body"))

    def test_exact_text_reuse_keeps_all_versions_and_resumes_without_reencoding(self):
        records = [version(), version("b"), version("a", 2)]
        index, report = self.build(records)
        self.assertEqual((report["article_versions"], report["unique_vectors"], report["reused_exact_text_versions"]), (3, 1, 2))
        self.assertEqual(self.encoder.encoded_texts, 1)
        self.build(records)
        self.assertEqual(self.encoder.encoded_texts, 1)
        self.assertIsNotNone(index.get_article_embedding("a", 2))

    def test_observed_cutoff_preserves_old_version_then_selects_correction(self):
        corrected = version("a", 2, title="Synthetic rail schedule", version_observed_at="2025-01-04T10:00:00Z")
        index, _ = self.build([version(), corrected, version("b")])
        old = index.search_by_text("solar", 9, "2025-01-03T00:00:00Z")
        new = index.search_by_text("solar", 9, "2025-01-05T00:00:00Z")
        self.assertEqual({x["article_id"]: x["article_version_id"] for x in old}, {"a": 1, "b": 1})
        self.assertEqual({x["article_id"]: x["article_version_id"] for x in new}, {"a": 2, "b": 1})

    def test_publication_proxy_is_explicit_and_never_pit_verified(self):
        index, _ = self.build([version()])
        cutoff = "2025-01-01T12:00:00Z"
        self.assertEqual(index.search_by_text("solar", 3, cutoff), [])
        proxy = index.search_by_text("solar", 3, cutoff, availability="published_proxy")
        self.assertEqual(len(proxy), 1)
        self.assertEqual(proxy[0]["availability"], "published_proxy")
        self.assertFalse(proxy[0]["pit_verified"])
        self.assertEqual(proxy[0]["pit_status"], "RETROSPECTIVE_PIT_UNVERIFIED")

    def test_ticker_publication_window_and_exclusion_filters(self):
        rows = [version(), version("b", published_at="2025-01-01T10:00:00Z"),
                version("other", ticker="OTHER"), version("future", published_at="2025-02-01T00:00:00Z")]
        index, _ = self.build(rows)
        matches = index.search_by_text("solar", 9, "2025-01-03T00:00:00Z")
        self.assertEqual({x["article_id"] for x in matches}, {"a", "b"})
        selected = list(index.get_embeddings_for_window("DEMO", "2025-01-01T09:00:00Z", "2025-01-01T10:00:00Z", "2025-01-03T00:00:00Z"))
        self.assertEqual([x.metadata["article_id"] for x in selected], ["b"])
        similar = index.search_similar_articles("a", 9, "2025-01-03T00:00:00Z")
        self.assertEqual([x["article_id"] for x in similar], ["b"])
        self.assertIsNone(index.get_article_embedding("other", 1))

    def test_missing_observation_evidence_is_conservatively_excluded(self):
        rows = [version(), version("missing-observed", version_observed_at=None),
                version("missing-seen", first_seen_at=None), version("missing-association", ticker_associated_at=None)]
        index, _ = self.build(rows)
        matches = index.search_by_text("solar", 9, "2025-01-03T00:00:00Z")
        self.assertEqual([x["article_id"] for x in matches], ["a"])

    def test_unusable_latest_version_does_not_fall_back_to_older_embedding(self):
        empty = version("a", 2, title=None, description=None, version_observed_at="2025-01-04T00:00:00Z")
        index, report = self.build([version(), empty])
        self.assertEqual(report["versions_by_status"]["SKIPPED_EMPTY_TEXT"], 1)
        self.assertEqual(index.search_by_text("solar", 9, "2025-01-05T00:00:00Z"), [])

    def test_cutoffs_encoder_identity_and_invalid_publication(self):
        index, report = self.build([version(), version("invalid", published_at="not-a-time")])
        self.assertEqual(report["versions_by_status"]["SKIPPED_INVALID_PUBLICATION"], 1)
        for cutoff in [None, "2025-01-03T00:00:00"]:
            with self.assertRaises(ValueError): index.search_by_text("solar", 2, cutoff)
        with self.assertRaises(ValueError): index.search_by_text("solar", 0, "2025-01-03T00:00:00Z")
        with self.assertRaises(ValueError): index.search_by_text(" ", 1, "2025-01-03T00:00:00Z")
        other = FakeEncoder(); other.spec["model_revision"] = "different"
        with self.assertRaises(ValueError): NewsEmbeddingIndex(index.path, ticker="DEMO", encoder=other)

    def test_immutable_version_cannot_backdate_observation_or_change_ticker(self):
        with EmbeddingStore(self.root, self.encoder.spec, DEFAULT_TEXT_POLICY) as store:
            original = version(); store.register([original])
            # Equivalent offset forms must be canonicalized before JSON time filtering.
            store.register([replace(original, first_seen_at="2025-01-02T11:00:00+01:00",
                                    version_observed_at="2025-01-02T11:00:00+01:00")])
            for changed in [replace(original, version_observed_at="2024-01-01T00:00:00.000000Z"),
                            replace(original, ticker="OTHER"), replace(original, first_seen_at=None)]:
                with self.assertRaises(ValueError): store.register([changed])

    def test_failed_input_checkpoint_recovers_only_failed_work(self):
        class FailureFixture(FakeEncoder):
            def encode(self, texts, batch_size=32):
                if any("failword" in text for text in texts): raise ValueError("synthetic failure")
                return super().encode(texts, batch_size)
        records = [version(), version("b", title="failword rail", description=None)]
        _, first = self.build(records, FailureFixture())
        self.assertEqual(first["status"], "INCOMPLETE_FAILURES")
        self.assertEqual(first["unique_vectors"], 1)
        _, second = self.build(records)
        self.assertEqual(second["status"], "COMPLETE")
        self.assertEqual(self.encoder.encoded_texts, 1)

    def test_refuses_unrelated_database_and_active_namespace_writer(self):
        path = self.root / "unrelated.sqlite3"
        with sqlite3.connect(path) as db: db.execute("CREATE TABLE untouched(value TEXT)")
        with self.assertRaises(ValueError):
            with open_index(path): pass
        with single_writer(self.root):
            with self.assertRaises(RuntimeError):
                with single_writer(self.root): pass

    def test_reused_namespace_requires_cumulative_source_and_matching_text_policy(self):
        rows = [version(), version("b")]
        self.build(rows)
        with self.assertRaises(ValueError): self.build(rows[:1])
        with self.assertRaises(ValueError): self.build([version(text_policy=BODY_TEXT_POLICY)])


if __name__ == "__main__":
    unittest.main()
