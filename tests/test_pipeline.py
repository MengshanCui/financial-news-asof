import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import requests
from financial_news_asof import Client, Store, collect, PipelineError
from financial_news_asof.synthetic import START, END, QUERY, DUMMY_TOKEN, Clock, MockSession, Response, article, settings


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "dedicated")
        self.clock = Clock()
        self.env = patch.dict(os.environ, {"MARKETAUX_API_TOKEN": DUMMY_TOKEN})
        self.env.start()
        # Any accidental use of the actual requests transport fails this offline suite.
        self.network = patch("requests.sessions.Session.request", side_effect=AssertionError("Real HTTP forbidden"))
        self.network.start()

    def tearDown(self):
        self.network.stop(); self.env.stop(); self.store.close(); self.temp.cleanup()

    def client(self, session=None, max_requests=3, **changes):
        return Client(self.store, settings(max_requests, **changes), session=session or MockSession(), now=self.clock, sleep=lambda _: None)

    def save(self, items, query="synthetic-demo"):
        payload = {"data": items}
        ref = self.store.raw_save(payload, endpoint="/news/all", params={"symbols": "DEMO"}, observed_at=self.clock())
        self.store.normalize(payload, raw_ref=ref, query_id=query, observed_at=self.clock())
        return ref

    def test_budget_checkpoint_and_resume_revalidate_first_page(self):
        session = MockSession()
        first = collect(self.store, self.client(session, 1), [QUERY], START, END)
        self.assertEqual(first["status"], "PARTIAL")
        self.assertEqual(first["halted_code"], "RUN_BUDGET")
        self.assertEqual(first["jobs"][0]["page"], 2)
        self.clock.advance()
        second = collect(self.store, self.client(session), [QUERY], START, END)
        self.assertEqual(second["status"], "COMPLETE")
        self.assertEqual(session.pages, [1, 1, 2])
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0], 3)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM request_attempts").fetchone()[0], 3)
        again = collect(self.store, self.client(session), [QUERY], START, END)
        self.assertEqual(again["requests_used"], 0)

    def test_versions_use_observation_time_and_preserve_old_asof(self):
        original = article(1)
        self.save([original]); old_cutoff = self.clock()
        self.clock.advance(3600)
        corrected = article(1, "Synthetic later corrected report")
        self.save([corrected], query="synthetic-revision")
        self.assertEqual(self.store.visible_articles("2025-01-02T00:00:00Z"), [])
        self.assertEqual(self.store.visible_articles(old_cutoff)[0]["title"], original["title"])
        latest = self.store.visible_articles(self.clock())[0]
        self.assertEqual(latest["title"], corrected["title"])
        self.assertEqual(latest["query_ids"], ["synthetic-revision"])
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM article_versions").fetchone()[0], 2)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM article_observations").fetchone()[0], 2)

    def test_publication_reconstruction_is_explicitly_unverified(self):
        self.save([article(1)])
        rows = self.store.visible_articles("2025-01-02T00:00:00Z", pit_mode="published_reconstruction")
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["pit_verified"])
        self.assertIn("PIT_UNVERIFIED", rows[0]["quality_flags"])

    def test_same_evidence_identity_retains_query_associations(self):
        ref = self.save([article(1)], query="first")
        payload = self.store.read_raw(ref)["payload"]
        self.store.normalize(payload, raw_ref=ref, query_id="second", observed_at=self.clock())
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM article_versions").fetchone()[0], 1)
        self.assertEqual(self.store.visible_articles(self.clock())[0]["query_ids"], ["second", "first"])
        self.clock.advance(); self.save([article(1)], query="later-observation")
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM article_versions").fetchone()[0], 2)
        self.assertEqual(self.store.visible_articles(self.clock())[0]["query_ids"], ["later-observation"])

    def test_failed_attempt_and_retry_are_both_budgeted(self):
        session = MockSession(responses=[Response({}, 500), Response({"data": []})])
        client = self.client(session, 1, retries=1)
        with self.assertRaises(PipelineError) as caught: client.request("/news/all", {"symbols": "DEMO"})
        self.assertEqual(caught.exception.code, "RUN_BUDGET")
        self.assertEqual(len(session.pages), 1)
        row = self.store.db.execute("SELECT status,http_status FROM request_attempts").fetchone()
        self.assertEqual(tuple(row), ("ERROR", 500))

    def test_rolling_day_budget_is_shared_across_client_instances(self):
        self.client(daily_limit=1).request("/news/all", {"symbols": "DEMO"})
        with self.assertRaises(PipelineError) as caught:
            self.client(daily_limit=1).request("/news/all", {"symbols": "OTHER"})
        self.assertEqual(caught.exception.code, "DAILY_BUDGET")
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM request_attempts").fetchone()[0], 1)

    def test_missing_auth_does_not_make_a_request(self):
        session = MockSession()
        with patch.dict(os.environ, {"MARKETAUX_API_TOKEN": ""}):
            with self.assertRaises(PipelineError) as caught:
                self.client(session).request("/news/all", {"symbols": "DEMO"})
        self.assertEqual(caught.exception.code, "TOKEN_MISSING")
        self.assertEqual(session.pages, [])
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM request_attempts").fetchone()[0], 0)

    def test_secret_echo_redaction_and_no_authenticated_url_at_rest(self):
        response = Response({"data": [], "api_token": DUMMY_TOKEN,
                             "message": "https://api.marketaux.com/v1/news/all?api_token=" + DUMMY_TOKEN})
        result = self.client(MockSession(responses=[response])).request("/news/all", {"symbols": "DEMO"})
        raw = self.store.read_raw(result["raw_ref"])
        self.assertNotIn(DUMMY_TOKEN, json.dumps(raw))
        self.assertNotIn("api_token=", json.dumps(raw["payload"]))
        self.assertTrue(raw["response_meta"]["secret_redacted"])

    def test_duplicate_pagination_is_not_complete(self):
        duplicate = MockSession([article(1), article(2), article(1)])
        result = collect(self.store, self.client(duplicate), [QUERY], START, END)
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["jobs"][0]["status"], "TRUNCATED")
        self.assertEqual(result["jobs"][0]["last_error"], "DUPLICATE_OR_MOVING_PAGE")

    def test_raw_tamper_and_binding_mismatch_fail_closed(self):
        ref = self.save([article(1)])
        with self.assertRaises(PipelineError) as caught:
            self.store.normalize({"data": [article(2)]}, raw_ref=ref, query_id="bad", observed_at=self.clock())
        self.assertEqual(caught.exception.code, "OBSERVATION_BINDING")
        (self.store.root / ref).write_text("{}")
        with self.assertRaises(PipelineError) as caught: self.store.read_raw(ref)
        self.assertEqual(caught.exception.code, "RAW_INTEGRITY")

    def test_unrelated_directory_and_naive_timestamp_are_rejected(self):
        other = Path(self.temp.name) / "unrelated"; other.mkdir(); (other / "keep.txt").write_text("keep")
        with self.assertRaises(PipelineError): Store(other)
        with self.assertRaises(PipelineError): self.store.visible_articles("2025-01-02")

    def test_concurrent_collection_fails_before_http(self):
        import fcntl
        with (self.store.root / ".collection.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            session = MockSession()
            with self.assertRaises(PipelineError) as caught:
                collect(self.store, self.client(session), [QUERY], START, END)
            self.assertEqual(caught.exception.code, "COLLECTION_BUSY")
            self.assertEqual(session.pages, [])

if __name__ == "__main__": unittest.main()
