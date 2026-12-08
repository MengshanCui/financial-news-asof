"""Offline pagination-resume and observed-as-of example."""
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch
from .client import Client
from .collector import collect
from .storage import Store
from .synthetic import START, END, QUERY, DUMMY_TOKEN, Clock, MockSession, article, settings


def main():
    clock, session = Clock(), MockSession()
    with TemporaryDirectory(prefix="news-asof-demo-") as root, \
            patch.dict(os.environ, {"MARKETAUX_API_TOKEN": DUMMY_TOKEN}), \
            patch("requests.sessions.Session.request", side_effect=AssertionError("Real HTTP forbidden")), \
            Store(root) as store:
        first = collect(store, Client(store, settings(1), session=session, now=clock), [QUERY], START, END)
        clock.advance()
        second = collect(store, Client(store, settings(3), session=session, now=clock), [QUERY], START, END)
        original_asof = clock()
        clock.advance(3600)
        revision = {"data": [article(1, "Synthetic corrected company update number one")]}
        ref = store.raw_save(revision, endpoint="/news/all", params={"symbols": "DEMO"}, observed_at=clock())
        store.normalize(revision, raw_ref=ref, query_id=QUERY["id"], observed_at=clock())
        early = store.visible_articles("2025-01-02T00:00:00Z")
        before = store.visible_articles(original_asof)
        after = store.visible_articles(clock())
        result = {"input": "synthetic", "real_network_calls": 0,
                  "first_run": first["status"], "first_halt": first["halted_code"],
                  "resumed_run": second["status"], "requested_pages": session.pages,
                  "visible_before_collection": len(early), "visible_after_collection": len(before),
                  "title_before_revision": before[0]["title"], "title_after_revision": after[0]["title"],
                  "versions": store.db.execute("SELECT COUNT(*) FROM article_versions").fetchone()[0]}
        print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
