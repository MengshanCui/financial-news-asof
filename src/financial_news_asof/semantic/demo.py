"""Invented versions and an offline lexical fixture; never a learned-model benchmark."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from . import FakeEncoder, NewsEmbeddingIndex, prepare_article, run_records


def synthetic_versions():
    common = {"published_at": "2025-01-01T09:00:00Z",
              "first_seen_at": "2025-01-02T10:00:00Z",
              "version_observed_at": "2025-01-02T10:00:00Z",
              "ticker_associated_at": "2025-01-02T10:00:00Z"}
    text = {"title": "Synthetic solar battery research", "description": "Invented energy example."}
    return [
        prepare_article("synthetic-a", 1, "DEMO", **common, **text),
        prepare_article("synthetic-b", 1, "DEMO", **common, **text),
        prepare_article("synthetic-a", 2, "DEMO", **{**common, "version_observed_at": "2025-01-04T10:00:00Z"},
                        title="Synthetic corrected rail service", description="Invented schedule example."),
        prepare_article("synthetic-c", 1, "DEMO", **common,
                        title="Synthetic rail service schedule", description="Invented rail example."),
        prepare_article("synthetic-other", 1, "OTHER", **common, **text),
    ]


def main():
    encoder = FakeEncoder()
    with TemporaryDirectory(prefix="synthetic-semantic-") as directory:
        manifest, report = run_records(synthetic_versions(), directory, encoder,
                                       checkpoint_size=2, retries=0, source_id="synthetic-demo")
        index = NewsEmbeddingIndex(manifest.parent / report["index"], ticker="DEMO", encoder=encoder)
        def selected(cutoff, mode="observed"):
            return [{"article_id": item["article_id"], "version_id": item["article_version_id"],
                     "similarity": round(item["similarity"], 6), "availability": item["availability"],
                     "pit_verified": item["pit_verified"]}
                    for item in index.search_by_text("solar battery energy", 3, cutoff, availability=mode)]
        print(json.dumps({
            "example": "synthetic-only; lexical vectors are not BGE quality evidence",
            "encoder": encoder.spec["embedding_model"], "status": report["status"],
            "article_versions": report["article_versions"], "unique_vectors": report["unique_vectors"],
            "reused_exact_text_versions": report["reused_exact_text_versions"],
            "observed_before_backfill": selected("2025-01-01T12:00:00Z"),
            "publication_proxy_before_backfill": selected("2025-01-01T12:00:00Z", "published_proxy"),
            "observed_before_correction": selected("2025-01-03T12:00:00Z"),
            "observed_after_correction": selected("2025-01-05T12:00:00Z"),
            "model_downloaded": False, "training_started": False,
        }, indent=2))


if __name__ == "__main__":
    main()
