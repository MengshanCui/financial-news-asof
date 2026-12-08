# Financial News As-of

Version-aware news evidence and cutoff-aware semantic retrieval, extracted from
an author-owned research platform. The public code preserves response evidence,
resumes bounded collection, versions article text, reuses embeddings only for
exact prepared-text matches, and selects eligible versions before cosine search.

![Implemented evidence and semantic flow](docs/architecture.png)

## Evidence and collection

- Dedicated SQLite store for article identity, content versions, entities, query
  associations, raw-response references, and request/job ledgers.
- Content-addressed raw JSON envelopes with integrity and observation-binding checks.
- `visible_articles(cutoff)` selects the latest version both published and observed
  by the cutoff. Later corrections do not overwrite an earlier view.
- Paginated, sliced collection with saved cursors, page-one resume validation,
  duplicate/count-change detection, conservative truncation states and a writer lock.
- Per-run and shared rolling 24-hour attempt budgets. Failed attempts and retries
  count; cache hits do not create HTTP attempts. Credentials are environment-only.

## Semantic indexing and retrieval

The `semantic/` package adapts the original encoder, vector checkpoint store,
recovery pipeline and exact-cosine index, rather than substituting a toy database.
Callers provide explicit `ArticleVersion` records; the private archive SQL adapter
and its default database path are excluded.

- NFC/whitespace normalization with explicit title/description/snippet or opt-in
  body fallback policies; case, numbers, negation and punctuation are preserved.
- Every article version retains provenance. Only identical prepared-text SHA-256
  values share encoder work; near-duplicates are not silently collapsed.
- Model-identity namespaces and transactional, normalized 768-dimensional float32
  vector checkpoints; failed work can resume without re-encoding successful text.
- Original batch-memory recovery, batch-size reduction and failure bisection.
- Exact cosine search in bounded scan batches, not an approximate-neighbor index.
- **Observed mode is the default.** Candidate versions must pass publication,
  version-observation, first-seen and ticker-association cutoffs before ranking.
  The latest qualifying version is selected per article; an unusable latest version
  does not silently fall back to an older vector.
- Explicit `published_proxy` mode uses the earliest archived version by default
  and remains `RETROSPECTIVE_PIT_UNVERIFIED`.

One ticker is associated with each stored article-version record. Mutation of
that ticker or immutable observation fields is refused. Multiple symbols can be
stored for different articles and are filtered explicitly at query time; this
extract does not implement a many-to-many ticker-association model.

## Two offline examples

Python 3.10+ on macOS/Linux; writer locks use POSIX `fcntl`.
Recorded checks used Python 3.12.7, requests 2.34.2 and NumPy 1.26.4.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m financial_news_asof.demo
PYTHONPATH=src python -m financial_news_asof.semantic.demo
PYTHONPATH=src python -m unittest discover -s tests -v
```

The collection demo injects `MockSession`, invented `DEMO` articles and a placeholder
credential. It stops after one mock request, resumes with page-one revalidation,
and preserves an earlier view after a correction.

The semantic demo uses five invented article versions and a transparent
**FakeEncoder**: counts of eight literal terms plus an other-word bucket, padded
to the real store's 768-vector contract and L2-normalized. It demonstrates exact-text
reuse, ticker filtering and changing as-of visibility. **Its scores measure shared
fixture words, not learned semantic quality, BGE quality, recall or financial value.**
Both demos use temporary directories and remove their stores. Neither requests
news, downloads a model, reads a private database or trains anything.

Minimal semantic API:

```python
from financial_news_asof.semantic import (
    FakeEncoder, NewsEmbeddingIndex, prepare_article, run_records,
)

# All fields here are invented; real callers must provide their own provenance.
record = prepare_article(
    "synthetic-a", 1, "DEMO", title="Synthetic solar battery research",
    published_at="2025-01-01T09:00:00Z",
    first_seen_at="2025-01-02T10:00:00Z",
    version_observed_at="2025-01-02T10:00:00Z",
    ticker_associated_at="2025-01-02T10:00:00Z",
)
encoder = FakeEncoder()
manifest, report = run_records([record], "synthetic-output", encoder)
index = NewsEmbeddingIndex(manifest.parent / report["index"], ticker="DEMO", encoder=encoder)
matches = index.search_by_text("solar battery", 3, "2025-01-03T00:00:00Z")
```

`examples/synthetic_query.json` documents the collector input. The public client
can use a real `requests.Session` if explicitly instantiated, but there is no live
launcher, scheduler, credential or news corpus in this repository. The evidence
store and semantic record boundary are explicit APIs, not an automatic private-store bridge.

## Optional frozen BGE adapter

`BGEEncoder` retains the original contiguous 510-WordPiece content chunks, 512-token
model context, per-chunk L2 normalization, content-token-weighted article mean and
final L2 normalization. No tokens are intentionally truncated or overlapped.
The adapter includes bounded accelerator batch shapes and fixed snapshot integrity
checks, and freezes the model in evaluation mode.

A real adapter run requires an **explicit caller-owned local snapshot** of
`BAAI/bge-base-en-v1.5` at revision
`a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, matching the recorded file/weight hashes.
There is no model downloader or default model directory. Heavy dependencies are
an opt-in `bge` extra (`pip install '.[bge]'` in a separate environment); default
requirements, demos and CI template do not install Torch, Transformers or weights.
The extra follows the original adapter's version checks and differs from the
lightweight NumPy pin. Obtain model files yourself under their applicable terms.

This public export did **not** execute a real BGE checkpoint, tokenizer or GPU run.
Long-text and weighted-aggregation tests exercise the original encoder algorithm
with a simulated tokenizer/chunk-vector fixture. They verify software logic,
not neural-model quality or numerical parity on every accelerator.

## Point-in-time and coverage limits

Observed visibility is conservative relative to **recorded, caller-supplied**
observations, not proof of earliest worldwide availability. Backfilled content
observed today cannot be treated as historically observed. Neither mode receives
an externally attested `pit_verified` claim; publication-only reconstruction is
explicitly unverified. Query cutoffs and publication windows use timezone-aware
UTC timestamps; the semantic publication window is open on the left, closed on the right.

`COMPLETE` means exhausted pagination for one exact query/interval, or finished
registered embedding work, depending on the API. Neither establishes global news
recall. The provider has no atomic pagination snapshot: unchanged-count membership
changes can escape detection. Local request budgets are configured, not live
provider-quota verification. SQLite is not a tamper-proof ledger.

Event clusters use UUID continuity or exact normalized URL/long-title matches,
not semantic event resolution. Semantic nearest-neighbor scores do not establish
sentiment, event truth, relevance accuracy or predictive value. Trading-calendar
windows, forecaster adapters, training, investment decisions and live operations
are outside this public extract.

[Provenance](PROVENANCE.md) records retained implementation and adaptations.
[Verification](VERIFICATION.md) records the **29 local passing tests** and two demos.
[CI example](docs/ci-example.yml) provides the same lightweight commands as an
inactive template; automated GitHub CI has not been enabled or run here.
No repository-wide license has been assigned. Dependency/model licenses and
news-provider content rights remain separate from software ownership.
