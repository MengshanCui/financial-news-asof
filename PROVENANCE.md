# Export provenance

Prepared from the author's local research platform on 2026-12-08.

## Own implementation whitelist

The original evidence/collection extraction retains `marketaux_news/common.py`,
`client.py`, `collector.py` and `storage.py`, packaged under `financial_news_asof`.
The private-campaign billing-adjustment argument was removed; all attempts count
against the public extraction's configured rolling 24-hour budget.

This update additionally adapts the author's original
`news_semantic_embeddings/encoder.py`, `store.py`, `index.py`, `source.py` and
`pipeline.py` into `financial_news_asof/semantic/`.
[Source hashes and adaptation boundary](docs/semantic-source-provenance.json)
identify the original modules without disclosing local filesystem identities.

Retained algorithms include contiguous token segmentation, token-weighted
normalized article aggregation, model-identity namespaces, exact prepared-text
reuse, transactional float32 vector checkpoints, bounded retry/batch recovery,
cutoff-aware version selection and exact cosine ranking.

## Deliberate adaptations

- The source layer retains ArticleVersion and text/time preparation logic, but
  removes the private archive SQL, default database paths and snapshot readers.
  Callers provide explicit records; no private source is discovered automatically.
- Ticker handling is explicit instead of a private single-company constant.
  The public SQLite application marker and namespace differ from the private index.
- Observed retrieval is the conservative public default. Publication proxy remains
  explicit and unverified. Mutable evidence cannot backdate immutable source times.
- The BGE constructor requires a local verified snapshot. The original model
  download branch is removed. Model weights, tokenizer files and activation
  environments are not included. Calendar/forecaster integrations are excluded.
- The checkpoint pipeline accepts a cumulative record iterator and non-path
  provenance label, retaining original recovery/store behavior without private I/O.

## Public-only additions

Added here: packaging, invented articles, HTTP-shaped mocks, FakeEncoder's
transparent lexical-count fixture, two offline demos, independent tests and
an implementation diagram. FakeEncoder is a software fixture, not a trained
replacement for BGE and not evidence of retrieval quality.

No private news corpus, embedding/vector store, real article, credential,
provider-plan wrapper, company scheduler, cluster identity or market database was
copied. The collection code and pre-existing 12 collection tests remain unchanged
by the semantic update. The provider-shaped response contract does not grant
rights to news content or establish coverage.

Dependencies and optional model files retain their own licenses. No repository-wide
license has been assigned; the owner can select one for original contributions.
