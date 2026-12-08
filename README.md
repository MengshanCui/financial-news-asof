# NewsTrace — Time-Aware Financial News Retrieval

**Collect financial news, preserve its history, and search the article versions available to your system at a chosen time.**

NewsTrace is a Python toolkit for building a versioned financial-news archive and retrieving relevant articles under a historical cutoff. It addresses a practical research problem: an article's publication date alone does not tell you when your system first saw it, or whether its text was corrected later. Those differences matter when reconstructing the information available before an event.

This public edition contains collection and retrieval modules extracted from my research platform, with runnable offline examples using invented articles. The private news corpus and model weights are not included.

## Why I built it

A news archive changes over time. Old articles arrive through backfills; publishers revise stories; interrupted API jobs need to resume; repeated text can waste embedding work. I wanted an archive that retains those changes and a retrieval layer that uses the appropriate article version for the requested time.

The included semantic demo makes the distinction concrete:

| Event in the fictional example | What an observed-time query can use |
| --- | --- |
| January 1: an article is published | Nothing yet; the archive has not observed it. |
| January 2: the article is first recorded | The original version becomes eligible. |
| January 4: a correction is recorded | Later queries use the correction; a January 3 query still uses the original. |

Eligibility is checked **before** similarity ranking. An article does not enter an earlier result simply because its current text is a good match.

## Engineering highlights

- **A versioned evidence store.** SQLite keeps article identities, content versions, observations, query associations, and collection jobs. Raw responses have content-addressed references, so normalized records retain a link to their source evidence.
- **Collection that resumes deliberately.** Saved pagination state, page-one revalidation, duplicate/count-change checks, request budgets, and a writer lock handle interrupted or inconsistent collection. Failed requests and retries count toward the configured budget.
- **Embedding reuse without losing provenance.** Identical prepared text shares encoding work, while each article version keeps its own identity and timestamps. Transactional vector checkpoints let failed work resume without re-encoding completed text.
- **Time-aware retrieval.** The default `observed` mode checks publication, first observation, version observation, and ticker-association times, selects the latest qualifying version per article, and then performs exact cosine search in bounded batches.
- **An optional real-model adapter.** The retained BGE adapter splits long inputs into contiguous chunks and combines normalized chunk vectors using content-token weights. Model identity and text-preparation settings belong to the index namespace.

![Collection, evidence storage, and retrieval architecture](docs/architecture.png)

## Two layers, explicit integration

| Layer | Input | Output |
| --- | --- | --- |
| Collection and evidence storage | Provider-shaped news responses and query intervals | Versioned article records, raw-response references, and resumable job state |
| Semantic indexing and retrieval | Caller-supplied `ArticleVersion` records and a compatible encoder | Persistent vector checkpoints and ranked article versions for a ticker and cutoff |

The public code exposes these layers as APIs. Connecting them requires preparing `ArticleVersion` records; the private archive-to-index adapter is not part of this export. There is no bundled live collection launcher or scheduler.

## Run the offline examples

Requires **Python 3.10+ on macOS or Linux**. Writer locks use POSIX `fcntl`.

From the repository root:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m financial_news_asof.demo
PYTHONPATH=src python -m financial_news_asof.semantic.demo
PYTHONPATH=src python -m unittest discover -s tests -v
```

The first example pauses a mock collection at its request budget, resumes it, and preserves an earlier article view after a correction. The second builds a small index and queries it before and after backfill/correction times. Both use temporary stores and make no real news requests or model downloads.

The semantic example uses `FakeEncoder`, a transparent word-count fixture, to make the storage and time-selection behavior reproducible without model weights. **Its similarity scores demonstrate the workflow, not learned retrieval quality.**

### Recorded demonstration

| Observation | Recorded result |
| --- | --- |
| Article versions registered | 5 |
| Unique fixture vectors stored | 3 |
| Exact-text references reused | 2 |
| Observed-time matches before the backfill | 0 |
| Local unit/contract tests | 29 passed in the repository's recorded verification |

See the [collection output](docs/demo-output.json), [semantic output](docs/semantic-demo-output.json), and [verification record](VERIFICATION.md). These are synthetic demonstrations and software checks, not financial-performance or retrieval-relevance benchmarks.

## Optional BGE setup

`BGEEncoder` supports an explicit local snapshot of `BAAI/bge-base-en-v1.5` at revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, with recorded file/weight hash checks. Its 768-dimensional vectors use contiguous 510-WordPiece content chunks, per-chunk normalization, a token-weighted article mean, and final normalization.

The optional dependencies are available through `python -m pip install '.[bge]'` in a separate environment. Supply the local model snapshot yourself; this package does not download one. The public verification used a simulated tokenizer/chunk-vector fixture and did not run the real checkpoint or a GPU benchmark. See [provenance](PROVENANCE.md) and [verification](VERIFICATION.md) for the exact boundary.

## Scope and interpretation

Observed-time filtering is relative to recorded, caller-supplied evidence. It cannot establish the earliest availability of a story across the world. The alternative `published_proxy` mode is explicitly retrospective and unverified; neither mode sets an externally attested `pit_verified` claim.

The public index stores one ticker per article-version record. It supports multiple tickers across records, but does not implement many-to-many ticker associations. Exact-text reuse is distinct from semantic event clustering. Exhausting pagination for a query does not establish complete news coverage.

This repository provides collection, indexing, and retrieval infrastructure. Sentiment labels, event extraction, forecasting, trading decisions, and production operation are outside this public edition. Real BGE relevance and live provider integration remain to be evaluated.

## Explore the implementation

- [`client.py`](src/financial_news_asof/client.py) and [`collector.py`](src/financial_news_asof/collector.py): requests, budgets, pagination, and recovery.
- [`storage.py`](src/financial_news_asof/storage.py): evidence records and historical article visibility.
- [`semantic/source.py`](src/financial_news_asof/semantic/source.py): article versions and text preparation.
- [`semantic/encoder.py`](src/financial_news_asof/semantic/encoder.py): BGE snapshot checks, chunking, and aggregation.
- [`semantic/store.py`](src/financial_news_asof/semantic/store.py) and [`semantic/pipeline.py`](src/financial_news_asof/semantic/pipeline.py): vector persistence, exact-text reuse, and resumable work.
- [`semantic/index.py`](src/financial_news_asof/semantic/index.py): time filters, version selection, and exact cosine ranking.

[Provenance](PROVENANCE.md) documents the retained original implementation and public adaptations. The [CI example](docs/ci-example.yml) is an inactive template, not a passing GitHub Actions run. No repository-wide license has been assigned; dependency/model licenses and news-content rights remain separate.
