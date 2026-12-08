# Verification record

Executed locally on 2026-12-08 with Python 3.12.7, requests 2.34.2,
NumPy 1.26.4 and standard-library SQLite.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m financial_news_asof.demo
PYTHONPATH=src python -m financial_news_asof.semantic.demo
```

- Unit/contract suite: **29 passed**, exit status 0: the original **12 collection
  tests**, unchanged, plus **17 independent semantic contracts**.
- Both synthetic demos: exit status 0; stores created in temporary directories
  and removed on exit. The semantic demo registers 5 invented article versions,
  creates 3 unique fixture vectors, and reuses 2 exact-text references.
- No private database/news/market reads, model downloads, training or real news
  requests. The real BGE model, tokenizer and accelerator branches were not run.
- Architecture SVG/PNG are implementation diagrams, not empirical quality plots.
- CI commands are supplied in `docs/ci-example.yml` as an inactive template;
  no automated GitHub workflow has been enabled or claimed to pass.

## Contracts actually exercised

The 12 collection checks cover budgets, pagination resume/page-one validation,
version visibility, unverified publication reconstruction, query associations,
retry counting, shared rolling budgets, absent auth, redaction, truncation,
raw evidence integrity/binding, unrelated-store/naive-time refusal and writer locks.

The 17 semantic checks cover float32 normalization and invalid vectors; preserving
all long-document tokens with no overlap; token-weighted aggregation and article
order via a simulated tokenizer/chunk-vector fixture; explicit-local-model refusal;
batch-memory recovery; NFC/whitespace text policy; exact-text vector reuse and
resume; old/corrected as-of version selection; explicit unverified publication
proxy; ticker/window/exclusion filters; missing observation evidence; refusal to
fall back from an unusable latest version; invalid cutoffs/model identity;
immutable times/ticker; failed-input-only recovery; unrelated-index/writer-lock
refusal; and cumulative-source/text-policy safeguards.

These tests exercise the exported original algorithms using invented records and
transparent lexical fixtures. They do not measure BGE relevance, semantic recall,
real tokenizer/accelerator parity, provider interoperability, global news coverage,
market-calendar alignment, trading performance or production readiness.

`docs/test-output.txt`, `docs/demo-output.json` and `docs/semantic-demo-output.json`
are captured successful local outputs. Default dependency pins record that local
check; they do not establish every package/platform combination. The optional BGE
extra follows the original strict adapter version checks and was not installed
or executed for this verification.
