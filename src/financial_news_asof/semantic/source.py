"""Explicit article-version boundary; no private archive reader or default path.

ArticleVersion, timestamp normalization and prepared-text policy are extracted
from the original author-owned source projection. Callers provide their records.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import unicodedata

DEFAULT_TEXT_POLICY = "title-description-snippet-fallback-v1"
BODY_TEXT_POLICY = "title-body-description-snippet-fallback-v1"
TEXT_POLICIES = (DEFAULT_TEXT_POLICY, BODY_TEXT_POLICY)
PIT_STATUS = "RETROSPECTIVE_PIT_UNVERIFIED"

@dataclass(frozen=True, slots=True)
class ArticleVersion:
    article_id: str
    article_version_id: int
    ticker: str
    published_at: str | None
    first_seen_at: str | None
    version_observed_at: str | None
    source: str | None
    title: str | None
    description: str | None
    snippet: str | None
    body: str | None
    text: str | None
    text_hash: str | None
    text_fields: tuple[str, ...]
    text_field_policy: str
    content_hash: str
    raw_ref: str
    article_index: int
    language: str | None
    pit_status: str
    processing_status: str
    url: str | None
    query_id: str
    existing_cluster_id: str | None
    association_basis: str
    ticker_associated_at: str | None
    quality_flags: tuple[str, ...]

    @property
    def version_id(self) -> int:
        return self.article_version_id


def utc_stamp(value: str | datetime | None) -> str | None:
    """Return a sortable timestamp, rejecting local/offset-unknown input."""
    if not isinstance(value, (str, datetime)):
        return None
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError):
        return None


def _normalize_text(value: str | None) -> str:
    # Preserve case, numbers, negation, and punctuation. No translation or factual rewriting.
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def _article_from_row(row: dict, text_policy: str) -> ArticleVersion:
    fields = {key: _normalize_text(row[key]) for key in ("title", "description", "snippet", "body")}
    summary_order = ("body", "description", "snippet") if text_policy == BODY_TEXT_POLICY else ("description", "snippet")
    summary = next((key for key in summary_order if fields[key]), None)
    text_fields = tuple(key for key in ("title", summary) if key and fields[key])
    text = "\n\n".join(fields[key] for key in text_fields) or None
    published = utc_stamp(row["published_at_utc"])
    observed = utc_stamp(row["observed_at_utc"])
    first_seen = utc_stamp(row["first_seen_at_utc"])
    associated = utc_stamp(row["ticker_associated_at"])
    flags = set(json.loads(row["quality_flags_json"]))
    language = (row["language"] or "").lower().replace("_", "-")
    if language.split("-", 1)[0] != "en":
        flags.add("ENGLISH_ENCODER_LANGUAGE_UNVERIFIED")
    if not first_seen or not observed or not associated:
        flags.add("ARCHIVE_OBSERVATION_TIME_INCOMPLETE")
    if not published:
        status = "SKIPPED_INVALID_PUBLICATION"
    elif not text:
        status = "SKIPPED_EMPTY_TEXT"
    else:
        status = "ELIGIBLE"
    return ArticleVersion(
        article_id=row["uuid"], article_version_id=row["version_id"], ticker=row["ticker"],
        published_at=published, first_seen_at=first_seen, version_observed_at=observed,
        source=row["source"], title=row["title"], description=row["description"], snippet=row["snippet"],
        body=row["body"], text=text, text_hash=sha256(text.encode("utf-8")).hexdigest() if text else None,
        text_fields=text_fields, text_field_policy=text_policy, content_hash=row["content_hash"],
        raw_ref=row["raw_ref"], article_index=row["article_index"], language=row["language"],
        pit_status=PIT_STATUS, processing_status=status, url=row["url"], query_id=row["query_id"],
        existing_cluster_id=row["event_cluster_id"], association_basis=row["association_basis"],
        ticker_associated_at=associated, quality_flags=tuple(sorted(flags)),
    )


def prepare_article(article_id, version_id, ticker, *, published_at=None,
                    first_seen_at=None, version_observed_at=None,
                    ticker_associated_at=None, title=None, description=None,
                    snippet=None, body=None, source=None, language="en", url=None,
                    query_id="caller-supplied", raw_ref="caller-supplied",
                    article_index=0, content_hash=None, quality_flags=(),
                    text_policy=DEFAULT_TEXT_POLICY):
    """Prepare one caller-supplied version without reading files or databases.

    Missing/invalid publication or empty prepared text is retained as skipped
    evidence. Missing observation times cannot pass the observed-time filter.
    """
    if text_policy not in TEXT_POLICIES:
        raise ValueError("Unsupported prepared-text policy")
    if not isinstance(article_id, str) or not article_id.strip():
        raise ValueError("article_id must be nonempty")
    if isinstance(version_id, bool) or not isinstance(version_id, int) or version_id < 1:
        raise ValueError("version_id must be a positive integer")
    if not isinstance(ticker, str) or not ticker.strip():
        raise ValueError("An explicit ticker is required")
    fields = {"title": title, "description": description, "snippet": snippet, "body": body}
    if any(value is not None and not isinstance(value, str) for value in fields.values()):
        raise TypeError("Article text fields must be strings or None")
    row = {**fields, "uuid": article_id, "version_id": version_id,
           "ticker": ticker.strip().upper(), "published_at_utc": published_at,
           "observed_at_utc": version_observed_at, "first_seen_at_utc": first_seen_at,
           "ticker_associated_at": ticker_associated_at,
           "quality_flags_json": json.dumps(list(quality_flags)), "language": language,
           "source": source, "url": url, "query_id": query_id, "raw_ref": raw_ref,
           "article_index": article_index, "event_cluster_id": None,
           "association_basis": "CALLER_SUPPLIED"}
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    row["content_hash"] = content_hash or sha256(payload.encode()).hexdigest()
    return _article_from_row(row, text_policy)
