"""Small, budgeted Marketaux client. Never persist authenticated request URLs."""
from __future__ import annotations

import datetime as dt
import email.utils
import json
import math
import os
import re
import time
import uuid
from collections.abc import Mapping

import requests

from .common import PipelineError, digest, instant, stamp, utc_now

API_BASE = "https://api.marketaux.com/v1"
ENDPOINTS = {"/news/all", "/entity/industry/list"}
DEFAULTS = {
    "daily_limit": 100, "reserve": 20, "max_run_requests": 3, "limit": 3,
    "plan_max_limit": 3, "min_interval_seconds": 2.0, "retries": 2,
    "timeout_seconds": 20.0, "max_retry_after_seconds": 30.0, "backoff_seconds": 1.0,
}
LIST_PARAMS = {"symbols", "industries", "entity_types", "countries", "domains",
               "exclude_domains", "source_ids", "exclude_source_ids", "language"}
BOOL_PARAMS = {"filter_entities", "must_have_entities", "group_similar"}
DATE_PARAMS = {"published_before", "published_after"}
NEWS_PARAMS = LIST_PARAMS | BOOL_PARAMS | DATE_PARAMS | {
    "search", "sentiment_gte", "sentiment_lte", "min_match_score", "published_on",
    "sort", "sort_order", "limit", "page",
}
TERMINAL_HTTP = {401: "INVALID_API_TOKEN", 402: "USAGE_LIMIT_REACHED", 403: "ENDPOINT_ACCESS_RESTRICTED"}


def _fail(code):
    raise PipelineError("Marketaux request stopped: " + code, code=code) from None


def _int(value, lo, hi, code="INVALID_PARAMETERS"):
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        _fail(code)
    return value


def _redact(value, token):
    """Keep ordinary vendor JSON intact; redact credentials if a server echoes them."""
    changed = False
    def visit(x):
        nonlocal changed
        if isinstance(x, dict):
            out = {}
            for key, val in x.items():
                if str(key).lower() in {"api_token", "authorization", "access_token"}:
                    out[str(key)] = "[REDACTED]"; changed = True
                else:
                    out[visit(str(key))] = visit(val)
            return out
        if isinstance(x, list):
            return [visit(v) for v in x]
        if isinstance(x, str):
            old = x
            if token:
                x = x.replace(token, "[REDACTED]")
            x = re.sub(r"https?://api\.marketaux\.com/[^\s\"<>]*", "[REDACTED_API_URL]", x, flags=re.I)
            x = re.sub(r"(?i)(api_token|access_token)=([^&\s]+)", r"\1=[REDACTED]", x)
            changed |= x != old
            return x
        return x
    return visit(value), changed


class Client:
    def __init__(self, store, settings=None, *, session=None, sleep=time.sleep, now=utc_now):
        self.store = store
        self.settings = {**DEFAULTS, **dict(settings or {})}
        unknown = set(self.settings) - set(DEFAULTS)
        if unknown:
            _fail("INVALID_SETTINGS")
        for key in ("daily_limit", "max_run_requests", "plan_max_limit"):
            _int(self.settings[key], 1, 100000, "INVALID_SETTINGS")
        _int(self.settings["reserve"], 0, self.settings["daily_limit"] - 1, "INVALID_SETTINGS")
        _int(self.settings["limit"], 1, min(20000, self.settings["plan_max_limit"]), "INVALID_SETTINGS")
        _int(self.settings["retries"], 0, 5, "INVALID_SETTINGS")
        for key in ("min_interval_seconds", "timeout_seconds", "max_retry_after_seconds", "backoff_seconds"):
            value = self.settings[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                _fail("INVALID_SETTINGS")
        if not 0 < self.settings["timeout_seconds"] <= 120 or self.settings["max_retry_after_seconds"] > 60:
            _fail("INVALID_SETTINGS")
        self.session = session if session is not None else requests.Session()
        self.sleep, self.now = sleep, now
        self.run_id = uuid.uuid4().hex
        self.attempt_count = 0
        self.halted_code = None
        self._last_attempt_at = None
        self._industry_names = None

    def params(self, endpoint, params):
        if endpoint not in ENDPOINTS or not isinstance(params, Mapping):
            _fail("INVALID_ENDPOINT_OR_PARAMETERS")
        allowed = NEWS_PARAMS if endpoint == "/news/all" else set()
        if set(params) - allowed:
            _fail("INVALID_PARAMETERS")
        out = {}
        for key, value in params.items():
            if value is None:
                continue
            if key in LIST_PARAMS:
                if isinstance(value, (list, tuple)):
                    if not value or any(not isinstance(v, str) or not v.strip() or "," in v for v in value):
                        _fail("INVALID_PARAMETERS")
                    value = ",".join(v.strip() for v in value)
                if not isinstance(value, str) or not value.strip() or any(not v.strip() for v in value.split(",")):
                    _fail("INVALID_PARAMETERS")
                out[key] = ",".join(v.strip() for v in value.split(","))
            elif key in BOOL_PARAMS:
                if isinstance(value, bool):
                    out[key] = "true" if value else "false"
                elif value in ("true", "false"):
                    out[key] = value
                else:
                    _fail("INVALID_PARAMETERS")
            elif key in DATE_PARAMS:
                try:
                    out[key] = instant(value).strftime("%Y-%m-%dT%H:%M:%S")
                except (ValueError, TypeError, PipelineError):
                    _fail("INVALID_DATE")
            elif key == "published_on":
                try:
                    if not isinstance(value, str) or len(value) != 10:
                        raise ValueError
                    out[key] = dt.date.fromisoformat(value).isoformat()
                except (ValueError, TypeError):
                    _fail("INVALID_DATE")
            elif key in {"page", "limit"}:
                out[key] = _int(value, 1, 20000)
            elif key in {"sentiment_gte", "sentiment_lte", "min_match_score"}:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    _fail("INVALID_PARAMETERS")
                if key.startswith("sentiment") and not -1 <= value <= 1:
                    _fail("INVALID_PARAMETERS")
                out[key] = value
            else:
                if not isinstance(value, str) or not value:
                    _fail("INVALID_PARAMETERS")
                out[key] = value  # search syntax is preserved; requests URL-encodes it.
        if endpoint == "/news/all":
            out.setdefault("filter_entities", "false")
            out.setdefault("group_similar", "false")
            out.setdefault("limit", self.settings["limit"])
            out.setdefault("page", 1)
            if out["limit"] > self.settings["plan_max_limit"] or out["limit"] * out["page"] > 20000:
                _fail("RESULT_WINDOW_LIMIT")
            if "sort" in out and out["sort"] not in {"published_on", "published_at", "entity_match_score", "entity_sentiment_score", "relevance_score"}:
                _fail("INVALID_PARAMETERS")
            if "sort_order" in out and (out["sort_order"] not in {"asc", "desc"} or out.get("sort") not in {"entity_match_score", "entity_sentiment_score"}):
                _fail("INVALID_PARAMETERS")
        token = os.environ.get("MARKETAUX_API_TOKEN", "").strip()
        encoded = json.dumps(out, ensure_ascii=False, allow_nan=False)
        if token and token in encoded or re.search(r"(?i)(api_token|access_token)=", encoded):
            _fail("CREDENTIAL_IN_PARAMETERS")
        return out

    def _reserve(self):
        interval = self.settings["min_interval_seconds"]
        if self._last_attempt_at is not None:
            elapsed = (instant(self.now()) - self._last_attempt_at).total_seconds()
            if elapsed < interval:
                self.sleep(interval - elapsed)
        for retry in range(2):
            now = instant(self.now())
            try:
                attempt = self.store.reserve_attempt(now, self.run_id,
                    self.settings["max_run_requests"], self.settings["daily_limit"],
                    self.settings["reserve"], interval)
                self.attempt_count += 1
                self._last_attempt_at = now
                return attempt
            except PipelineError as exc:
                if exc.code != "RATE_WAIT" or retry:
                    raise
                self.sleep(interval)
        _fail("RATE_WAIT")

    def _retry_delay(self, response, retry):
        delay = min(self.settings["max_retry_after_seconds"], self.settings["backoff_seconds"] * 2**retry)
        raw = response.headers.get("Retry-After") if response is not None else None
        if raw:
            try:
                proposed = float(raw)
            except (TypeError, ValueError):
                try:
                    proposed = (email.utils.parsedate_to_datetime(raw).astimezone(dt.timezone.utc) - instant(self.now())).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    proposed = 0
            if math.isfinite(proposed):
                delay = max(delay, min(max(0.0, proposed), self.settings["max_retry_after_seconds"]))
        return delay

    def request(self, endpoint, params, *, use_cache=True):
        clean = self.params(endpoint, params)
        token = os.environ.get("MARKETAUX_API_TOKEN", "").strip()
        encoded = json.dumps(clean, ensure_ascii=False, allow_nan=False)
        if token and token in encoded:
            _fail("CREDENTIAL_IN_PARAMETERS")
        key = digest({"endpoint": endpoint, "params": clean})
        if use_cache:
            cached = self.store.cache_get(key)
            if cached is not None:
                return {**cached, "cache_hit": True}
        if self.halted_code:
            _fail(self.halted_code)
        if not token:
            _fail("TOKEN_MISSING")
        for retry in range(self.settings["retries"] + 1):
            attempt = self._reserve()
            response = None
            error_code = None
            retryable = False
            try:
                response = self.session.get(API_BASE + endpoint,
                    params={**clean, "api_token": token}, timeout=self.settings["timeout_seconds"],
                    allow_redirects=False)
            except requests.exceptions.Timeout:
                error_code, retryable = "REQUEST_TIMEOUT", True
            except Exception:
                # Exception messages may contain authenticated URLs; never propagate them.
                error_code = "REQUEST_TRANSPORT_ERROR"
            if error_code is None:
                status = int(response.status_code)
                if status in TERMINAL_HTTP:
                    error_code = TERMINAL_HTTP[status]
                    self.halted_code = error_code
                elif status == 429:
                    error_code, retryable = "RATE_LIMIT_REACHED", True
                elif 500 <= status <= 599:
                    error_code, retryable = "SERVER_ERROR", True
                elif status != 200:
                    error_code = "HTTP_ERROR"
            if error_code is not None:
                self.store.finish_attempt(attempt, "ERROR", http_status=None if response is None else int(response.status_code), error_code=error_code)
                if retryable and retry < self.settings["retries"]:
                    self.sleep(self._retry_delay(response, retry))
                    continue
                _fail(error_code)
            try:
                payload = response.json()
                if not isinstance(payload, dict) or "error" in payload:
                    raise ValueError
                json.dumps(payload, allow_nan=False)
            except Exception:
                self.store.finish_attempt(attempt, "ERROR", http_status=200, error_code="INVALID_JSON_RESPONSE")
                _fail("INVALID_JSON_RESPONSE")
            payload, redacted = _redact(payload, token)
            observed = stamp(self.now())
            try:
                raw_ref = self.store.raw_save(payload, endpoint=endpoint, params=clean,
                    observed_at=observed, response_meta={"http_status": 200,
                    "secret_redacted": redacted, "provider_payload_modified": redacted,
                    "quota_headers": {k.lower(): int(v) for k, v in response.headers.items()
                        if k.lower() in {"x-usagelimit-limit", "x-usagelimit-remaining", "x-ratelimit-limit", "x-ratelimit-remaining"}
                        and isinstance(v, str) and re.fullmatch(r"[0-9]{1,12}", v)}})
                self.store.cache_put(key, raw_ref, endpoint, clean, observed)
            except Exception:
                self.store.finish_attempt(attempt, "ERROR", http_status=200, error_code="STORE_WRITE_ERROR")
                _fail("STORE_WRITE_ERROR")
            self.store.finish_attempt(attempt, "SUCCESS", http_status=200)
            return {"payload": payload, "raw_ref": raw_ref, "observed_at_utc": observed, "cache_hit": False}
        _fail("RETRY_EXHAUSTED")

    def industry_names(self):
        if self._industry_names is None:
            result = self.request("/entity/industry/list", {})
            data = result["payload"].get("data")
            if not isinstance(data, list) or not data or any(not isinstance(v, str) or not v.strip() for v in data):
                _fail("INVALID_INDUSTRY_METADATA")
            self._industry_names = frozenset(data)
        return self._industry_names
