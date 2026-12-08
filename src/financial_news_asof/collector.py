"""Resumable, conservative coverage bookkeeping for Marketaux news queries."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from collections import Counter

from .common import PipelineError, digest, instant, stamp

COMPLETE = {"COMPLETE", "COMPLETE_EMPTY"}
BUDGET_ERRORS = {"RUN_BUDGET", "DAILY_BUDGET", "USAGE_LIMIT_REACHED"}
HALT_ERRORS = BUDGET_ERRORS | {"INVALID_API_TOKEN", "ENDPOINT_ACCESS_RESTRICTED", "TOKEN_MISSING", "RATE_LIMIT_REACHED"}
VERSION = "marketaux-query-coverage-v1"


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _parts(value):
    if value is None:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def _scope(query, params):
    symbols, industries = _parts(params.get("symbols")), _parts(params.get("industries"))
    primary = "symbols" if query["kind"] == "company" else "industries" if query["kind"] == "industry" else "search"
    benign = {primary, "limit", "page", "sort", "filter_entities", "group_similar"}
    restrictions = sorted(k for k in params if k not in benign)
    if params.get("group_similar") != "false":
        restrictions.append("group_similar")
    if params.get("filter_entities") != "false":
        restrictions.append("filter_entities")
    if params.get("sort") not in (None, "published_at", "published_on"):
        restrictions.append("non_publication_sort")
    return {"symbols": symbols, "industries": industries,
        "batch_semantics_unverified": len(symbols) > 1 or len(industries) > 1,
        "company_coverage_eligible": query["kind"] == "company" and len(symbols) == 1 and not restrictions,
        "industry_coverage_eligible": query["kind"] == "industry" and len(industries) == 1 and not restrictions,
        "coverage_restrictions": sorted(set(restrictions)),
        "query_fingerprint": digest({"version": VERSION, "id": query["id"], "kind": query["kind"], "params": params}),
        "coverage_claim": "This exact API query only; no full news-universe, company recall, or atomic pagination guarantee."}


def _load(store, job_id):
    row = store.db.execute("SELECT * FROM query_jobs WHERE job_id=?", (job_id,)).fetchone()
    return dict(row) if row is not None else None


def _update(store, client, job_id, **values):
    allowed = {"status", "page", "found", "fetched", "seen_json", "completed_at_utc", "last_error"}
    if set(values) - allowed:
        raise PipelineError("Invalid query-job update", code="INVALID_JOB_UPDATE")
    values["updated_at_utc"] = stamp(client.now())
    columns = ",".join(k + "=?" for k in values)
    with store.db:
        store.db.execute("UPDATE query_jobs SET " + columns + " WHERE job_id=?", (*values.values(), job_id))


def _plan(store, client, query, params, scope, start, end, *, parent=None, refresh_generation=None):
    scope = {**scope, "parent_job_id": parent, "refresh_generation": refresh_generation}
    identity = {"version": VERSION, "fingerprint": scope["query_fingerprint"], "start": stamp(start),
                "end": stamp(end), "parent": parent, "refresh_generation": refresh_generation}
    job_id = digest(identity)
    now = stamp(client.now())
    with store.db:
        store.db.execute("""INSERT OR IGNORE INTO query_jobs
            (job_id,query_id,kind,scope_json,start_utc,end_utc,page,status,found,fetched,
             seen_json,completed_at_utc,last_error,params_json,updated_at_utc)
             VALUES (?,?,?,?,?,?,1,'IN_PROGRESS',NULL,0,?,NULL,NULL,?,?)""",
            (job_id, query["id"], query["kind"], _json(scope), stamp(start), stamp(end), _json({}), _json(params), now))
    return job_id


def _covered(store, job_id, seen=None):
    seen = set() if seen is None else seen
    if job_id in seen:
        return False
    seen.add(job_id)
    row = _load(store, job_id)
    if row is None:
        return False
    if row["status"] in COMPLETE:
        return True
    if row["status"] == "SPLIT":
        children = json.loads(row["seen_json"]).get("children", [])
        return bool(children) and all(_covered(store, child, seen) for child in children)
    return False


def _matching(store, query_id, fingerprint, end):
    rows = store.db.execute("SELECT * FROM query_jobs WHERE query_id=? AND start_utc<? ORDER BY start_utc,end_utc,job_id", (query_id, stamp(end))).fetchall()
    return [dict(r) for r in rows if json.loads(r["scope_json"]).get("query_fingerprint") == fingerprint]


def _highwater(store, query_id, fingerprint, start, end):
    cursor = start
    intervals = sorted((instant(r["start_utc"]), instant(r["end_utc"]))
        for r in _matching(store, query_id, fingerprint, end) if r["status"] in COMPLETE)
    for lo, hi in intervals:
        if lo > cursor:
            break
        if hi > cursor:
            cursor = min(end, hi)
    return cursor


def _meta(payload, requested_page, requested_limit):
    if not isinstance(payload, dict) or not isinstance(payload.get("meta"), dict) or not isinstance(payload.get("data"), list):
        raise PipelineError("Invalid news response metadata", code="PAGINATION_METADATA_INVALID")
    m, data = payload["meta"], payload["data"]
    for key in ("found", "returned", "limit", "page"):
        if isinstance(m.get(key), bool) or not isinstance(m.get(key), int) or m[key] < 0:
            raise PipelineError("Invalid news response metadata", code="PAGINATION_METADATA_INVALID")
    if m["page"] != requested_page or m["limit"] != requested_limit or m["returned"] != len(data) or len(data) > requested_limit or m["found"] < len(data):
        raise PipelineError("Inconsistent news response metadata", code="PAGINATION_METADATA_INVALID")
    ids = [a.get("uuid") if isinstance(a, dict) else None for a in data]
    if any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in ids):
        raise PipelineError("Missing article identifier", code="ARTICLE_IDENTIFIER_MISSING")
    return m, data, ids


def _collect_unlocked(store, client, queries, start, end, *, mode="smoke", full_download=False,
            slice_hours=24, max_pages_per_slice=3, min_slice_seconds=60, overlap_seconds=3600):
    """Collect exact query intervals; incomplete and unqueried ranges remain visible.

    Historical/incremental modes require an explicit full_download flag. That flag
    does not raise client quota limits or claim complete global news coverage.
    """
    if mode == "backfill":
        mode = "historical"
    if mode not in {"smoke", "historical", "incremental"}:
        raise PipelineError("Unknown collection mode", code="INVALID_MODE")
    if mode != "smoke" and full_download is not True:
        raise PipelineError("Historical/incremental collection needs explicit full-download opt-in", code="FULL_DOWNLOAD_REQUIRED")
    start, end = instant(start), instant(end)
    if end > instant(client.now()):
        raise PipelineError("Future collection end cannot establish historical coverage", code="FUTURE_INTERVAL")
    if start >= end:
        raise PipelineError("Collection interval must be nonempty", code="INVALID_INTERVAL")
    for value in (slice_hours, min_slice_seconds, overlap_seconds):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise PipelineError("Invalid slicing configuration", code="INVALID_SLICING")
    if slice_hours <= 0 or min_slice_seconds < 1 or overlap_seconds < 0 or isinstance(max_pages_per_slice, bool) or not isinstance(max_pages_per_slice, int) or max_pages_per_slice < 1:
        raise PipelineError("Invalid slicing configuration", code="INVALID_SLICING")
    if not isinstance(queries, (list, tuple)) or not queries:
        raise PipelineError("At least one query is required", code="INVALID_QUERY")
    slice_seconds=min((end-start).total_seconds(),slice_hours*3600)
    if slice_seconds<1:
        raise PipelineError("Slices must be at least one second", code="PLAN_TOO_LARGE")
    if len(queries) * math.ceil((end-start).total_seconds() / slice_seconds) > 10000:
        raise PipelineError("Planned job count exceeds 10000; use a bounded interval/universe", code="PLAN_TOO_LARGE")
    specs=[];ids=set()
    for query in queries:
        if not isinstance(query, dict) or not isinstance(query.get("id"), str) or not query["id"] or query["id"] in ids or query.get("kind") not in {"company", "industry", "topic"}:
            raise PipelineError("Invalid query specification", code="INVALID_QUERY")
        token=os.environ.get("MARKETAUX_API_TOKEN", "").strip()
        if token and token in query["id"]:
            raise PipelineError("Credentials cannot be query identifiers", code="CREDENTIAL_IN_PARAMETERS")
        ids.add(query["id"])
        if not isinstance(query.get("params",{}),dict):
            raise PipelineError("Query parameters must be a mapping",code="INVALID_QUERY")
        raw_params = dict(query.get("params") or {})
        if set(raw_params) & {"page", "published_before", "published_after", "published_on"}:
            raise PipelineError("Collector owns interval and pagination parameters", code="QUERY_INTERVAL_OVERRIDE")
        params = client.params("/news/all", raw_params)
        params.pop("page", None)
        if query["kind"] == "company" and not params.get("symbols") or query["kind"] == "industry" and not params.get("industries") or query["kind"] == "topic" and not params.get("search"):
            raise PipelineError("Query is missing its declared scope", code="INVALID_QUERY")
        scope = _scope(query, params)
        specs.append((query, params, scope))
    planned=[]; refresh_ids=set(); fingerprints={}; pre_highwater={}
    # Plan every root before any quota-consuming industry metadata or news request.
    for query, params, scope in specs:
        fingerprints[query["id"]] = scope["query_fingerprint"]
        high = _highwater(store, query["id"], scope["query_fingerprint"], start, end)
        pre_highwater[query["id"]] = stamp(high)
        effective_overlap=min(overlap_seconds,max(0,(high-start).total_seconds()))
        cursor = high-dt.timedelta(seconds=effective_overlap) if mode == "incremental" else start
        if mode == "incremental":
            for row in _matching(store, query["id"], scope["query_fingerprint"], end):
                if row["status"] not in COMPLETE and not json.loads(row["scope_json"]).get("parent_job_id"):
                    planned.append(row["job_id"])
                    if len(planned) > 10000:
                        raise PipelineError("Too many resumable jobs", code="PLAN_TOO_LARGE")
        while cursor < end:
            stop = min(end, cursor+dt.timedelta(seconds=slice_seconds))
            job = _plan(store, client, query, params, scope, cursor, stop,
                refresh_generation=stamp(end) if mode == "incremental" else None)
            planned.append(job)
            if len(planned) > 10000:
                raise PipelineError("Planned job count exceeds 10000", code="PLAN_TOO_LARGE")
            if mode == "incremental":refresh_ids.add(job)
            cursor = stop
    planned = list(dict.fromkeys(planned))
    touched=set(planned); processed=set(); halt=None
    attempts_at_start=client.attempt_count

    def error_job(job_id, code, status=None):
        _update(store, client, job_id, status=status or ("BUDGET_EXHAUSTED" if code in BUDGET_ERRORS else "API_ERROR"), last_error=code, completed_at_utc=None)

    def normalize(result, row, data):
        valid=[];indices=[];invalid_publication=False
        lo,hi=instant(row["start_utc"]),instant(row["end_utc"])
        for index, article in enumerate(data):
            try:
                published=instant(article.get("published_at"))
            except (PipelineError, ValueError, TypeError):
                invalid_publication=True
                valid.append(article);indices.append(index)  # Store quarantines invalid dates, while raw retains the original.
                continue
            if lo <= published < hi:
                valid.append(article);indices.append(index)
        store.normalize(result["payload"], raw_ref=result["raw_ref"], query_id=row["query_id"], observed_at=result["observed_at_utc"], article_indices=indices)
        return [a["uuid"] for a in valid if isinstance(a,dict) and isinstance(a.get("uuid"),str)],invalid_publication

    def fetch(row, page, *, use_cache):
        params=json.loads(row["params_json"])
        params.update(page=page, published_after=stamp(instant(row["start_utc"])-dt.timedelta(seconds=1)), published_before=stamp(instant(row["end_utc"])+dt.timedelta(seconds=1)))
        return client.request("/news/all", params, use_cache=use_cache)

    def reconcile_split(job_id):
        parent=_load(store,job_id);state=json.loads(parent["seen_json"]);children=state.get("children",[])
        if not children or not all(_covered(store,child) for child in children):return
        union=set();descendants=[]
        def gather(child):
            r=_load(store,child);p=json.loads(r["seen_json"]);descendants.append(child)
            if r["status"]=="SPLIT":
                for c in p.get("children",[]):gather(c)
            else:union.update(p.get("uuids",[]))
        for child in children:gather(child)
        if len(union)!=state.get("first_found") or not set(state.get("uuids",[])).issubset(union):
            error_job(job_id,"MOVING_SPLIT_RESULT_SET",status="TRUNCATED")
            for child in descendants:
                if _load(store,child)["status"] in COMPLETE:
                    error_job(child,"MOVING_SPLIT_RESULT_SET",status="TRUNCATED")

    def process(job_id, force_refresh=False):
        nonlocal halt
        if job_id in processed:return
        processed.add(job_id);touched.add(job_id)
        row=_load(store,job_id)
        if halt:
            if row["status"] not in COMPLETE and row["status"] != "SPLIT":error_job(job_id,halt)
            return
        scope=json.loads(row["scope_json"])
        progress=json.loads(row["seen_json"] or "{}")
        if row["status"] in COMPLETE and not force_refresh:return
        if row["status"] == "SPLIT":
            for child in progress.get("children",[]):process(child,force_refresh)
            reconcile_split(job_id)
            return
        if force_refresh and row["status"] in COMPLETE or row["status"]=="TRUNCATED" and progress.get("children"):
            progress={}
            _update(store,client,job_id,page=1,found=None,fetched=0,seen_json=_json({}),status="IN_PROGRESS",completed_at_utc=None,last_error=None)
            row=_load(store,job_id)
        try:
            requested_industries=scope.get("industries",[])
            if requested_industries and not set(requested_industries).issubset(client.industry_names()):
                raise PipelineError("Industry not in official metadata",code="UNKNOWN_INDUSTRY")
            params=json.loads(row["params_json"]);limit=params["limit"]
            allowed_pages=min(max_pages_per_slice,20000//limit)
            lo,hi=instant(row["start_utc"]),instant(row["end_utc"])
            cached_first=None
            # Resume validates current page-one membership/count before combining pages.
            if progress.get("uuids") or row["page"]>1:
                first=fetch(row,1,use_cache=False)
                m,data,page_ids=_meta(first["payload"],1,limit)
                first_local_ids,bad_publication=normalize(first,row,data)
                if bad_publication:
                    error_job(job_id,"INVALID_PUBLICATION_TIME",status="TRUNCATED");return
                first_content=digest(sorted(data,key=lambda a:a["uuid"]))
                if (m["found"] != progress.get("first_found")
                    or digest(sorted(page_ids)) != progress.get("page_hashes",[None])[0]
                    or sorted(first_local_ids) != progress.get("page_local_uuids",[None])[0]
                    or first_content != progress.get("page_content_hashes",[None])[0]):
                    progress={};cached_first=first
                    _update(store,client,job_id,page=1,found=None,fetched=0,seen_json=_json({}),last_error=None)
                    row=_load(store,job_id)
                else:
                    progress["resume_first_page_revalidated_at"]=first["observed_at_utc"]
                    _update(store,client,job_id,seen_json=_json(progress),status="IN_PROGRESS",last_error=None)
            page=row["page"]
            while page<=allowed_pages:
                result=cached_first if cached_first is not None else fetch(row,page,use_cache=mode!="incremental" and not force_refresh)
                cached_first=None
                m,data,page_ids=_meta(result["payload"],page,limit)
                local_ids,bad_publication=normalize(result,row,data)
                if bad_publication:
                    error_job(job_id,"INVALID_PUBLICATION_TIME",status="TRUNCATED");return
                if len(set(page_ids))!=len(page_ids):
                    error_job(job_id,"DUPLICATE_PAGE_IDS",status="TRUNCATED");return
                if progress and m["found"]!=progress.get("first_found"):
                    error_job(job_id,"MOVING_RESULT_COUNT",status="TRUNCATED");return
                seen=set(progress.get("uuids",[]));page_hash=digest(sorted(page_ids))
                if page_hash in progress.get("page_hashes",[]) or seen.intersection(page_ids):
                    error_job(job_id,"DUPLICATE_OR_MOVING_PAGE",status="TRUNCATED");return
                progress.setdefault("first_found",m["found"])
                progress.setdefault("page_hashes",[]).append(page_hash)
                progress.setdefault("page_local_uuids",[]).append(sorted(local_ids))
                progress.setdefault("page_content_hashes",[]).append(digest(sorted(data,key=lambda a:a["uuid"])))
                progress["uuids"]=sorted(seen|set(page_ids))
                progress["local_uuids"]=sorted(set(progress.get("local_uuids",[]))|set(local_ids))
                progress["last_observed_at_utc"]=result["observed_at_utc"]
                progress["atomic_snapshot_verified"]=False
                _update(store,client,job_id,status="IN_PROGRESS",found=m["found"],fetched=len(progress["local_uuids"]),seen_json=_json(progress),last_error=None)
                if m["found"]>limit*allowed_pages:
                    if (hi-lo).total_seconds()>=2*min_slice_seconds:
                        mid=lo+(hi-lo)/2
                        query={"id":row["query_id"],"kind":row["kind"]}
                        if len(touched)+2>10000:
                            error_job(job_id,"PLAN_TOO_LARGE",status="TRUNCATED");return
                        children=[_plan(store,client,query,params,scope,a,b,parent=job_id,refresh_generation=scope.get("refresh_generation")) for a,b in [(lo,mid),(mid,hi)]]
                        progress["children"]=children
                        _update(store,client,job_id,status="SPLIT",seen_json=_json(progress),last_error="RESULT_WINDOW_SPLIT",completed_at_utc=None)
                        touched.update(children)
                        for child in children:process(child,force_refresh)
                        reconcile_split(job_id)
                    else:error_job(job_id,"RESULT_WINDOW_TRUNCATED",status="TRUNCATED")
                    return
                fetched=len(progress["uuids"])
                if m["returned"]<limit or page*limit>=m["found"]:
                    if fetched!=m["found"]:
                        error_job(job_id,"INCONSISTENT_RESULT_TOTAL",status="TRUNCATED");return
                    _update(store,client,job_id,status="COMPLETE" if progress["local_uuids"] else "COMPLETE_EMPTY",completed_at_utc=stamp(client.now()),last_error=None)
                    return
                page+=1
                _update(store,client,job_id,page=page,seen_json=_json(progress))
            error_job(job_id,"PAGE_LIMIT_TRUNCATED",status="TRUNCATED")
        except PipelineError as exc:
            code=exc.code
            error_job(job_id,code)
            if code in HALT_ERRORS:halt=code
        except Exception:
            error_job(job_id,"COLLECTION_INTERNAL_ERROR")
            halt="COLLECTION_INTERNAL_ERROR"  # No exception message/URL/credentials retained.

    for job in planned:process(job,job in refresh_ids)
    rows=[_load(store,j) for j in sorted(touched)]
    counts=dict(Counter(row["status"] for row in rows))
    done=all(_covered(store,j) for j in planned)
    return {"status":"COMPLETE" if done else "PARTIAL", "mode":mode, "full_download_opt_in":bool(full_download),
        "query_count":len(specs), "root_job_ids":planned, "jobs":rows, "status_counts":counts,
        "requests_used":client.attempt_count-attempts_at_start, "run_id":client.run_id, "halted_code":halt,
        "highwater_before_by_query":pre_highwater,
        "highwater_by_query":{q["id"]:stamp(_highwater(store,q["id"],s["query_fingerprint"],start,end)) for q,p,s in specs},
        "coverage_limitations":["COMPLETE describes exhausted pagination for this exact query, not all company/industry news.",
            "The provider does not supply an atomic pagination snapshot; repeated IDs and result-count changes are detected, but unchanged-count membership changes may remain unverified.",
            "Multi-symbol/industry batches do not prove per-company/industry completeness; topic queries are separate.",
            "Historical publication dates are not historical availability timestamps; collection retains actual observed times."]}


def collect(store, client, queries, start, end, *, mode="smoke", full_download=False,
            slice_hours=24, max_pages_per_slice=3, min_slice_seconds=60, overlap_seconds=3600):
    """One writer per news store; concurrent attempts fail instead of corrupting progress."""
    import fcntl
    import os
    lock_path = store.root / ".collection.lock"
    if lock_path.is_symlink():
        raise PipelineError("Unsafe collection lock", "UNSAFE_STORE")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("Another collector is active for this store", "COLLECTION_BUSY") from None
        return _collect_unlocked(store, client, queries, start, end, mode=mode, full_download=full_download,
                                 slice_hours=slice_hours, max_pages_per_slice=max_pages_per_slice,
                                 min_slice_seconds=min_slice_seconds, overlap_seconds=overlap_seconds)
    finally:
        os.close(fd)
