"""Independent, append-only news evidence and conservative point-in-time views.

UUID identifies an article; title/URL matches are only auxiliary event clusters.
Clusters use evidence observed by that version's timestamp and a 24-hour
publication window. Existing version-to-cluster assignments are never rewritten.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid as uuidlib

from .common import PipelineError, canonical, digest, instant, stamp, utc_now

MARKER = {"kind": "marketaux_news_independent_store", "schema_version": 1}
SCHEMA = """
CREATE TABLE store_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE news_articles(uuid TEXT PRIMARY KEY,first_seen_at_utc TEXT NOT NULL);
CREATE TABLE event_clusters(event_cluster_id TEXT PRIMARY KEY,created_at_utc TEXT NOT NULL,
    anchor_uuid TEXT NOT NULL,anchor_published_at_utc TEXT);
CREATE TABLE event_cluster_keys(kind TEXT NOT NULL,value TEXT NOT NULL,event_cluster_id TEXT NOT NULL,
    observed_at_utc TEXT NOT NULL,published_at_utc TEXT NOT NULL,
    FOREIGN KEY(event_cluster_id) REFERENCES event_clusters(event_cluster_id));
CREATE INDEX event_keys_lookup ON event_cluster_keys(kind,value,observed_at_utc);
CREATE TABLE article_versions(version_id INTEGER PRIMARY KEY,uuid TEXT NOT NULL,content_hash TEXT NOT NULL,
    observed_at_utc TEXT NOT NULL,published_at_utc TEXT,query_id TEXT NOT NULL,raw_ref TEXT NOT NULL,
    article_index INTEGER NOT NULL,title TEXT,description TEXT,snippet TEXT,url TEXT,source TEXT,language TEXT,
    relevance_score REAL,event_cluster_id TEXT NOT NULL,event_cluster_rule TEXT NOT NULL,
    quality_flags_json TEXT NOT NULL,content_json TEXT NOT NULL,
    UNIQUE(uuid,observed_at_utc,content_hash,raw_ref),
    FOREIGN KEY(uuid) REFERENCES news_articles(uuid),
    FOREIGN KEY(event_cluster_id) REFERENCES event_clusters(event_cluster_id));
CREATE INDEX versions_asof ON article_versions(uuid,observed_at_utc,version_id);
CREATE TABLE news_entities(entity_id INTEGER PRIMARY KEY,version_id INTEGER NOT NULL,entity_index INTEGER NOT NULL,
    symbol TEXT,name TEXT,industry TEXT,exchange TEXT,country TEXT,type TEXT,match_score REAL,sentiment_score REAL,
    title_subject INTEGER NOT NULL,main_text_subject INTEGER NOT NULL,quality_flags_json TEXT NOT NULL,payload_json TEXT NOT NULL,
    UNIQUE(version_id,entity_index),FOREIGN KEY(version_id) REFERENCES article_versions(version_id));
CREATE TABLE article_observations(observation_id INTEGER PRIMARY KEY,uuid TEXT,version_id INTEGER,
    query_id TEXT NOT NULL,raw_ref TEXT NOT NULL,article_index INTEGER NOT NULL,observed_at_utc TEXT NOT NULL,
    quality_flags_json TEXT NOT NULL,FOREIGN KEY(version_id) REFERENCES article_versions(version_id));
CREATE TABLE api_cache(key TEXT PRIMARY KEY,raw_ref TEXT NOT NULL,endpoint TEXT NOT NULL,params_json TEXT NOT NULL,observed_at_utc TEXT NOT NULL);
CREATE TABLE request_attempts(attempt_id TEXT PRIMARY KEY,run_id TEXT NOT NULL,attempted_at_utc TEXT NOT NULL,
    status TEXT NOT NULL,http_status INTEGER,error_code TEXT,finished_at_utc TEXT);
CREATE INDEX attempt_times ON request_attempts(attempted_at_utc);
CREATE TABLE query_jobs(job_id TEXT PRIMARY KEY,query_id TEXT,kind TEXT,scope_json TEXT,start_utc TEXT,end_utc TEXT,
    page INTEGER,status TEXT,found INTEGER,fetched INTEGER,seen_json TEXT,completed_at_utc TEXT,last_error TEXT,
    params_json TEXT,updated_at_utc TEXT);
"""
TABLES = {"store_metadata", "news_articles", "event_clusters", "event_cluster_keys", "article_versions",
          "news_entities", "article_observations", "api_cache", "request_attempts", "query_jobs"}


def _text(value):
    return value if isinstance(value, str) and value.strip() else None


def _number(value):
    try:
        return float(value) if type(value) in (int, float) and math.isfinite(value) else None
    except (OverflowError,ValueError):return None


def _safe_params(params):
    if not isinstance(params, dict):
        raise PipelineError("Request parameters must be a mapping", "INVALID_PARAMS")
    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if not isinstance(key, str) or any(word in key.lower() for word in ("token", "secret", "password", "authorization", "api_key")):
                    raise PipelineError("Credentials must not be persisted in request parameters", "SECRET_PARAMETER")
                visit(value)
        elif isinstance(obj, (list, tuple)):
            for value in obj: visit(value)
    visit(params)
    canonical(params)
    return params


def _cluster_keys(article):
    keys=[]
    url=_text(article.get("url"))
    if url:
        try:
            p=urlsplit(url)
            if p.scheme.lower() in ("http", "https") and p.hostname and not p.username and not p.password:
                query=[(k,v) for k,v in parse_qsl(p.query,keep_blank_values=True)
                       if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid")]
                normal=urlunsplit(("https",p.netloc.lower(),p.path.rstrip("/") or "/",urlencode(sorted(query)),""))
                keys.append(("url",normal))
        except ValueError: pass
    title=_text(article.get("title"))
    if title:
        normal=" ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",title).casefold()))
        # Exact normalized long title only; no fuzzy/sentiment-based matching.
        if len(normal)>=20 and len(normal.split())>=4:keys.append(("title",normal))
    return keys


def _entity(raw):
    flags=[]
    if not isinstance(raw,dict):raw={};flags.append("INVALID_ENTITY_OBJECT")
    out={k:_text(raw.get(k)) for k in ("symbol","name","industry","exchange","exchange_long","country","type")}
    for key in ("symbol","name","industry"):
        if out[key] is None:flags.append("MISSING_ENTITY_"+key.upper())
    sentiment=_number(raw.get("sentiment_score"))
    if raw.get("sentiment_score") is None:flags.append("MISSING_ENTITY_SENTIMENT")
    elif sentiment is None or not -1<=sentiment<=1:
        sentiment=None;flags.append("INVALID_ENTITY_SENTIMENT")
    score=_number(raw.get("match_score"))
    if raw.get("match_score") is not None and score is None:flags.append("INVALID_ENTITY_MATCH_SCORE")
    highlights=raw.get("highlights")
    if not isinstance(highlights,list):highlights=[];flags.append("MISSING_OR_INVALID_ENTITY_HIGHLIGHTS")
    clean_highlights=[]
    for value in highlights:
        if not isinstance(value,dict):flags.append("INVALID_ENTITY_HIGHLIGHT");continue
        highlight=dict(value)
        if "sentiment" in highlight and highlight["sentiment"] is not None:
            number=_number(highlight["sentiment"])
            if number is None or not -1<=number<=1:
                number=None;flags.append("INVALID_HIGHLIGHT_SENTIMENT")
            highlight["sentiment"]=number
        clean_highlights.append(highlight)
    highlights=clean_highlights
    locations={h.get("highlighted_in") for h in highlights if isinstance(h,dict) and isinstance(h.get("highlighted_in"),str)}
    out.update(sentiment_score=sentiment,match_score=score,highlights=highlights,
               title_subject="title" in locations,main_text_subject="main_text" in locations,
               subject_indicator_basis="provider_highlight_location_not_proof_of_primary_subject",
               quality_flags=flags)
    return out


class Store:
    def __init__(self, root: Path):
        self.root=Path(root).absolute()
        if self.root.is_symlink():raise PipelineError("Store root cannot be a symlink", "UNSAFE_STORE")
        marker=self.root/".marketaux_news_store";dbpath=self.root/"news.sqlite3"
        if self.root.exists() and (not self.root.is_dir() or (any(self.root.iterdir()) and not marker.is_file())):
            raise PipelineError("Refusing a nonempty directory without dedicated news-store marker", "UNRELATED_STORE")
        self.root.mkdir(parents=True,exist_ok=True)
        if marker.exists():
            if marker.is_symlink():raise PipelineError("Unsafe marker", "UNSAFE_STORE")
            try:valid=json.loads(marker.read_text())==MARKER
            except (ValueError,OSError):valid=False
            if not valid:raise PipelineError("Unrecognized news-store marker", "UNRELATED_STORE")
        else:
            with marker.open("x") as f:f.write(canonical(MARKER)+"\n")
        if dbpath.is_symlink():raise PipelineError("Database symlinks are forbidden", "UNSAFE_STORE")
        existed=dbpath.exists()
        if existed:
            # Inspect read-only first: never set SQLite pragmas on unrelated DBs.
            try:
                con=sqlite3.connect(dbpath.as_uri()+"?mode=ro",uri=True)
                try:
                    tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    valid=tables==TABLES and dict(con.execute("SELECT key,value FROM store_metadata"))=={"marker":canonical(MARKER)}
                    if valid:
                        expected={"job_id","query_id","kind","scope_json","start_utc","end_utc","page","status","found","fetched","seen_json","completed_at_utc","last_error","params_json","updated_at_utc"}
                        valid={r[1] for r in con.execute("PRAGMA table_info(query_jobs)")}==expected
                finally:con.close()
            except sqlite3.Error:valid=False
            if not valid:raise PipelineError("Refusing unrelated/incompatible SQLite database", "UNRELATED_DATABASE")
        raw=self.root/"raw"
        if raw.is_symlink():raise PipelineError("Raw directory symlinks are forbidden", "UNSAFE_STORE")
        raw.mkdir(exist_ok=True)
        self.db=sqlite3.connect(dbpath,timeout=10)
        self.db.row_factory=sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        if not existed:
            self.db.executescript(SCHEMA)
            self.db.execute("INSERT INTO store_metadata VALUES(?,?)",("marker",canonical(MARKER)))
            self.db.commit()

    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def raw_save(self,payload,*,endpoint,params,observed_at,response_meta=None):
        if (self.root/"raw").is_symlink():raise PipelineError("Unsafe raw directory", "UNSAFE_RAW_REF")
        envelope=dict(payload=payload,endpoint=endpoint,params=_safe_params(params),
                      observed_at_utc=stamp(observed_at),response_meta=response_meta)
        try:encoded=(canonical(envelope)+"\n").encode("utf-8")
        except (ValueError,TypeError) as exc:raise PipelineError("Response must be finite JSON", "INVALID_JSON") from exc
        name=hashlib.sha256(encoded).hexdigest()+".json";path=self.root/"raw"/name
        try:
            with path.open("xb") as f:f.write(encoded)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes()!=encoded:raise PipelineError("Immutable raw evidence mismatch", "RAW_INTEGRITY")
        return "raw/"+name

    def read_raw(self,raw_ref):
        if not isinstance(raw_ref,str) or not re.fullmatch(r"raw/[0-9a-f]{64}\.json",raw_ref):
            raise PipelineError("Invalid raw evidence reference", "UNSAFE_RAW_REF")
        path=self.root/raw_ref
        if (self.root/"raw").is_symlink() or path.is_symlink() or not path.resolve().is_relative_to((self.root/"raw").resolve()):
            raise PipelineError("Raw evidence escapes its store", "UNSAFE_RAW_REF")
        try:data=path.read_bytes()
        except OSError as exc:raise PipelineError("Raw evidence unavailable", "RAW_MISSING") from exc
        if hashlib.sha256(data).hexdigest()!=path.stem:raise PipelineError("Raw evidence content changed", "RAW_INTEGRITY")
        return json.loads(data)

    def cache_get(self,key):
        row=self.db.execute("SELECT * FROM api_cache WHERE key=?",(key,)).fetchone()
        if row is None:return None
        raw=self.read_raw(row["raw_ref"])
        return dict(payload=raw["payload"],raw_ref=row["raw_ref"],observed_at_utc=row["observed_at_utc"])

    def cache_put(self,key,raw_ref,endpoint,params,observed_at):
        raw=self.read_raw(raw_ref);observed=stamp(observed_at);params=_safe_params(params)
        if raw["endpoint"]!=endpoint or raw["params"]!=params or raw["observed_at_utc"]!=observed:
            raise PipelineError("Cache identity disagrees with immutable response", "CACHE_BINDING")
        with self.db:self.db.execute("INSERT INTO api_cache VALUES(?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET raw_ref=excluded.raw_ref,endpoint=excluded.endpoint,params_json=excluded.params_json,observed_at_utc=excluded.observed_at_utc",(key,raw_ref,endpoint,canonical(params),observed))

    def reserve_attempt(self,now,run_id,max_run_requests,daily_limit,reserve,min_interval_seconds):
        when=instant(now)
        if (any(type(x) is not int for x in (max_run_requests,daily_limit,reserve)) or max_run_requests<1 or daily_limit<1
            or reserve<0 or reserve>=daily_limit or not _text(run_id) or type(min_interval_seconds) not in (int,float)
            or not math.isfinite(min_interval_seconds) or min_interval_seconds<0):
            raise PipelineError("Invalid request budget", "INVALID_BUDGET")
        try:
            self.db.execute("BEGIN IMMEDIATE")
            count=self.db.execute("SELECT COUNT(*) FROM request_attempts WHERE run_id=?",(run_id,)).fetchone()[0]
            if count>=max_run_requests:raise PipelineError("Per-run request budget exhausted", "RUN_BUDGET")
            since=stamp(when-timedelta(hours=24))
            count=self.db.execute("SELECT COUNT(*) FROM request_attempts WHERE attempted_at_utc>?",(since,)).fetchone()[0]
            if count>=daily_limit-reserve:raise PipelineError("Rolling 24-hour request budget exhausted", "DAILY_BUDGET")
            last=self.db.execute("SELECT MAX(attempted_at_utc) FROM request_attempts").fetchone()[0]
            if last and (when-instant(last)).total_seconds()<min_interval_seconds:
                raise PipelineError("Global request interval has not elapsed", "RATE_WAIT")
            attempt=uuidlib.uuid4().hex
            self.db.execute("INSERT INTO request_attempts(attempt_id,run_id,attempted_at_utc,status) VALUES(?,?,?,?)",(attempt,run_id,stamp(when),"RESERVED"))
            self.db.commit();return attempt
        except BaseException:
            self.db.rollback();raise

    def finish_attempt(self,id,status,http_status=None,error_code=None):
        if not _text(status) or len(status)>64 or status=="RESERVED":raise PipelineError("Invalid request status", "INVALID_STATUS")
        with self.db:
            row=self.db.execute("SELECT status FROM request_attempts WHERE attempt_id=?",(id,)).fetchone()
            if row is None:raise PipelineError("Unknown request attempt", "UNKNOWN_ATTEMPT")
            if row[0]!="RESERVED":raise PipelineError("Finished request attempts are immutable", "ATTEMPT_FINISHED")
            self.db.execute("UPDATE request_attempts SET status=?,http_status=?,error_code=?,finished_at_utc=? WHERE attempt_id=?",(status,http_status,error_code,stamp(utc_now()),id))

    def _cluster(self,uid,article,observed,published):
        previous=self.db.execute("SELECT event_cluster_id FROM article_versions WHERE uuid=? AND observed_at_utc<=? ORDER BY observed_at_utc,version_id LIMIT 1",(uid,observed)).fetchone()
        match=previous[0] if previous else None;rule="UUID_CONTINUITY" if match else "NEW_EVENT"
        keys=_cluster_keys(article)
        if match is None and published:
            for kind,key in keys:
                candidates=self.db.execute("SELECT k.event_cluster_id,k.published_at_utc,c.anchor_published_at_utc FROM event_cluster_keys k JOIN event_clusters c USING(event_cluster_id) WHERE k.kind=? AND k.value=? AND k.observed_at_utc<=? AND c.created_at_utc<=? ORDER BY c.created_at_utc,k.event_cluster_id",(kind,key,observed,observed))
                match=next((r[0] for r in candidates if r[2] and all(abs((instant(published)-instant(t)).total_seconds())<=86400 for t in (r[1],r[2]))),None)
                if match:rule="EXACT_NORMALIZED_"+kind.upper()+"_WITHIN_24H";break
        if match is None:
            match="event:"+digest({"uuid":uid,"observed_at":observed})
            self.db.execute("INSERT OR IGNORE INTO event_clusters VALUES(?,?,?,?)",(match,observed,uid,published))
        if published:
            for kind,key in keys:self.db.execute("INSERT INTO event_cluster_keys VALUES(?,?,?,?,?)",(kind,key,match,observed,published))
        return match,rule

    def normalize(self,payload,*,raw_ref,query_id,observed_at,article_indices=None):
        observed=stamp(observed_at);raw=self.read_raw(raw_ref)
        if raw["payload"]!=payload or raw["observed_at_utc"]!=observed:
            raise PipelineError("Normalization must use the original response and observation timestamp", "OBSERVATION_BINDING")
        if not _text(query_id):raise PipelineError("Query identity required", "INVALID_QUERY")
        items=payload.get("data") if isinstance(payload,dict) else None
        if not isinstance(items,list):raise PipelineError("News response data must be a list", "INVALID_NEWS_PAYLOAD")
        if article_indices is None:indices=list(range(len(items)))
        elif (not isinstance(article_indices,(list,tuple)) or any(type(i) is not int or not 0<=i<len(items) for i in article_indices)
              or len(set(article_indices))!=len(article_indices)):
            raise PipelineError("Article indices must identify unique original response rows", "INVALID_ARTICLE_INDICES")
        else:indices=list(article_indices)
        counts=dict(articles_new=0,versions_new=0,entities_new=0,observations=0,duplicates=0,quarantined=0,articles=0)
        with self.db:
            for index in indices:
                item=items[index]
                flags=[];uid=_text(item.get("uuid")) if isinstance(item,dict) else None
                if uid is None:
                    flags.append("MISSING_OR_INVALID_UUID");counts["quarantined"]+=1
                    self.db.execute("INSERT INTO article_observations(uuid,version_id,query_id,raw_ref,article_index,observed_at_utc,quality_flags_json) VALUES(NULL,NULL,?,?,?,?,?)",(query_id,raw_ref,index,observed,canonical(flags)))
                    counts["observations"]+=1;continue
                counts["articles"]+=1
                existing=self.db.execute("SELECT first_seen_at_utc FROM news_articles WHERE uuid=?",(uid,)).fetchone()
                if existing:
                    counts["duplicates"]+=1
                    if observed<existing[0]:flags.append("OUT_OF_ORDER_OBSERVATION")
                else:
                    self.db.execute("INSERT INTO news_articles VALUES(?,?)",(uid,observed));counts["articles_new"]+=1
                try:published=stamp(item.get("published_at"))
                except (PipelineError,ValueError,TypeError):published=None;flags.append("INVALID_PUBLICATION_TIMESTAMP");counts["quarantined"]+=1
                if published and published>observed:flags.append("PUBLICATION_AFTER_OBSERVATION")
                values={k:_text(item.get(k)) for k in ("title","description","snippet","url","source","language")}
                for key in ("title","url","source","language"):
                    if values[key] is None:flags.append("MISSING_"+key.upper())
                relevance=_number(item.get("relevance_score"))
                if item.get("relevance_score") is not None and relevance is None:flags.append("INVALID_RELEVANCE_SCORE")
                entities=item.get("entities")
                if not isinstance(entities,list):entities=[];flags.append("MISSING_OR_INVALID_ENTITIES")
                clean=[_entity(e) for e in entities]
                industries={e["industry"] for e in clean if e["industry"]}
                if len(industries)>1:
                    flags.append("CROSS_INDUSTRY_ENTITIES")
                    for e in clean:e["quality_flags"].append("CROSS_INDUSTRY_ARTICLE")
                for e in clean:flags.extend(e["quality_flags"])
                flags=sorted(set(flags));content_hash=digest(item)
                prior=self.db.execute("SELECT version_id FROM article_versions WHERE uuid=? AND observed_at_utc=? AND content_hash=? AND raw_ref=?",(uid,observed,content_hash,raw_ref)).fetchone()
                if prior:version=prior[0]
                else:
                    cluster,rule=self._cluster(uid,item,observed,published)
                    args=(uid,content_hash,observed,published,query_id,raw_ref,index,*(values[k] for k in ("title","description","snippet","url","source","language")),relevance,cluster,rule,canonical(flags),canonical(item))
                    cur=self.db.execute("INSERT INTO article_versions(uuid,content_hash,observed_at_utc,published_at_utc,query_id,raw_ref,article_index,title,description,snippet,url,source,language,relevance_score,event_cluster_id,event_cluster_rule,quality_flags_json,content_json) VALUES("+",".join("?" for _ in args)+")",args)
                    version=cur.lastrowid;counts["versions_new"]+=1
                    for entity_index,e in enumerate(clean):
                        args=(version,entity_index,*(e[k] for k in ("symbol","name","industry","exchange","country","type","match_score","sentiment_score")),int(e["title_subject"]),int(e["main_text_subject"]),canonical(e["quality_flags"]),canonical(e))
                        self.db.execute("INSERT INTO news_entities(version_id,entity_index,symbol,name,industry,exchange,country,type,match_score,sentiment_score,title_subject,main_text_subject,quality_flags_json,payload_json) VALUES("+",".join("?" for _ in args)+")",args);counts["entities_new"]+=1
                self.db.execute("INSERT INTO article_observations(uuid,version_id,query_id,raw_ref,article_index,observed_at_utc,quality_flags_json) VALUES(?,?,?,?,?,?,?)",(uid,version,query_id,raw_ref,index,observed,canonical(flags)));counts["observations"]+=1
        counts["versions"]=counts["versions_new"]
        return counts

    def visible_articles(self,cutoff,*,pit_mode="observed"):
        cutoff=stamp(cutoff)
        if pit_mode not in ("observed","published_reconstruction"):
            raise PipelineError("Unsupported visibility mode", "INVALID_PIT_MODE")
        clause=" AND v.observed_at_utc<=? AND a.first_seen_at_utc<=?" if pit_mode=="observed" else ""
        args=(cutoff,cutoff,cutoff) if pit_mode=="observed" else (cutoff,)
        rows=self.db.execute("SELECT v.*,a.first_seen_at_utc FROM article_versions v JOIN news_articles a USING(uuid) WHERE v.published_at_utc IS NOT NULL AND v.published_at_utc<=?"+clause+" ORDER BY v.uuid,v.observed_at_utc DESC,v.version_id DESC",args)
        result=[];seen=set()
        for row in rows:
            if row["uuid"] in seen:continue
            seen.add(row["uuid"])
            r={k:row[k] for k in ("uuid","title","description","snippet","url","source","language","relevance_score","published_at_utc","first_seen_at_utc","observed_at_utc","query_id","raw_ref","event_cluster_id","event_cluster_rule","version_id")}
            r["quality_flags"]=json.loads(row["quality_flags_json"])
            r["entities"]=[json.loads(e[0]) for e in self.db.execute("SELECT payload_json FROM news_entities WHERE version_id=? ORDER BY entity_index",(row["version_id"],))]
            r["pit_mode"]=pit_mode;r["pit_verified"]=pit_mode=="observed"
            if pit_mode=="published_reconstruction":r["quality_flags"].append("PIT_UNVERIFIED")
            obs_args=(row["version_id"],cutoff) if pit_mode=="observed" else (row["version_id"],)
            associations=self.db.execute("SELECT query_id FROM article_observations WHERE version_id=?"+(" AND observed_at_utc<=?" if pit_mode=="observed" else "")+" ORDER BY observation_id DESC",obs_args).fetchall()
            r["query_ids"]=list(dict.fromkeys(x[0] for x in associations))
            if r["query_ids"]:r["query_id"]=r["query_ids"][0]
            result.append(r)
        return result

    def rows_for_audit(self):
        counts={t:self.db.execute("SELECT COUNT(*) FROM "+t).fetchone()[0] for t in TABLES}
        symbols=Counter();industries=Counter();days=Counter();flags=Counter();allflags=Counter();cross=0;seen=set()
        for row in self.db.execute("SELECT * FROM article_versions ORDER BY uuid,observed_at_utc DESC,version_id DESC"):
            fs=json.loads(row["quality_flags_json"]);allflags.update(fs)
            if row["uuid"] in seen:continue
            seen.add(row["uuid"]);flags.update(fs);cross+=int("CROSS_INDUSTRY_ENTITIES" in fs)
            if row["published_at_utc"]:days[row["published_at_utc"][:10]]+=1
            entities=self.db.execute("SELECT symbol,industry FROM news_entities WHERE version_id=?",(row["version_id"],)).fetchall()
            symbols.update({r[0] for r in entities if r[0]});industries.update({r[1] for r in entities if r[1]})
        orphan=self.db.execute("SELECT COUNT(*) FROM article_observations WHERE uuid IS NULL").fetchone()[0]
        return dict(counts=counts,by_symbol=dict(symbols),by_industry=dict(industries),by_publication_day=dict(days),
            quality_flags_latest=dict(flags),quality_flags_all_versions=dict(allflags),cross_industry_articles=cross,
            invalid_uuid_observations=orphan,duplicate_uuid_observations=counts["article_observations"]-orphan-counts["news_articles"],
            versions_per_uuid={r[0]:r[1] for r in self.db.execute("SELECT uuid,COUNT(*) FROM article_versions GROUP BY uuid")},
            semantics="Latest collected snapshot per UUID, not an as-of training view; symbol/industry counts are distinct articles, not mentions.",
            cluster_rule="UUID continuity; otherwise exact canonical URL or normalized long title within 24 publication hours, using only already-observed cluster keys; no retroactive reassignment.")
