"""Original recovery/checkpoint pipeline with an explicit record iterator boundary."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from .source import DEFAULT_TEXT_POLICY
from .store import EmbeddingStore, batches, checked_vector, now


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def single_writer(directory):
    with (directory / "writer.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This embedding namespace already has an active writer") from exc
        yield


def encode_with_recovery(encoder, inputs, batch_size, retries, log):
    try:
        values = encoder.encode([row["text"] for row in inputs], batch_size=batch_size)
        if len(values) != len(inputs):
            raise ValueError("Encoder returned a different number of results")
        for item in values:
            checked_vector(item.vector)
            if not (0 < item.chunk_count <= item.token_count):
                raise ValueError("Encoder returned invalid token or chunk counts")
        return [(row["text_hash"], value) for row, value in zip(inputs, values)], []
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"[:800]
        memory_error = isinstance(exc, MemoryError) or "out of memory" in detail.casefold()
        log("batch_failure", input_count=len(inputs), batch_size=batch_size,
            retries_left=retries, memory_error=memory_error, error=detail)
    if memory_error:
        cleanup = getattr(encoder, "clear_device_cache", None)
        if cleanup is not None:
            cleanup()
        if batch_size > 1:
            return encode_with_recovery(encoder, inputs, max(1, batch_size // 2), retries, log)
    if retries:
        time.sleep(0.5)
        return encode_with_recovery(encoder, inputs, batch_size, retries - 1, log)
    if len(inputs) == 1:
        return [], [(inputs[0]["text_hash"], detail)]
    middle = len(inputs) // 2
    left = encode_with_recovery(encoder, inputs[:middle], batch_size, 0, log)
    right = encode_with_recovery(encoder, inputs[middle:], batch_size, 0, log)
    return left[0] + right[0], left[1] + right[1]


def run_records(records, output, encoder, text_policy=DEFAULT_TEXT_POLICY, *,
                batch_size=64, checkpoint_size=256, retries=1,
                source_id="caller-supplied"):
    """Index a cumulative, caller-supplied version sequence in bounded units.

    No archive adapter, source path or credential discovery is provided.
    Existing source versions cannot silently disappear from a reused namespace.
    """
    if min(batch_size, checkpoint_size) < 1 or retries < 0:
        raise ValueError("Batch sizes must be positive and retries nonnegative")
    if not isinstance(source_id, str) or not source_id or any(c not in
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-" for c in source_id):
        raise ValueError("source_id must be a non-path provenance label")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    started = time.monotonic()
    with EmbeddingStore(Path(output).resolve(), encoder.spec, text_policy) as store, single_writer(store.directory):
        log_path = store.directory / "progress.jsonl"
        manifest_path = store.directory / "manifest.json"

        def log(event, **data):
            record = {"utc": now(), "run_id": run_id, "event": event, **data}
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

        run_config = {"source": {"label": source_id}, "batch_size": batch_size,
                      "checkpoint_size": checkpoint_size, "retries": retries,
                      "namespace": store.namespace, "identity": store.spec}
        store.start_run(run_id, run_config)
        log("run_start", **run_config)
        with store.db:
            store.db.execute("UPDATE runs SET phase='RECOVERED_UNCLEAN_EXIT' "
                             "WHERE phase='RUNNING' AND run_id<>?", (run_id,))
        source_fully_registered = False

        def publish(status, **extra):
            manifest = {**run_config, **store.stats(), **extra, "status": status,
                        "run_id": run_id, "source_fully_registered": source_fully_registered,
                        "updated_at": now(), "elapsed_seconds": round(time.monotonic()-started, 3),
                        "index": store.path.name, "progress_log": log_path.name}
            atomic_json(manifest_path, manifest)
            return manifest

        try:
            seen, cohort = 0, sha256()
            for batch in batches(records, 2048):
                if any(item.text_field_policy != text_policy for item in batch):
                    raise ValueError("Record text policy differs from the index text policy")
                store.register(batch)
                seen += len(batch)
                for item in batch:
                    cohort.update(json.dumps(asdict(item), sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode() + b"\n")
            registered_count = store.db.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
            if seen != registered_count:
                raise ValueError("Use a cumulative record sequence or a separate output root")
            run_config["source"]["cohort_sha256"] = cohort.hexdigest()
            source_fully_registered = True
            publish("RUNNING")
            checkpoint = 0
            while inputs := store.next_inputs(run_id, checkpoint_size):
                results, failures = encode_with_recovery(encoder, inputs, batch_size, retries, log)
                store.save(run_id, results, failures)
                checkpoint += 1
                log("checkpoint", checkpoint=checkpoint, successful=len(results), failed=len(failures))
                publish("RUNNING", checkpoint=checkpoint)
            stats = store.stats()
            status = "COMPLETE" if not stats["distinct_inputs_by_status"].get("FAILED", 0) else "INCOMPLETE_FAILURES"
            store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            store.finish_run(run_id, status, run_config)
            store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            report = publish(status, index_bytes=store.path.stat().st_size)
            log("run_end", status=status, stats=stats)
            return manifest_path, report
        except BaseException as exc:
            status = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "BLOCKED"
            reason = f"{type(exc).__name__}: {exc}"
            store.finish_run(run_id, status, {**run_config, "error": reason})
            publish(status, error=reason)
            log("run_end", status=status, error=reason)
            raise
