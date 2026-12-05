"""Read-only system_logs -> IST hourly files. No database writes or credentials."""
import functools
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

LOGGER = logging.getLogger(__name__)
# Windows has no IANA timezone database by default. Asia/Kolkata is UTC+05:30
# for all modern device records; use the same fixed IST offset as app.py.
IST = timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")
SERVICES = ("aphid.service", "wind-data-sync.service")
MARKER = "# Supabase system_logs (IST Asia/Kolkata)"
ROW_PREFIX = "#DBLOG "
_THREAD_LOCK = threading.RLock()
_STOP = threading.Event()
_WORKER = None
QUOTA_RETRY_SECONDS = 6 * 60 * 60
_QUOTA_RETRY_AT = 0.0

@contextmanager
def file_lock(root):
    """Serialize DB and legacy storage log writers, including Windows processes."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with _THREAD_LOCK:
        with open(root / ".system-log-sync.lock", "a+b") as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def serialized_log_writer(root):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if time.monotonic() < _QUOTA_RETRY_AT:
                return
            try:
                with file_lock(root):
                    return function(*args, **kwargs)
            except Exception:
                LOGGER.exception("Log writer failed; retry on next run")
        return wrapped
    return decorate


def database_managed(path):
    if not Path(path).exists():
        return False
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return any(line.rstrip("\r\n") == MARKER for line in handle)


def parse_timestamp(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Timezone missing: refusing to guess or shift timestamp")
    return stamp.astimezone(IST)


def record_entry(row):
    stamp = parse_timestamp(row.get("recorded_at"))
    canonical = {key: row.get(key) for key in
                 ("device_id", "service", "recorded_at", "log_level", "message", "raw_log")}
    key = row.get("log_hash") or hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {"key": str(key), "timestamp": stamp.isoformat(timespec="microseconds"),
            "service": row["service"], "level": row.get("log_level"),
            "message": row.get("message"), "raw_log": row.get("raw_log")}


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=".dbsync-", delete=False) as out:
            temporary = Path(out.name)
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def merge_hour(path, incoming):
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    legacy = []
    entries = {}
    for line in original.splitlines():
        if line == MARKER:
            continue
        if line.startswith(ROW_PREFIX):
            try:
                entry = json.loads(line[len(ROW_PREFIX):])
                parse_timestamp(entry["timestamp"])
                entries[entry["key"]] = entry
                continue
            except (ValueError, KeyError, TypeError):
                pass  # Preserve malformed pre-existing content, never discard it.
        legacy.append(line)
    entries.update(incoming)
    ordered = sorted(entries.values(), key=lambda entry: (parse_timestamp(entry["timestamp"]), entry["key"]))
    # Retain pre-existing non-DB text verbatim as a legacy section. Generated
    # records are one JSON line each, so multiline messages cannot split entries.
    lines = legacy + [MARKER] + [ROW_PREFIX + json.dumps(entry, ensure_ascii=False, sort_keys=True)
                                for entry in ordered]
    text = "\n".join(lines) + "\n"
    if text != original:
        atomic_write(path, text)
        return True
    return False


def quota_restricted(value):
    """Inspect returned payloads and SDK exceptions without assuming Response.text."""
    seen = set()
    def inspect(item, depth=0):
        if item is None or depth > 6 or id(item) in seen:
            return False
        seen.add(id(item))
        if isinstance(item, Mapping):
            if any(str(item.get(key, "")) == "402" for key in
                   ("status", "status_code", "statusCode", "code")):
                return True
            return any(inspect(part, depth + 1) for part in item.values())
        if isinstance(item, (list, tuple)):
            return any(inspect(part, depth + 1) for part in item)
        if isinstance(item, (str, bytes)):
            text = str(item).lower()
            return ("exceed_egress_quota" in text or
                    "egress quota" in text or "quota exceeded" in text or
                    bool(re.search(r"\b(?:http[ /:]*)?402\b", text)))
        for name in ("status_code", "status", "code"):
            if str(getattr(item, name, "")) == "402":
                return True
        for name in ("response", "_raw_error", "args", "__cause__", "__context__",
                     "message", "details", "text", "content"):
            try:
                if inspect(getattr(item, name, None), depth + 1):
                    return True
            except Exception:
                pass  # Some response properties raise if their body is unread.
        try:
            payload = getattr(item, "json", None)
            if callable(payload) and inspect(payload(), depth + 1):
                return True
        except Exception:
            pass
        return False
    return inspect(value)


class QuotaRestrictedError(RuntimeError):
    pass


class LogStorageResponses:
    """Log-only SDK boundary; do not patch the shared Storage/image client."""
    def __init__(self, storage):
        self.storage = storage

    def _call(self, operation, *args):
        global _QUOTA_RETRY_AT
        if time.monotonic() < _QUOTA_RETRY_AT:
            raise QuotaRestrictedError("Supabase log sync is paused for quota cooldown")
        try:
            response = getattr(self.storage, operation)(*args)
            # Normalize object responses without touching an assumed .text field.
            if not isinstance(response, (Mapping, list, bytes, bytearray)):
                if operation == "download":
                    response = getattr(response, "content", response)
                else:
                    parser = getattr(response, "json", None)
                    response = parser() if callable(parser) else getattr(response, "data", response)
            if isinstance(response, Mapping) and quota_restricted(
                    {key: value for key, value in response.items() if key != "data"}):
                raise QuotaRestrictedError("Supabase log Storage quota restriction")
            if isinstance(response, Mapping):
                response = response.get("data", response)
            expected = list if operation == "list" else (bytes, bytearray)
            if not isinstance(response, expected):
                raise ValueError("Unexpected log Storage response")
            return response
        except Exception as exc:
            # The SDK's dict.text AttributeError retains the HTTP error in its
            # exception chain; classify that original response, not the parser bug.
            if isinstance(exc, QuotaRestrictedError) or quota_restricted(exc):
                _QUOTA_RETRY_AT = time.monotonic() + QUOTA_RETRY_SECONDS
                raise QuotaRestrictedError("Supabase quota restricted; local logs retained; retry in 6 hours") from exc
            raise

    def list(self, *args):
        return self._call("list", *args)

    def download(self, *args):
        return self._call("download", *args)


def response_rows(response):
    rows = response.get("data") if isinstance(response, Mapping) else getattr(response, "data", None)
    # Successful log messages can themselves mention HTTP 402; inspect error
    # envelopes, never the content of successfully returned log records.
    status = (response.get("status_code", response.get("status")) if isinstance(response, Mapping)
              else getattr(response, "status_code", None))
    if str(status) == "402":
        raise QuotaRestrictedError("Supabase quota restriction (HTTP 402)")
    if isinstance(rows, list):
        return rows
    if quota_restricted(response):
        raise QuotaRestrictedError("Supabase quota restriction (HTTP 402)")
    raise ValueError("Unexpected system_logs response")


def sync_system_logs(client, upload_dir, page_size=500):
    """Full paginated reconciliation recovers gaps and arbitrarily late inserts.

    Fetch completes before local writes. Retain local records absent from DB.
    No high-water mark can accidentally strand old/backfilled records.
    """
    global _QUOTA_RETRY_AT
    stats = {"fetched": 0, "invalid": 0, "files_changed": 0, "services": {s: 0 for s in SERVICES}}
    try:
        with file_lock(upload_dir):
            remaining = _QUOTA_RETRY_AT - time.monotonic()
            if remaining > 0:
                stats.update(ok=False, quota_restricted=True, retry_after=remaining)
                return stats
            groups = {}
            offset = 0
            while True:
                response = (client.table("system_logs").select("*")
                            .eq("device_id", "PI5-001").in_("service", list(SERVICES))
                            .order("id").range(offset, offset + page_size - 1).execute())
                rows = response_rows(response)
                for row in rows:
                    stats["fetched"] += 1
                    try:
                        if row.get("device_id") != "PI5-001" or row.get("service") not in SERVICES:
                            continue
                        entry = record_entry(row)
                        stamp = parse_timestamp(entry["timestamp"])
                        path = (Path(upload_dir) / "PI5-001" / "logs" / stamp.strftime("%Y-%m-%d") /
                                (stamp.strftime("%H") + "-00_to_" + stamp.strftime("%H") + "-59.log"))
                        groups.setdefault(path, {})[entry["key"]] = entry
                        stats["services"][row["service"]] += 1
                    except (ValueError, TypeError, KeyError):
                        stats["invalid"] += 1
                        LOGGER.warning("Skipping invalid system_logs record id=%s", row.get("id"))
                if not rows:
                    break
                # Continue until empty, even if Supabase caps pages below page_size.
                offset += len(rows)
            for path, entries in groups.items():
                stats["files_changed"] += int(merge_hour(path, entries))
        _QUOTA_RETRY_AT = 0.0
        stats["ok"] = True
    except Exception as exc:
        stats["ok"] = False
        stats["error"] = type(exc).__name__
        if isinstance(exc, QuotaRestrictedError) or quota_restricted(exc):
            _QUOTA_RETRY_AT = time.monotonic() + QUOTA_RETRY_SECONDS
            stats.update(quota_restricted=True, retry_after=QUOTA_RETRY_SECONDS)
            LOGGER.warning("Supabase quota restricted; retained local logs, retry in %s seconds", QUOTA_RETRY_SECONDS)
        else:
            LOGGER.exception("Database log sync failed; retained files, retry next hour")
    LOGGER.info("Database log sync: %s", stats)
    return stats


def seconds_to_next_hour(now=None):
    now = now or datetime.now(IST)
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    return max(1, (next_hour - now).total_seconds())


def start_log_sync(client, upload_dir):
    global _WORKER
    if _WORKER is not None and _WORKER.is_alive():
        return
    _STOP.clear()
    def run():
        while not _STOP.is_set():
            stats = sync_system_logs(client, upload_dir)
            delay = stats.get("retry_after") if stats.get("quota_restricted") else seconds_to_next_hour()
            if _STOP.wait(delay):
                break
    _WORKER = threading.Thread(target=run, name="system-logs-hourly-sync", daemon=True)
    _WORKER.start()


def stop_log_sync():
    _STOP.set()
