# language: Python, file: main.py, runtime: Python 3.10+
# deps: fastapi uvicorn boto3 s3fs pyarrow
# run: uvicorn main:app --host 0.0.0.0 --port 8000
"""
AllIndiaDB — Aadhar / ID / Number API (v6.0.0)

Speed architecture
------------------
1. LOCAL REPLICA: every S3 object (SQLite DBs + parquet files) is downloaded once
   into LOCAL_CACHE_DIR, in the background, in parallel; a watcher re-downloads a file
   whenever its ETag changes. Queries then run on local disk:
     - SQLite  -> native sqlite3, indexed lookups (milliseconds)
     - Parquet -> local file, candidate columns + row-group stats pruning
2. REMOTE FALLBACK (replica still warming / file bigger than limit):
     - 64KB block reads instead of 4KB page reads  (16x fewer S3 round-trips)
     - LRU block cache + schema/context cache + parallel B-tree page walk
3. All SQLite DBs + all parquet datasets are queried CONCURRENTLY; parquet files too.
4. LRU result cache (RESULT_CACHE_TTL) — repeated lookups are instant.

Number support
--------------
- `alt` / `alternate_number` / `alt_mobile` ... columns are no longer stripped from the
  response: full row data is returned.
- Every row carries `number_info` (primary number + alternate numbers + all numbers).
- `/db/lookup-number` searches every number-like column.
- `/db/lookup-id` searches id-like AND number-like columns.
- Numbers match with or without +91 / 91 / 0 prefix and with spaces / dashes / brackets.
"""

import concurrent.futures
import hashlib
import json
import logging
import os
import re
import sqlite3
import struct
import tempfile
import threading
import time
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Header, HTTPException

logger = logging.getLogger("allindiadb.aadhar")
logging.basicConfig(level=logging.INFO)

# ─── CONFIG ───
ENDPOINT_URL = os.getenv("HF_S3_ENDPOINT", "https://anandsinghsarkar.s3.hf.co")
BUCKET_NAME = os.getenv("HF_BUCKET_NAME", "allindiadb")
ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
API_KEY = os.getenv("API_KEY")

SQLITE_DATABASES = {
    "users_data.db": {
        "object_key": os.getenv("HF_OBJECT_USERS", "users_data.db"),
        "table": os.getenv("HF_TABLE_USERS", "users"),
    },
    "users1_data.db": {
        "object_key": os.getenv("HF_OBJECT_USERS1", "users1_data.db"),
        "table": os.getenv("HF_TABLE_USERS1", "users"),
    },
}

PARQUET_DATASETS = {
    "idx_aadhar": {
        "keys": [
            "idx_aadhar.3.parquet", "idx_aadhar.4.parquet",
            "idx_aadhar.5.parquet", "idx_aadhar.6.parquet",
        ],
        "search_columns": [
            "aadhar", "aadhaar", "aadhar_number", "aadhaar_number",
            "uid", "uidai", "id", "id_number", "aadhar_no", "aadhaar_no",
        ],
    },
}

# ─── tunables ───
LOOKUP_WORKERS = int(os.getenv("LOOKUP_WORKERS", "24"))
MAX_MATCHES = int(os.getenv("MAX_MATCHES", "500"))

LOCAL_REPLICA = os.getenv("LOCAL_REPLICA", "1").strip().lower() not in {"0", "false", "no", "off"}
def _default_cache_dir() -> Path:
    env = os.getenv("LOCAL_CACHE_DIR")
    if env:
        return Path(env)
    here = Path.cwd() / "cache"
    try:
        here.mkdir(parents=True, exist_ok=True)
        probe = here / ".write-test"
        probe.write_bytes(b"ok")
        probe.unlink()
        return here
    except Exception:
        return Path(tempfile.gettempdir()) / "allindiadb_cache"


CACHE_DIR = _default_cache_dir()
MAX_LOCAL_FILE_BYTES = int(float(os.getenv("MAX_LOCAL_FILE_MB", "512")) * 1024 * 1024)
MAX_TOTAL_LOCAL_BYTES = int(float(os.getenv("MAX_TOTAL_LOCAL_MB", "1024")) * 1024 * 1024)
REPLICA_REFRESH_SECONDS = float(os.getenv("REPLICA_REFRESH_SECONDS", "300"))
REPLICA_WAIT_SECONDS = float(os.getenv("REPLICA_WAIT_SECONDS", "1.0"))
REPLICA_DOWNLOAD_CONCURRENCY = int(os.getenv("REPLICA_DOWNLOAD_CONCURRENCY", "8"))

PAGE_SIZE = 4096
REMOTE_BLOCK_PAGES = max(1, int(os.getenv("REMOTE_BLOCK_PAGES", "16")))
BLOCK_SIZE = PAGE_SIZE * REMOTE_BLOCK_PAGES
PAGE_CACHE_TTL = float(os.getenv("PAGE_CACHE_TTL", "300"))
PAGE_CACHE_LIMIT = int(os.getenv("PAGE_CACHE_LIMIT", "2048"))
DB_CONTEXT_CACHE_TTL = float(os.getenv("DB_CONTEXT_CACHE_TTL", "300"))
OBJECT_SIZE_CACHE_TTL = float(os.getenv("OBJECT_SIZE_CACHE_TTL", "300"))
PARQUET_FOOTER_CACHE_TTL = float(os.getenv("PARQUET_FOOTER_CACHE_TTL", "300"))

RESULT_CACHE_TTL = float(os.getenv("RESULT_CACHE_TTL", "120"))
RESULT_CACHE_LIMIT = int(os.getenv("RESULT_CACHE_LIMIT", "2048"))

SCAN_MAX_DB_MB = float(os.getenv("SCAN_MAX_DB_MB", "400"))
SCAN_TIMEOUT_SECONDS = float(os.getenv("SCAN_TIMEOUT_SECONDS", "2.5"))

BUILD_NUMBER_INDEX = os.getenv("BUILD_NUMBER_INDEX", "1").strip().lower() not in {"0", "false", "no", "off"}
NUMBER_INDEX_MAX_ROWS = int(os.getenv("NUMBER_INDEX_MAX_ROWS", "3000000"))
NUMBER_INDEX_MAX_SECONDS = float(os.getenv("NUMBER_INDEX_MAX_SECONDS", "120"))
NUMBER_INDEX_MAX_MB = float(os.getenv("NUMBER_INDEX_MAX_MB", "256"))

ID_FIELD_NAMES = (
    "aadhar", "aadhaar", "aadhar_number", "aadhaar_number",
    "uid", "uidai", "id", "id_number", "aadhar_no", "aadhaar_no",
    "aadhar_id", "aadhaar_id", "enrollment_number", "enrollment_no",
    "eid", "vid",
)

NUMBER_FIELD_NAMES = (
    "number", "mobile", "mobile_number", "mobile_no",
    "phone", "phone_number", "phone_no",
    "contact", "contact_number", "contact_no",
    "alt", "alternate", "alt_number", "alternate_number",
    "alt_mobile", "alternate_mobile", "alt_phone", "alt_contact",
    "alternate_contact", "other_number", "secondary_number",
    "whatsapp", "whatsapp_number", "number1", "number2",
    "number_1", "number_2", "cell", "cell_number", "telephone", "tel",
    "msisdn", "sim_number",
)

ID_COLUMN_SET = {n.lower() for n in ID_FIELD_NAMES}
NUMBER_COLUMN_SET = {n.lower() for n in NUMBER_FIELD_NAMES}

_META_KEYS = {
    "source_db", "source_dataset", "source_file", "source_type",
    "found_in", "formatted_address", "number_info",
}
_ALT_HINTS = ("alt", "alternate", "other", "secondary")

# ─── helper: column classification ───
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


def _tokens(low: str) -> set:
    return {t for t in _TOKEN_SPLIT.split(low) if t}


def _is_id_column(name) -> bool:
    if not name:
        return False
    low = str(name).strip().lower()
    if low in _META_KEYS:
        return False
    if low in ID_COLUMN_SET:
        return True
    if "aadhar" in low or "aadhaar" in low or "uidai" in low:
        return True
    toks = _tokens(low)
    if toks & {"uid", "eid", "vid"}:
        return True
    if low == "id":
        return True
    if "id" in toks and (toks & {"number", "num", "no", "card"}):
        return True
    return False


def _is_number_column(name) -> bool:
    if not name:
        return False
    low = str(name).strip().lower()
    if low in _META_KEYS:
        return False
    if _is_id_column(name):
        return False
    if low in NUMBER_COLUMN_SET:
        return True
    toks = _tokens(low)
    if toks & {"number", "mobile", "phone", "contact", "whatsapp", "cell",
               "telephone", "tel", "sim", "msisdn"}:
        return True
    if toks & {"alt", "alternate"} and toks & {"number", "num", "no", "mobile", "phone", "contact"}:
        return True
    return False


def _norm_digits(value) -> str:
    if value is None:
        return ""
    return re.sub(r"\D", "", str(value))


def _digits_variants(digits: str) -> set:
    """Phone-number variants: with / without 91 and 0 prefix."""
    out = set()
    if not digits:
        return out
    out.add(digits)
    if len(digits) == 10:
        out.add("91" + digits)
        out.add("0" + digits)
    elif len(digits) == 12 and digits.startswith("91"):
        out.add(digits[2:])
        out.add("0" + digits[2:])
    elif len(digits) == 11 and digits.startswith("0"):
        out.add(digits[1:])
    return out


def _match_value_strings(target: str, allow_variants: bool = True) -> list:
    """Candidate raw values to compare against (strings, plus int forms)."""
    raw = target.strip()
    digits = _norm_digits(raw)
    vals = []

    def add(v):
        if v is None or v == "":
            return
        if v not in vals:
            vals.append(v)

    add(raw)
    if digits:
        add(digits)
        if allow_variants:
            for v in _digits_variants(digits):
                add(v)
    for v in list(vals):
        if isinstance(v, str) and v.isdigit():
            iv = int(v)
            if iv not in vals:
                vals.append(iv)
    return vals


def _clean_target(value: str) -> str:
    return re.sub(r"\s+", "", (value or "").strip())


def _json_safe(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _q(ident) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


# ─── S3 CLIENT ───
_S3 = None
_S3_LOCK = threading.Lock()


def s3_client():
    global _S3
    if _S3 is not None:
        return _S3
    if not ACCESS_KEY or not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Storage credentials are not configured")
    with _S3_LOCK:
        if _S3 is None:
            _S3 = boto3.client(
                "s3",
                endpoint_url=ENDPOINT_URL,
                aws_access_key_id=ACCESS_KEY,
                aws_secret_access_key=SECRET_KEY,
                config=Config(
                    region_name="us-east-1",
                    s3={"addressing_style": "path"},
                    connect_timeout=8,
                    read_timeout=60,
                    retries={"max_attempts": 3, "mode": "standard"},
                    max_pool_connections=max(64, LOOKUP_WORKERS * 4),
                    tcp_keepalive=True,
                ),
            )
    return _S3


_OBJECT_SIZE_CACHE = {}
_OBJECT_SIZE_LOCK = threading.Lock()


def _object_size(client, object_key: str) -> int:
    now = time.monotonic()
    with _OBJECT_SIZE_LOCK:
        cached = _OBJECT_SIZE_CACHE.get(object_key)
        if cached and now - cached[0] < OBJECT_SIZE_CACHE_TTL:
            return cached[1]
    head = client.head_object(Bucket=BUCKET_NAME, Key=object_key)
    size = int(head.get("ContentLength") or 0)
    with _OBJECT_SIZE_LOCK:
        _OBJECT_SIZE_CACHE[object_key] = (now, size)
    return size


def read_object_metadata(object_key: str | None = None):
    key = object_key or "users_data.db"
    started = time.perf_counter()
    response = s3_client().head_object(Bucket=BUCKET_NAME, Key=key)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    size = response.get("ContentLength")
    modified = response.get("LastModified")
    return {
        "connected": True, "object_found": True,
        "bucket": BUCKET_NAME, "object": key,
        "size_bytes": size,
        "last_modified": modified.isoformat() if modified else None,
        "request_latency_ms": latency_ms,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


# ─── LOCAL REPLICA (fast path) ───
class _ReplicaEntry:
    __slots__ = ("key", "path", "etag", "size", "last_modified",
                 "ready", "skipped", "error", "checked_at", "updated_at", "version")

    def __init__(self, key: str):
        self.key = key
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", key)
        self.path = CACHE_DIR / safe
        self.etag = None
        self.size = None
        self.last_modified = None
        self.ready = False
        self.skipped = False
        self.error = None
        self.checked_at = 0.0
        self.updated_at = None
        self.version = 0


_REPLICA: dict = {}
_REPLICA_LOCK = threading.Lock()
_KEY_LOCKS: dict = {}
_KEY_LOCKS_LOCK = threading.Lock()
_STOP = threading.Event()
_REFRESH_STARTED = False
_REFRESH_START_LOCK = threading.Lock()
_INFLIGHT = {}


def _replica_keys() -> list:
    keys = []
    for cfg in SQLITE_DATABASES.values():
        keys.append(cfg["object_key"])
    for cfg in PARQUET_DATASETS.values():
        for k in cfg.get("keys", []):
            keys.append(k)
    # de-dup, keep order
    seen = set()
    out = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _entry(key: str) -> _ReplicaEntry:
    with _REPLICA_LOCK:
        ent = _REPLICA.get(key)
        if ent is None:
            ent = _ReplicaEntry(key)
            _REPLICA[key] = ent
        return ent


def _key_lock(key: str) -> threading.Lock:
    with _KEY_LOCKS_LOCK:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[key] = lock
        return lock


def _total_replica_bytes() -> int:
    total = 0
    with _REPLICA_LOCK:
        for ent in _REPLICA.values():
            if ent.ready and ent.size:
                total += ent.size
    return total


def _replica_sync(key: str) -> _ReplicaEntry:
    """Head + (re)download one object into the local cache."""
    ent = _entry(key)
    if not LOCAL_REPLICA:
        ent.skipped = True
        return ent
    lock = _key_lock(key)
    with lock:
        client = s3_client()
        try:
            head = client.head_object(Bucket=BUCKET_NAME, Key=key)
        except (ClientError, BotoCoreError) as exc:
            ent.error = f"head failed: {exc}"
            ent.checked_at = time.time()
            return ent
        size = int(head.get("ContentLength") or 0)
        etag = str(head.get("ETag", "")).strip('"')
        ent.checked_at = time.time()
        ent.size = size
        ent.etag = etag
        lm = head.get("LastModified")
        ent.last_modified = lm.isoformat() if lm else None

        if size > MAX_LOCAL_FILE_BYTES:
            ent.skipped = True
            ent.error = f"too large for local replica ({size} bytes)"
            return ent

        if ent.ready and ent.path.exists() and ent.path.stat().st_size == size and ent.etag == etag:
            ent.skipped = False
            ent.error = None
            return ent

        if not (ent.ready and ent.path.exists()) and (_total_replica_bytes() + size) > MAX_TOTAL_LOCAL_BYTES:
            ent.skipped = True
            ent.error = "local replica budget exceeded"
            return ent

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = ent.path.with_name(ent.path.name + f".part-{os.getpid()}-{threading.get_ident()}")
        cfg = TransferConfig(
            multipart_threshold=8 * 1024 * 1024,
            multipart_chunksize=8 * 1024 * 1024,
            max_concurrency=REPLICA_DOWNLOAD_CONCURRENCY,
            use_threads=True,
        )
        try:
            client.download_file(BUCKET_NAME, key, str(tmp), Config=cfg)
            os.replace(tmp, ent.path)
            _remove_sidecars(str(ent.path))
            ent.ready = True
            ent.skipped = False
            ent.error = None
            ent.updated_at = time.time()
            ent.version += 1
            logger.info("replica updated: %s (%d bytes)", key, size)
        except Exception as exc:  # keep old file if we have one
            ent.error = f"download failed: {exc}"
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
        return ent


def _safe_sync(key: str):
    try:
        return _replica_sync(key)
    except Exception as exc:
        ent = _entry(key)
        ent.error = str(exc)
        return ent


def _warm_all(parallel: int = 4):
    keys = _replica_keys()
    if not keys:
        return
    workers = max(1, min(parallel, len(keys)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="warm") as ex:
        list(ex.map(_safe_sync, keys))


def _schedule_all_sidecars():
    for cfg in SQLITE_DATABASES.values():
        try:
            local = _local_source(cfg["object_key"])
            if local:
                _schedule_sidecar(local, cfg["table"])
        except Exception:
            continue


def _refresh_loop():
    _warm_all(parallel=REPLICA_DOWNLOAD_CONCURRENCY)
    _schedule_all_sidecars()
    while not _STOP.wait(REPLICA_REFRESH_SECONDS):
        _warm_all(parallel=2)
        _schedule_all_sidecars()


def _start_background_refresh():
    global _REFRESH_STARTED
    if not LOCAL_REPLICA:
        return
    with _REFRESH_START_LOCK:
        if _REFRESH_STARTED:
            return
        _REFRESH_STARTED = True
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        logger.warning("cannot create cache dir %s: %s", CACHE_DIR, exc)
    t = threading.Thread(target=_refresh_loop, name="replica-refresh", daemon=True)
    t.start()


def _local_source(key: str):
    """Return local file path if the replica for `key` is ready, else None.

    On the very first request for an object we kick a background download and
    wait at most REPLICA_WAIT_SECONDS for it; after that we fall back to the
    remote reader for this request (no blocking).
    """
    if not LOCAL_REPLICA:
        return None
    ent = _entry(key)
    if ent.ready and ent.path.exists() and not ent.skipped:
        return str(ent.path)
    if ent.skipped:
        return None
    if ent.checked_at == 0.0:
        ev = _INFLIGHT.get(key)
        if ev is None:
            ev = threading.Event()
            _INFLIGHT[key] = ev
            _start_background_refresh()

            def _run():
                try:
                    _safe_sync(key)
                finally:
                    ev.set()

            threading.Thread(target=_run, name=f"fetch-{key}", daemon=True).start()
    ev = _INFLIGHT.get(key)
    deadline = time.monotonic() + max(0.0, REPLICA_WAIT_SECONDS)
    while True:
        if ent.ready and ent.path.exists() and not ent.skipped:
            return str(ent.path)
        if ent.skipped or ent.checked_at > 0.0 or time.monotonic() >= deadline:
            return None
        if ev is not None and ev.is_set() and (ent.error or not ent.ready):
            return None
        time.sleep(0.03)


def _replica_signature():
    with _REPLICA_LOCK:
        items = []
        for key in _replica_keys():
            ent = _REPLICA.get(key)
            items.append((key, ent.version if ent else 0))
        return tuple(items)


# ─── SIDECAR NUMBER INDEX (normalized digits -> rowid) ───
_SIDECAR_LOCK = threading.Lock()
_SIDECAR_BUILDING = set()


def _sidecar_path(db_path: str) -> str:
    return db_path + ".numidx.db"


def _remove_sidecars(db_path: str):
    for suffix in (".numidx.db", ".numidx.db.building"):
        try:
            p = db_path + suffix
            if os.path.exists(p):
                os.unlink(p)
        except Exception:
            pass


def _sidecar_lookup(sc_path: str, keys: list, cap: int) -> list:
    if not keys:
        return []
    conn = sqlite3.connect(f"file:{quote(os.path.abspath(sc_path))}?mode=ro", uri=True, timeout=5.0)
    try:
        ph = ",".join("?" for _ in keys)
        cur = conn.execute(f"SELECT DISTINCT rid FROM numidx WHERE k IN ({ph}) LIMIT ?", (*keys, cap))
        return [int(r[0]) for r in cur.fetchall()]
    finally:
        conn.close()


def _build_sidecar(db_path: str, table: str, sc_path: str) -> bool:
    """Scan the local SQLite once and build a tiny digit->rowid index for every
    number-like column so number/alt-number lookups are O(1) even when the
    column has no SQLite index."""
    tmp = sc_path + ".building"
    conn = sqlite3.connect(f"file:{quote(os.path.abspath(db_path))}?mode=ro&immutable=1", uri=True, timeout=5.0)
    sc = None
    try:
        cur = conn.cursor()
        cur.execute(f"PRAGMA table_info({_q(table)})")
        cols = [r[1] for r in cur.fetchall()]
        if not cols:
            return False
        numcols = [c for c in cols if _is_number_column(c)]
        if not numcols:
            return False
        select_cols = ", ".join(_q(c) for c in numcols)
        for f in (tmp, tmp + "-journal", tmp + "-wal"):
            if os.path.exists(f):
                os.unlink(f)
        sc = sqlite3.connect(tmp)
        sc.execute("PRAGMA journal_mode=OFF")
        sc.execute("PRAGMA synchronous=OFF")
        sc.execute("PRAGMA temp_store=MEMORY")
        sc.execute("CREATE TABLE numidx (k TEXT NOT NULL, rid INTEGER NOT NULL)")
        started = time.monotonic()
        batch = []
        nrows = 0
        try:
            reader = conn.execute(f"SELECT rowid, {select_cols} FROM {_q(table)}")
        except sqlite3.OperationalError:
            return False  # WITHOUT ROWID table
        for rec in reader:
            rid = rec[0]
            for v in rec[1:]:
                if v is None:
                    continue
                d = _norm_digits(v)
                if d:
                    batch.append((d, int(rid)))
            nrows += 1
            if len(batch) >= 50000:
                sc.executemany("INSERT INTO numidx VALUES (?,?)", batch)
                batch = []
            if nrows >= NUMBER_INDEX_MAX_ROWS:
                break
            if (nrows & 0x3FFF) == 0 and (time.monotonic() - started) > NUMBER_INDEX_MAX_SECONDS:
                raise TimeoutError("sidecar build too slow")
        if batch:
            sc.executemany("INSERT INTO numidx VALUES (?,?)", batch)
        sc.execute("CREATE INDEX idx_numidx_k ON numidx(k)")
        sc.commit()
        sc.close()
        sc = None
        size = os.path.getsize(tmp)
        if size > NUMBER_INDEX_MAX_MB * 1024 * 1024:
            os.unlink(tmp)
            logger.info("number sidecar too big (%d bytes), skipped: %s", size, db_path)
            return False
        os.replace(tmp, sc_path)
        logger.info("number sidecar built: %s rows=%d size=%d", table, nrows, size)
        return True
    finally:
        try:
            if sc is not None:
                sc.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
        if os.path.exists(tmp) and not os.path.exists(sc_path):
            try:
                os.unlink(tmp)
            except Exception:
                pass


def _schedule_sidecar(db_path: str, table: str):
    if not BUILD_NUMBER_INDEX:
        return
    sc_path = _sidecar_path(db_path)
    if os.path.exists(sc_path):
        return
    token = (db_path, table)
    with _SIDECAR_LOCK:
        if token in _SIDECAR_BUILDING:
            return
        _SIDECAR_BUILDING.add(token)

    def _run():
        try:
            _build_sidecar(db_path, table, sc_path)
        except Exception as exc:
            logger.info("sidecar build skipped (%s): %s", os.path.basename(db_path), exc)
        finally:
            with _SIDECAR_LOCK:
                _SIDECAR_BUILDING.discard(token)

    threading.Thread(target=_run, name="sidecar-build", daemon=True).start()


# ─── SQLITE CORE (remote, block based B-tree reader) ───
def _sqlite_varint(data: bytes, offset: int):
    value = 0
    for i in range(9):
        byte = data[offset + i]
        if i == 8:
            return (value << 8) | byte, offset + 9
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, offset + i + 1
    raise ValueError("Invalid SQLite varint")


def _sqlite_record(payload: bytes):
    header_size, pos = _sqlite_varint(payload, 0)
    serials = []
    while pos < header_size:
        serial, pos = _sqlite_varint(payload, pos)
        serials.append(serial)
    body_pos = header_size
    values = []
    for serial in serials:
        if serial == 0:
            values.append(None); length = 0
        elif serial in (8, 9):
            values.append(0 if serial == 8 else 1); length = 0
        elif serial in (10, 11):
            raise ValueError("Reserved SQLite serial type")
        elif serial >= 12:
            length = (serial - 12) // 2 if serial % 2 == 0 else (serial - 13) // 2
            raw = payload[body_pos:body_pos + length]
            values.append(raw.decode("utf-8", errors="replace") if serial % 2 else raw.hex())
        else:
            length = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 8, 7: 8}[serial]
            raw = payload[body_pos:body_pos + length]
            if serial == 7:
                values.append(struct.unpack(">d", raw)[0])
            else:
                values.append(int.from_bytes(raw, "big", signed=True))
        body_pos += length
    return values


def _read_remote_range(client, object_key: str, start: int, length: int) -> bytes:
    response = client.get_object(Bucket=BUCKET_NAME, Key=object_key,
                                 Range=f"bytes={start}-{start + length - 1}")
    body = response["Body"]
    chunks = []
    remaining = length
    try:
        while remaining:
            chunk = body.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    finally:
        body.close()
    data = b"".join(chunks)
    if len(data) != length:
        raise ValueError(f"Short range read: expected {length}, received {len(data)}")
    return data


_BLOCK_CACHE = OrderedDict()
_BLOCK_CACHE_LOCK = threading.Lock()


def _remote_sqlite_page(client, object_key: str, page_number: int, stats: dict | None = None) -> bytes:
    if page_number < 1:
        raise ValueError("Invalid SQLite page number")
    block_no = (page_number - 1) // REMOTE_BLOCK_PAGES
    cache_key = (object_key, block_no)
    now = time.monotonic()
    block = None
    with _BLOCK_CACHE_LOCK:
        cached = _BLOCK_CACHE.get(cache_key)
        if cached and now - cached[0] < PAGE_CACHE_TTL:
            _BLOCK_CACHE.move_to_end(cache_key)
            block = cached[1]
            if stats is not None:
                stats["cache_hits"] = stats.get("cache_hits", 0) + 1
        elif cached:
            _BLOCK_CACHE.pop(cache_key, None)
    if block is None:
        size = _object_size(client, object_key)
        start = block_no * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, size)
        length = end - start
        if length <= 0:
            raise ValueError("SQLite page beyond end of object")
        block = _read_remote_range(client, object_key, start, length)
        with _BLOCK_CACHE_LOCK:
            _BLOCK_CACHE[cache_key] = (now, block)
            _BLOCK_CACHE.move_to_end(cache_key)
            while len(_BLOCK_CACHE) > PAGE_CACHE_LIMIT:
                _BLOCK_CACHE.popitem(last=False)
        if stats is not None:
            stats["remote_page_reads"] = stats.get("remote_page_reads", 0) + 1
    offset = (page_number - 1 - block_no * REMOTE_BLOCK_PAGES) * PAGE_SIZE
    data = block[offset:offset + PAGE_SIZE]
    if not data:
        raise ValueError("SQLite page out of range")
    return data


def _remote_schema_objects(client, object_key: str):
    page = _remote_sqlite_page(client, object_key, 1)
    if len(page) < 4096 or not page.startswith(b"SQLite format 3\x00") or page[100] != 0x0D:
        raise ValueError("Unsupported or unreadable SQLite schema page")
    count = int.from_bytes(page[103:105], "big")
    objects = []
    usable = 4096 - page[20]
    for i in range(count):
        ptr = int.from_bytes(page[108 + 2 * i:110 + 2 * i], "big")
        payload_size, pos = _sqlite_varint(page, ptr)
        _, pos = _sqlite_varint(page, pos)
        if payload_size > usable - 35 or pos + payload_size > len(page):
            raise ValueError("sqlite_schema overflow cell is unsupported")
        values = _sqlite_record(page[pos:pos + payload_size])
        if len(values) >= 5:
            objects.append({"type": values[0], "name": values[1], "table_name": values[2],
                            "root_page": values[3], "sql": values[4]})
    return objects


def _remote_key_compare(value, target: str) -> int:
    if isinstance(value, str):
        return (value > target) - (value < target)
    if isinstance(value, int) and target.isdigit():
        n = int(target)
        return (value > n) - (value < n)
    return 1


def _remote_find_index_entry_rowids(client, object_key: str, root_page: int, target: str,
                                    max_pages: int = 512, stats: dict | None = None):
    results = []
    pages_walked = 0
    visited = set()

    def read_page(n):
        nonlocal pages_walked
        if n in visited:
            return None
        visited.add(n)
        pages_walked += 1
        return _remote_sqlite_page(client, object_key, n, stats)

    stack = [(root_page, None, None)]
    while stack and pages_walked < max_pages:
        page_number, lo, hi = stack.pop()
        page = read_page(page_number)
        if page is None:
            continue
        page_type = page[0]
        if page_type == 0x0A:
            count = int.from_bytes(page[3:5], "big")
            for i in range(count):
                offset = int.from_bytes(page[8 + 2 * i:10 + 2 * i], "big")
                payload_size, pos = _sqlite_varint(page, offset)
                if payload_size > len(page) or pos + payload_size > len(page):
                    continue
                values = _sqlite_record(page[pos:pos + payload_size])
                if not values:
                    continue
                key = values[0]
                if lo is not None and _remote_key_compare(key, lo) <= 0:
                    continue
                if hi is not None and _remote_key_compare(key, hi) > 0:
                    continue
                if _remote_key_compare(key, target) == 0 and isinstance(values[-1], int):
                    results.append(values[-1])
            continue
        if page_type != 0x02:
            raise ValueError(f"Unexpected index page type: {page_type}")
        count = int.from_bytes(page[3:5], "big")
        right_child = int.from_bytes(page[8:12], "big")
        children = []
        for i in range(count):
            offset = int.from_bytes(page[12 + 2 * i:14 + 2 * i], "big")
            child = int.from_bytes(page[offset:offset + 4], "big")
            payload_size, pos = _sqlite_varint(page, offset + 4)
            sep_key = None
            if payload_size <= len(page) and pos + payload_size <= len(page):
                vals = _sqlite_record(page[pos:pos + payload_size])
                if vals:
                    sep_key = vals[0]
            children.append((child, sep_key))
        children.append((right_child, None))
        for i, (child, sep_key) in enumerate(children):
            child_lo = lo if i == 0 else children[i - 1][1]
            child_hi = hi if sep_key is None else sep_key
            if child_lo is not None and _remote_key_compare(target, child_lo) <= 0 and i > 0:
                continue
            if child_hi is not None and _remote_key_compare(target, child_hi) > 0:
                continue
            stack.append((child, child_lo, child_hi))
    seen = set()
    unique = []
    for r in results:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique, pages_walked


def _remote_table_lookup_by_rowid(client, object_key: str, root_page: int, target_rowid: int,
                                  max_pages: int = 64, stats: dict | None = None):
    page_number = root_page
    visited = set()
    for _ in range(max_pages):
        if page_number in visited:
            raise ValueError("Table B-tree cycle detected")
        visited.add(page_number)
        page = _remote_sqlite_page(client, object_key, page_number, stats)
        page_type = page[0]
        if page_type == 0x0D:
            count = int.from_bytes(page[3:5], "big")
            low, high = 0, count - 1
            while low <= high:
                mid = (low + high) // 2
                offset = int.from_bytes(page[8 + 2 * mid:10 + 2 * mid], "big")
                payload_size, pos = _sqlite_varint(page, offset)
                rowid, pos = _sqlite_varint(page, pos)
                if rowid == target_rowid:
                    usable = 4096 - page[20]
                    max_local = usable - 35
                    if payload_size <= max_local and pos + payload_size <= 4096:
                        return _sqlite_record(page[pos:pos + payload_size])
                    return _remote_read_overflow_record(client, object_key, page, pos, payload_size, usable, stats)
                if rowid < target_rowid:
                    low = mid + 1
                else:
                    high = mid - 1
            return None
        if page_type == 0x05:
            count = int.from_bytes(page[3:5], "big")
            right_child = int.from_bytes(page[8:12], "big")
            low, high = 0, count - 1
            chosen = right_child
            while low <= high:
                mid = (low + high) // 2
                offset = int.from_bytes(page[12 + 2 * mid:14 + 2 * mid], "big")
                child = int.from_bytes(page[offset:offset + 4], "big")
                key, _ = _sqlite_varint(page, offset + 4)
                if target_rowid <= key:
                    chosen = child
                    high = mid - 1
                else:
                    low = mid + 1
            page_number = chosen
            continue
        raise ValueError(f"Unexpected table B-tree page type: {page_type}")
    raise ValueError("Table B-tree traversal exceeded safety limit")


def _remote_read_overflow_record(client, object_key: str, page, pos, payload_size, usable, stats):
    max_local = usable - 35
    local_size = max_local - ((max_local - 12) % (usable - 4))
    local = page[pos:pos + local_size]
    rest = payload_size - local_size
    next_page = int.from_bytes(page[pos + local_size:pos + local_size + 4], "big")
    chunks = [local]
    guard = 0
    while rest > 0 and next_page:
        if guard > 10000:
            raise ValueError("Overflow chain exceeded safety limit")
        guard += 1
        overflow = _remote_sqlite_page(client, object_key, next_page, stats)
        chunk = overflow[4:4 + min(rest, usable - 4)]
        chunks.append(chunk)
        rest -= len(chunk)
        next_page = int.from_bytes(overflow[0:4], "big")
    return _sqlite_record(b"".join(chunks))


def _parse_column_names(table_sql: str):
    col_block = re.search(r"\((.*)\)\s*$", table_sql or "", flags=re.DOTALL)
    names = []
    if not col_block:
        return names
    depth = 0
    token = ""
    for ch in col_block.group(1):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            names.append(token.strip()); token = ""
        else:
            token += ch
    if token.strip():
        names.append(token.strip())
    result = []
    for part in names:
        tokens = part.split()
        if not tokens:
            continue
        ident = tokens[0].strip('"[]`')
        if ident.upper() in {"PRIMARY", "UNIQUE", "CHECK", "FOREIGN", "CONSTRAINT"}:
            continue
        result.append(ident)
    return result


def _fmt_address(addr):
    if not isinstance(addr, str):
        return addr
    parts = [p.strip() for p in addr.split("!") if p and p.strip()]
    return ", ".join(parts)


def _find_index_for_column(objects: list, table_name: str, target_column: str):
    for obj in objects:
        if obj["type"] != "index" or obj.get("table_name") != table_name:
            continue
        sql = obj.get("sql") or ""
        m = re.search(
            r'\bON\s+(?:' + re.escape(table_name) + r'|"' + re.escape(table_name) + r'"|\[' + re.escape(table_name) + r'\])\s*\(\s*(?:"([^"]+)"|\[([^\]]+)\]|([A-Za-z_][A-Za-z0-9_]*))',
            sql, flags=re.IGNORECASE,
        )
        if not m:
            continue
        col = next((c for c in m.groups() if c), None)
        if col and col.lower() == target_column.lower():
            return obj
    return None


# ─── DB CONTEXT CACHE (remote path) ───
_DB_CONTEXT_CACHE = {}
_DB_CONTEXT_LOCK = threading.Lock()


def _db_context_cached(client, db_name: str, db_config: dict):
    cache_key = (db_name, db_config["object_key"], db_config["table"])
    now = time.monotonic()
    with _DB_CONTEXT_LOCK:
        cached = _DB_CONTEXT_CACHE.get(cache_key)
        if cached and now - cached[0] < DB_CONTEXT_CACHE_TTL:
            return cached[1]
    ctx = _db_context(client, db_name, db_config)
    with _DB_CONTEXT_LOCK:
        _DB_CONTEXT_CACHE[cache_key] = (now, ctx)
    return ctx


def _db_context(client, db_name: str, db_config: dict):
    object_key = db_config["object_key"]
    table_name = db_config["table"]
    objects = _remote_schema_objects(client, object_key)
    table_obj = next((o for o in objects if o["type"] == "table" and o["name"] == table_name), None)
    if not table_obj or not isinstance(table_obj.get("root_page"), int) or table_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: table '{table_name}' not found")
    column_names = _parse_column_names(table_obj.get("sql") or "")
    return {
        "object_key": object_key, "objects": objects,
        "table_obj": table_obj,
        "table_root": int(table_obj["root_page"]),
        "column_names": column_names,
        "db_name": db_name,
        "table_name": table_name,
    }


def _lookup_rows_by_index(client, object_key: str, index_root: int, table_root: int,
                          column_names: list, target: str, stats: dict,
                          source_meta: dict):
    rowids, _ = _remote_find_index_entry_rowids(client, object_key, index_root, target, stats=stats)
    rows = []
    if not rowids:
        return rows
    rowids = rowids[:MAX_MATCHES]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, max(1, len(rowids)))) as ex:
        futs = {ex.submit(_remote_table_lookup_by_rowid, client, object_key, table_root, rid, 64, stats): rid for rid in rowids}
        for fut in concurrent.futures.as_completed(futs):
            try:
                record = fut.result()
            except Exception:
                continue
            if record is None:
                continue
            row = {name: _json_safe(record[i] if i < len(record) else None)
                   for i, name in enumerate(column_names)} if column_names else {}
            row.update(source_meta)
            rows.append(row)
    return rows


def _remote_probe_values(target: str) -> list:
    """Small set of values worth probing on a remote index."""
    raw = target.strip()
    digits = _norm_digits(raw)
    vals = [raw]
    if digits and digits != raw:
        vals.append(digits)
    if digits:
        if len(digits) == 10:
            vals.append("91" + digits)
            vals.append("0" + digits)
        elif len(digits) == 12 and digits.startswith("91"):
            vals.append(digits[2:])
        elif len(digits) == 11 and digits.startswith("0"):
            vals.append(digits[1:])
        vals.append(int(digits) if len(digits) <= 18 else digits)
    out = []
    for v in vals:
        sv = str(v)
        if sv and sv not in out:
            out.append(sv)
    if digits:
        # keep both string and int form of the digit string
        if digits not in out:
            out.append(digits)
        try:
            iv = int(digits)
        except Exception:
            iv = None
        if iv is not None:
            out.append(str(iv))
    return out[:5]


def _lookup_by_columns_remote(client, ctx: dict, target: str, columns: list, stats: dict):
    object_key = ctx["object_key"]
    table_root = ctx["table_root"]
    column_names = ctx["column_names"]
    objects = ctx["objects"]
    table_obj = ctx["table_obj"]
    table_name = ctx.get("table_name") or "users"
    rows = []
    probe_values = []
    for v in _remote_probe_values(target):
        if v not in probe_values:
            probe_values.append(v)
    for col in columns:
        idx = _find_index_for_column(objects, table_name, col)
        if idx and isinstance(idx.get("root_page"), int) and idx["root_page"] >= 2:
            seen_rows = 0
            for pv in probe_values:
                extra = _lookup_rows_by_index(client, object_key, int(idx["root_page"]), table_root,
                                              column_names, str(pv), stats, {})
                rows.extend(extra)
                seen_rows += len(extra)
                if seen_rows >= MAX_MATCHES:
                    break
        else:
            table_sql = (table_obj.get("sql") or "").lower()
            if target.isdigit() and re.search(r'\b' + re.escape(col.lower()) + r'\b\s+integer\s+primary\s+key', table_sql):
                rec = _remote_table_lookup_by_rowid(client, object_key, table_root, int(target), stats=stats)
                if rec is not None:
                    r = {n: _json_safe(rec[i] if i < len(rec) else None) for i, n in enumerate(column_names)}
                    rows.append(r)
    return rows


# ─── LOCAL SQLITE (fast path) ───
def _sqlite_allows_scan(path: str) -> bool:
    try:
        return os.path.getsize(path) <= SCAN_MAX_DB_MB * 1024 * 1024
    except OSError:
        return False


_DIGIT_EXPR_CACHE = {}


def _sql_digit_expr(col: str) -> str:
    if col in _DIGIT_EXPR_CACHE:
        return _DIGIT_EXPR_CACHE[col]
    expr = f"CAST({_q(col)} AS TEXT)"
    for ch in (" ", "-", "+", "(", ")", ".", "/"):
        expr = f"REPLACE({expr}, '{ch}', '')"
    _DIGIT_EXPR_CACHE[col] = expr
    return expr


def _sqlite_local_rows(path: str, table: str, target: str, mode: str, stats: dict):
    stats = stats if stats is not None else {}
    tdigits = _norm_digits(target)
    variants = _digits_variants(tdigits) if (mode != "aadhar" and tdigits) else ({tdigits} if tdigits else set())
    match_values = _match_value_strings(target, allow_variants=(mode != "aadhar"))
    digit_values = sorted({v for v in (variants | ({tdigits} if tdigits else set())) if v})
    like_raw = target.strip()

    uri = f"file:{quote(os.path.abspath(path))}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        cur = conn.cursor()
        cur.execute(f"PRAGMA table_info({_q(table)})")
        info = cur.fetchall()
        if not info:
            raise ValueError(f"table '{table}' not found in {os.path.basename(path)}")
        cols = [r[1] for r in info]

        # index -> first column map
        index_first = {}
        cur.execute(f"PRAGMA index_list({_q(table)})")
        for row in cur.fetchall():
            idx_name = row[1]
            try:
                cur.execute(f"PRAGMA index_info({_q(idx_name)})")
                parts = cur.fetchall()
            except sqlite3.OperationalError:
                parts = []
            if parts and parts[0][2]:
                index_first.setdefault(str(parts[0][2]).lower(), idx_name)

        if mode == "aadhar":
            cand = [c for c in cols if _is_id_column(c)]
        elif mode == "number":
            cand = [c for c in cols if _is_number_column(c)]
        else:
            cand = [c for c in cols if _is_id_column(c) or _is_number_column(c)]
        if not cand:
            return []

        has_rowid = True
        try:
            cur.execute(f"SELECT rowid FROM {_q(table)} LIMIT 1")
            cur.fetchall()
        except sqlite3.OperationalError:
            has_rowid = False

        select_list = ", ".join(_q(c) for c in cols)
        if has_rowid:
            base_select = f"SELECT rowid, {select_list} FROM {_q(table)}"
        else:
            base_select = f"SELECT {select_list} FROM {_q(table)}"
        select_sql = base_select + " WHERE "

        found = {}
        fallback_rows = []
        cap = MAX_MATCHES

        def collect(rows, start_idx):
            for rec in rows:
                if len(found) >= cap:
                    return
                if has_rowid:
                    rid = rec[0]
                    vals = rec[1:]
                else:
                    rid = None
                    vals = rec
                if rid is not None:
                    if rid in found:
                        continue
                    found[rid] = vals
                else:
                    fallback_rows.append(vals)

        def run_query(where_sql, params, timeout=None):
            q = select_sql + where_sql + f" LIMIT {cap + 1}"
            if timeout:
                deadline = time.monotonic() + timeout

                def _abort():
                    return 1 if time.monotonic() > deadline else 0

                conn.set_progress_handler(_abort, 100000)
            try:
                cur.execute(q, params)
                rows = cur.fetchall()
            except sqlite3.OperationalError as exc:
                if "interrupted" in str(exc).lower():
                    stats["scan_timeout"] = True
                    return []
                raise
            finally:
                if timeout:
                    conn.set_progress_handler(None, 0)
            return rows

        # 0) sidecar normalized number index (covers alt / unindexed number columns)
        if has_rowid and digit_values and mode in {"id", "number"}:
            sc_path = _sidecar_path(path)
            if os.path.exists(sc_path):
                try:
                    rids = _sidecar_lookup(sc_path, digit_values, cap)
                    stats["sidecar_rids"] = len(rids)
                    if rids:
                        srows = []
                        for i in range(0, len(rids), 400):
                            chunk = rids[i:i + 400]
                            ph = ",".join("?" for _ in chunk)
                            cur.execute(f"{base_select} WHERE rowid IN ({ph})", chunk)
                            srows.extend(cur.fetchall())
                        collect(srows, 0)
                except Exception:
                    pass

        # 1) indexed lookups first (fast)
        for col in cand:
            if len(found) >= cap:
                break
            if col.lower() in index_first:
                ph = ",".join("?" for _ in match_values)
                params = list(match_values)
                rows = run_query(f"{_q(col)} IN ({ph})", params)
                collect(rows, len(cols))
                stats["indexed_queries"] = stats.get("indexed_queries", 0) + 1

        # 2) unindexed columns: normalized scan (only when nothing found and DB is small enough)
        if not found and not fallback_rows:
            for col in cand:
                if len(found) >= cap:
                    break
                if col.lower() in index_first:
                    continue
                if not _sqlite_allows_scan(path):
                    continue
                if digit_values:
                    ph = ",".join("?" for _ in digit_values)
                    where = f"({_sql_digit_expr(col)}) IN ({ph})"
                    rows = run_query(where, list(digit_values), timeout=SCAN_TIMEOUT_SECONDS)
                else:
                    where = f"LOWER(CAST({_q(col)} AS TEXT)) = ?"
                    rows = run_query(where, [like_raw.lower()], timeout=SCAN_TIMEOUT_SECONDS)
                collect(rows, len(cols))
                stats["scans"] = stats.get("scans", 0) + 1

        # 3) digit-normalized fallback on indexed columns when prefix-formatted values exist
        #    (e.g. stored "+91 98765 43210" while query is "9876543210")
        if not found and not fallback_rows and digit_values and _sqlite_allows_scan(path):
            for col in cand:
                if len(found) >= cap:
                    break
                if col.lower() not in index_first:
                    continue
                ph = ",".join("?" for _ in digit_values)
                where = f"({_sql_digit_expr(col)}) IN ({ph})"
                rows = run_query(where, list(digit_values), timeout=SCAN_TIMEOUT_SECONDS)
                collect(rows, len(cols))
                stats["normalized_scans"] = stats.get("normalized_scans", 0) + 1

        out = []
        for vals in list(found.values()) + fallback_rows:
            row = {}
            for i, c in enumerate(cols):
                row[c] = _json_safe(vals[i] if i < len(vals) else None)
            out.append(row)
            if len(out) >= cap:
                break
        stats["rows"] = len(out)
        return out
    finally:
        conn.close()


# ─── PARQUET ───
_S3FS_INSTANCE = None
_S3FS_LOCK = threading.Lock()


def _s3fs_filesystem():
    global _S3FS_INSTANCE
    if _S3FS_INSTANCE is not None:
        return _S3FS_INSTANCE
    with _S3FS_LOCK:
        if _S3FS_INSTANCE is None:
            import s3fs
            _S3FS_INSTANCE = s3fs.S3FileSystem(
                key=ACCESS_KEY,
                secret=SECRET_KEY,
                client_kwargs={"endpoint_url": ENDPOINT_URL, "region_name": "us-east-1",
                               "config": {"max_pool_connections": max(64, LOOKUP_WORKERS * 4)}},
                config_kwargs={"s3": {"addressing_style": "path"}, "retries": {"max_attempts": 3}},
            )
    return _S3FS_INSTANCE


def _parquet_candidates(names: list, mode: str, extra_cols: list) -> list:
    cand = []
    for n in names:
        if mode == "aadhar":
            ok = _is_id_column(n)
        elif mode == "number":
            ok = _is_number_column(n)
        else:
            ok = _is_id_column(n) or _is_number_column(n)
        if ok and n not in cand:
            cand.append(n)
    if mode != "number":
        low_map = {n.lower(): n for n in names}
        for c in extra_cols or []:
            match = low_map.get(str(c).lower())
            if match and match not in cand:
                cand.append(match)
    if not cand:
        hints = ("aadhar", "aadhaar", "id", "number", "mobile", "phone", "uid")
        cand = [n for n in names if any(h in n.lower() for h in hints)]
    return cand


def _arrow_column_mask(col, tdigits: str, tlower: str, digit_vars: set):
    import pyarrow as pa
    import pyarrow.compute as pc
    try:
        s = pc.cast(col, pa.string())
    except Exception:
        return None
    mask = None

    def add(m):
        nonlocal mask
        if m is None:
            return
        try:
            m = pc.fill_null(m, False)
        except Exception:
            return
        mask = m if mask is None else pc.or_(mask, m)

    if tdigits:
        try:
            norm = pc.replace_substring_regex(s, r"[^0-9]", "")
            wanted = {tdigits} | set(digit_vars or ())
            for w in wanted:
                if w:
                    add(pc.equal(norm, w))
        except Exception:
            pass
    if tlower:
        try:
            add(pc.equal(pc.utf8_lower(s), tlower))
        except Exception:
            pass
    return mask


def _rg_stat_allows(pf, rg_i: int, col_name: str, names: list, probes: list) -> bool:
    """Best-effort row-group pruning with parquet min/max stats."""
    try:
        if col_name not in names:
            return True
        ci = names.index(col_name)
        col_meta = pf.metadata.row_group(rg_i).column(ci)
        st = col_meta.statistics
        if st is None or not st.has_min_max:
            return True
        mn, mx = st.min, st.max
        for t in probes:
            if isinstance(mn, (int, float)) and isinstance(mx, (int, float)):
                if isinstance(t, str) and t.isdigit():
                    n = int(t)
                    if mn <= n <= mx:
                        return True
            elif isinstance(mn, str) and isinstance(mx, str):
                if isinstance(t, str) and mn <= t <= mx:
                    return True
            else:
                return True
        return False
    except Exception:
        return True


def _parquet_search(pf, target: str, mode: str, extra_cols: list, stats: dict) -> list:
    import pyarrow.compute as pc
    schema = pf.schema_arrow
    names = list(schema.names)
    cand = _parquet_candidates(names, mode, extra_cols)
    if not cand:
        return []
    tdigits = _norm_digits(target)
    tlower = target.strip().lower()
    digit_vars = _digits_variants(tdigits) if (mode != "aadhar" and tdigits) else set()
    probes = _match_value_strings(target, allow_variants=(mode != "aadhar"))
    probes = [str(p) for p in probes][:8]

    n_rg = pf.num_row_groups
    rows = []
    cap = MAX_MATCHES * 3
    for rg_i in range(n_rg):
        if not any(_rg_stat_allows(pf, rg_i, c, names, probes) for c in cand):
            continue
        try:
            tbl = pf.read_row_group(rg_i, columns=cand)
        except Exception:
            continue
        if tbl.num_rows == 0:
            continue
        mask = None
        for c in cand:
            cm = _arrow_column_mask(tbl.column(c), tdigits, tlower, digit_vars)
            if cm is None:
                continue
            mask = cm if mask is None else pc.or_(mask, cm)
        if mask is None:
            continue
        idx = pc.indices_nonzero(mask)
        if len(idx) == 0:
            continue
        try:
            full = pf.read_row_group(rg_i)
            sel = full.take(idx)
            for r in sel.to_pylist():
                rows.append({k: _json_safe(v) for k, v in r.items()})
                if len(rows) >= cap:
                    break
        except Exception:
            continue
        if len(rows) >= cap:
            break
    stats["rows_matched"] = len(rows)
    return rows


def _parquet_file_rows(key: str, target: str, mode: str, extra_cols: list, stats: dict) -> list:
    import pyarrow.parquet as pq
    local = _local_source(key)
    if local:
        stats["local_files"] = stats.get("local_files", 0) + 1
        pf = pq.ParquetFile(local)
        return _parquet_search(pf, target, mode, extra_cols, stats)
    fs = _s3fs_filesystem()
    with fs.open(f"{BUCKET_NAME}/{key}", "rb") as f:
        pf = pq.ParquetFile(f)
        return _parquet_search(pf, target, mode, extra_cols, stats)


# ─── ROW HELPERS ───
def _row_number_info(row: dict) -> dict:
    primary = None
    alts = []
    all_nums = []
    for k, v in row.items():
        if k in _META_KEYS:
            continue
        if not _is_number_column(k):
            continue
        if v is None:
            continue
        sval = str(v).strip()
        if not sval or sval.lower() in {"null", "none", "na", "n/a"}:
            continue
        if sval not in all_nums:
            all_nums.append(sval)
        low = str(k).lower()
        if any(h in low for h in _ALT_HINTS):
            if sval not in alts:
                alts.append(sval)
        elif primary is None:
            primary = sval
    if primary is None and all_nums:
        primary = all_nums[0]
    return {"primary": primary, "alternate": alts, "all": all_nums}


def _enrich_row(row: dict, source_meta: dict) -> dict:
    if not isinstance(row, dict):
        return {}
    row = dict(row)
    row["formatted_address"] = _fmt_address(row.get("address"))
    row.update(source_meta)
    row["number_info"] = _row_number_info(row)
    return row


def _row_matches_target(row: dict, target: str, tdigits: str, mode: str) -> bool:
    if mode == "aadhar":
        fields = [k for k in row.keys() if _is_id_column(k)]
    elif mode == "number":
        fields = [k for k in row.keys() if _is_number_column(k)]
    else:
        fields = [k for k in row.keys() if _is_id_column(k) or _is_number_column(k)]
    variants = _digits_variants(tdigits) if (mode != "aadhar" and tdigits) else ({tdigits} if tdigits else set())
    tlower = target.strip().lower()
    for f in fields:
        v = row.get(f)
        if v is None:
            continue
        sval = str(v).strip()
        if not sval:
            continue
        vd = _norm_digits(sval)
        if tdigits:
            if vd == tdigits or (mode != "aadhar" and vd in variants):
                return True
        if sval.lower() == tlower:
            return True
    return False


def _dedupe_rows(rows: list) -> list:
    seen = {}
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        payload = {k: str(v) for k, v in r.items() if k not in _META_KEYS}
        try:
            blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        except Exception:
            blob = str(sorted(payload.items()))
        h = hashlib.blake2b(blob.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
        if h in seen:
            existing = seen[h]
            src = r.get("source_db") or r.get("source_file") or r.get("source_dataset")
            if src:
                fl = existing.setdefault("found_in", [])
                if src not in fl:
                    fl.append(src)
            continue
        seen[h] = r
        out.append(r)
        if len(out) >= MAX_MATCHES:
            break
    return out


def _number_summary(rows: list, target: str) -> dict:
    tdigits = _norm_digits(target)
    variants = _digits_variants(tdigits) if tdigits else set()
    numbers, alts, matched = [], [], []
    for r in rows:
        ni = r.get("number_info") or {}
        for n in ni.get("all") or []:
            if n not in numbers:
                numbers.append(n)
            nd = _norm_digits(n)
            if tdigits and nd and (nd == tdigits or nd in variants or (nd in variants)):
                if n not in matched:
                    matched.append(n)
        for n in ni.get("alternate") or []:
            if n not in alts:
                alts.append(n)
    return {
        "query_digits": tdigits,
        "numbers": numbers,
        "alternate_numbers": alts,
        "matched_numbers": matched,
        "count": len(numbers),
    }


# ─── WORKERS ───
_WORK_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=max(32, LOOKUP_WORKERS), thread_name_prefix="lookup")
_PARQUET_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=max(8, min(LOOKUP_WORKERS, 16)), thread_name_prefix="parquet")


def _sqlite_task(db_name: str, cfg: dict, target: str, mode: str):
    stats = {"db": db_name, "mode": mode, "local": False, "rows": 0, "cache_hits": 0, "remote_page_reads": 0}
    errs = []
    rows = []
    key = cfg["object_key"]
    table = cfg["table"]
    try:
        local = _local_source(key)
        if local:
            stats["local"] = True
            rows = _sqlite_local_rows(local, table, target, mode, stats)
        else:
            client = s3_client()
            ctx = _db_context_cached(client, table, {"object_key": key, "table": table})
            cols = ctx["column_names"]
            if mode == "aadhar":
                wanted = [c for c in cols if _is_id_column(c)]
            elif mode == "number":
                wanted = [c for c in cols if _is_number_column(c)]
            else:
                wanted = [c for c in cols if _is_id_column(c) or _is_number_column(c)]
            rows = _lookup_by_columns_remote(client, ctx, target, wanted, stats)
    except Exception as exc:
        errs.append({"error": str(exc)})

    source_meta = {"source_db": db_name, "source_type": "sqlite"}
    tdigits = _norm_digits(target)
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        enriched = _enrich_row(r, source_meta)
        if _row_matches_target(enriched, target, tdigits, mode):
            out.append(enriched)
            if len(out) >= MAX_MATCHES:
                break
    out = _dedupe_rows(out)
    stats["rows"] = len(out)
    return out, stats, errs


def _parquet_file_task(ds_name: str, key: str, target: str, mode: str, extra_cols: list):
    stats = {"file": key, "local_files": 0, "rows_matched": 0}
    try:
        rows = _parquet_file_rows(key, target, mode, extra_cols, stats)
        return key, rows, stats, None
    except Exception as exc:
        return key, [], stats, {"file": key, "error": str(exc)}


def _parquet_task(ds_name: str, cfg: dict, target: str, mode: str):
    keys = cfg.get("keys", [])
    extra_cols = cfg.get("search_columns") or []
    stats = {"files_read": 0, "rows_matched": 0, "dataset": ds_name, "files_total": len(keys), "local_files": 0}
    rows = []
    errs = []
    source_meta = {"source_dataset": ds_name, "source_type": "parquet"}
    tdigits = _norm_digits(target)

    futs = {}
    for k in keys:
        futs[_PARQUET_POOL.submit(_parquet_file_task, ds_name, k, target, mode, extra_cols)] = k
    for fut in concurrent.futures.as_completed(futs):
        try:
            key, matched, fstats, err = fut.result()
        except Exception as exc:
            errs.append({"error": str(exc)})
            continue
        if err:
            errs.append(err)
            continue
        stats["files_read"] += 1
        stats["rows_matched"] += int(fstats.get("rows_matched") or 0)
        stats["local_files"] += int(fstats.get("local_files") or 0)
        for r in matched:
            r = dict(r)
            r["source_file"] = key
            r.update(source_meta)
            enriched = _enrich_row(r, {"source_file": key, "source_dataset": ds_name, "source_type": "parquet"})
            if _row_matches_target(enriched, target, tdigits, mode):
                rows.append(enriched)
    rows = _dedupe_rows(rows)
    stats["matched_rows"] = len(rows)
    return rows, stats, errs


def _lookup_sources(target: str, mode: str):
    results = []
    errors = []
    stats_all = {}
    futures = {}
    for db_name, cfg in SQLITE_DATABASES.items():
        futures[_WORK_POOL.submit(_sqlite_task, db_name, cfg, target, mode)] = ("sqlite", db_name)
    for ds_name, ds_cfg in PARQUET_DATASETS.items():
        futures[_WORK_POOL.submit(_parquet_task, ds_name, ds_cfg, target, mode)] = ("parquet", ds_name)
    for fut in concurrent.futures.as_completed(futures):
        kind, name = futures[fut]
        try:
            rows, stats, errs = fut.result()
        except Exception as exc:
            errors.append({"source": f"{kind}:{name}", "type": kind, "error": str(exc)})
            continue
        results.extend(rows)
        stats_all[name if kind == "sqlite" else f"{kind}:{name}"] = stats
        for e in errs or []:
            errors.append({"source": f"{kind}:{name}", "type": kind, **e})
    return results, errors, stats_all


# ─── RESULT CACHE ───
_RESULT_CACHE = OrderedDict()
_RESULT_CACHE_LOCK = threading.Lock()


def _cache_get(key, sig):
    now = time.monotonic()
    with _RESULT_CACHE_LOCK:
        entry = _RESULT_CACHE.get(key)
        if not entry:
            return None
        ts, cached_sig, payload = entry
        if now - ts > RESULT_CACHE_TTL or cached_sig != sig:
            _RESULT_CACHE.pop(key, None)
            return None
        _RESULT_CACHE.move_to_end(key)
        return payload


def _cache_put(key, sig, payload):
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE[key] = (time.monotonic(), sig, payload)
        _RESULT_CACHE.move_to_end(key)
        while len(_RESULT_CACHE) > RESULT_CACHE_LIMIT:
            _RESULT_CACHE.popitem(last=False)


# ─── LOOKUP ORCHESTRATION ───
MODE_LABELS = {
    "id": "id_unified",
    "aadhar": "aadhar_strict",
    "number": "number",
}


def _run_lookup(raw_target: str, mode: str) -> dict:
    started = time.perf_counter()
    target = _clean_target(raw_target)
    tdigits = _norm_digits(target)
    cache_key = (mode, target.lower())
    sig = _replica_signature()
    cached = _cache_get(cache_key, sig)
    if cached is not None:
        payload = dict(cached)
        payload["cached"] = True
        payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return payload

    rows, errors, stats_all = _lookup_sources(target, mode)
    rows = _dedupe_rows(rows)
    if len(rows) > MAX_MATCHES:
        rows = rows[:MAX_MATCHES]

    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)

    if mode == "aadhar":
        success_msg = "Records matched strictly for this Aadhar/ID"
    elif mode == "number":
        success_msg = "Records matched for this number"
    else:
        success_msg = "Records found (SQLite + Parquet id + number)"

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    payload = {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": success_msg if rows else "No records found",
        "mode": MODE_LABELS.get(mode, mode),
        "count": len(rows),
        "search_value": target,
        "search_digits": tdigits,
        "sources": {s: len(r) for s, r in by_source.items()},
        "number_info": _number_summary(rows, target),
        "errors": errors,
        "stats": stats_all,
        "latency_ms": elapsed_ms,
        "cached": False,
        "data": rows,
    }
    if mode == "aadhar":
        payload["matched_by"] = "aadhar"
    elif mode == "number":
        payload["matched_by"] = "number"
    else:
        payload["matched_by"] = "id_or_number"

    _cache_put(cache_key, sig, payload)
    return payload


# ─── APP ───
@asynccontextmanager
async def lifespan(app):
    _start_background_refresh()
    try:
        yield
    finally:
        _STOP.set()


app = FastAPI(
    title="AllIndiaDB Aadhar/ID/Number API",
    description="Fast Aadhar/ID/Number lookup — local replica + SQLite + Parquet, all matching rows with full number data.",
    version="6.0.0",
    lifespan=lifespan,
)


def require_api_key(value: str | None):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured")
    if not value or value != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _replica_status() -> dict:
    entries = {}
    for key in _replica_keys():
        ent = _entry(key)
        entries[key] = {
            "local": bool(ent.ready and ent.path.exists()),
            "size_bytes": ent.size,
            "version": ent.version,
            "skipped": ent.skipped,
            "error": ent.error,
            "updated_at": datetime.fromtimestamp(ent.updated_at, tz=timezone.utc).isoformat() if ent.updated_at else None,
        }
    ready = sum(1 for e in entries.values() if e["local"])
    return {"enabled": LOCAL_REPLICA, "ready": ready, "total": len(entries), "objects": entries}


@app.get("/")
def home():
    return {
        "name": "AllIndiaDB Aadhar/ID/Number API",
        "version": "6.0.0",
        "bucket": BUCKET_NAME,
        "endpoints": {
            "health": "/health",
            "status": "/db/status",
            "lookup_id": "/db/lookup-id?id=123456789012  (id + number, all matching rows — SQLite + Parquet)",
            "lookup_number": "/db/lookup-number?number=9876543210  (all number + alternate number matches)",
            "lookup_aadhar": "/db/lookup-aadhar-records?aadhar=123456789012  (strict aadhar, all matches)",
            "lookup": "/db/lookup?query=...  (alias of lookup-id)",
            "cache_status": "/cache/status",
            "cache_warm": "/cache/warm  (POST)",
        },
        "auth": "X-API-Key header required",
    }


@app.get("/health")
def health():
    rs = _replica_status()
    return {
        "status": "ok", "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "parquet_datasets": list(PARQUET_DATASETS.keys()),
        "replica_ready": rs["ready"], "replica_total": rs["total"],
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/db/status")
def db_status(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        data = read_object_metadata()
        data["replica"] = _replica_status()
        return data
    except ClientError as exc:
        return {"connected": True, "object_found": False,
                "provider_code": str(exc.response.get("Error", {}).get("Code", "Unknown"))}
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Could not reach bucket")


@app.get("/cache/status")
def cache_status(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    return _replica_status()


@app.post("/cache/warm")
def cache_warm(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    _start_background_refresh()
    threading.Thread(target=_warm_all, kwargs={"parallel": REPLICA_DOWNLOAD_CONCURRENCY},
                     name="manual-warm", daemon=True).start()
    return {"status": "warming", "objects": len(_replica_keys())}


def _validate_target(value: str | None, limit: int = 32) -> str:
    target = _clean_target(value or "")
    if not target or len(target) > limit:
        raise HTTPException(status_code=400, detail=f"Enter a valid value up to {limit} characters")
    return target


@app.get("/db/lookup-id")
async def db_lookup_id(id: str | None = None, q: str | None = None,
                       x_api_key: str | None = Header(default=None)):
    """UNIFIED: SQLite + Parquet — id AND number columns, all matching rows."""
    require_api_key(x_api_key)
    target = _validate_target(id if id is not None else q)
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_lookup, target, "id")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"ID lookup failed: {exc}")


@app.get("/db/lookup-number")
async def db_lookup_number(number: str | None = None, q: str | None = None,
                           x_api_key: str | None = Header(default=None)):
    """STRICT number lookup across all number/mobile/phone/alternate columns."""
    require_api_key(x_api_key)
    target = _validate_target(number if number is not None else q, limit=24)
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_lookup, target, "number")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Number lookup failed: {exc}")


@app.get("/db/lookup-aadhar-records")
async def db_lookup_aadhar_records(aadhar: str, x_api_key: str | None = Header(default=None)):
    """STRICT aadhar — only exact match records. SQLite + Parquet."""
    require_api_key(x_api_key)
    target = _validate_target(aadhar)
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_lookup, target, "aadhar")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Aadhar records lookup failed: {exc}")


@app.get("/db/lookup")
async def db_lookup(query: str, x_api_key: str | None = Header(default=None)):
    """Generic lookup: searches id + number columns (alias of lookup-id)."""
    require_api_key(x_api_key)
    target = _validate_target(query)
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _run_lookup, target, "id")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), workers=1)
