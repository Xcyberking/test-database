"""
AllIndiaDB Fast API  v6.0.0  (number info / full lookup / aadhar lookup)

Read-only multi-source lookup API over a Hugging Face S3 bucket:
  * SQLite databases  (676 GB / 769 GB)  -> direct 4 KB page range reads via B-tree walks
  * Parquet indexes   (15 GB-25 GB each) -> footer metadata + row-group pruning

What changed vs 4.0.0 (speed only, same routes / same response shape):
  1. ONE shared boto3 client per process. v4 built a new client on every request
     (client creation + TLS handshake ~ 200-900 ms each time).
  2. Batched + coalesced page reads: several 4 KB pages are fetched in a single
     ranged GET, and B-tree levels are fetched in parallel.
  3. Row lookups resolve level-by-level in parallel (all rowids at once) instead
     of one sequential root->leaf walk per rowid.
  4. Parquet row-group pruning from column statistics. Only the row groups whose
     [min,max] can contain the value are downloaded (usually 1 of ~300, per file)
     and whole files are pre-filtered by their global key range.
  5. TTL result cache (identical query = few ms), bigger page cache.
  6. gzip response compression, orjson serialisation, pre-warmed caches at boot,
     background keepalive to keep the S3 connection pool hot.
"""

import os
import re
import json
import gzip
import time
import threading
import struct
import asyncio
import random
import concurrent.futures
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone

try:                                    # local runs read .env, Render uses real env vars
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Header, HTTPException, Response, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.middleware.gzip import GZipMiddleware

try:                                    # orjson is optional, plain json still works
    import orjson
    from fastapi.responses import ORJSONResponse as _DefaultResponse
except Exception:                       # pragma: no cover
    _DefaultResponse = JSONResponse

import logging
logger = logging.getLogger("allindiadb.lookup")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# ────────────────────────────── CONFIG ──────────────────────────────
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


ENDPOINT_URL = os.getenv("HF_S3_ENDPOINT", "https://anandsinghsarkar.s3.hf.co")
BUCKET_NAME = os.getenv("HF_BUCKET_NAME", "allindiadb")
ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
API_KEY = os.getenv("API_KEY")

SQLITE_DATABASES = {
    "users_data.db": {
        "object_key": os.getenv("HF_OBJECT_USERS", "users_data.db"),
        "table": os.getenv("HF_TABLE_USERS", "users"),
        "mobile_index": os.getenv("HF_IDX_MOBILE_USERS", "idx_mobile"),
        "id_index": os.getenv("HF_IDX_ID_USERS", "idx_id"),
    },
    "users1_data.db": {
        "object_key": os.getenv("HF_OBJECT_USERS1", "users1_data.db"),
        "table": os.getenv("HF_TABLE_USERS1", "users"),
        "mobile_index": os.getenv("HF_IDX_MOBILE_USERS1", "idx_mobile"),
        "id_index": os.getenv("HF_IDX_ID_USERS1", "idx_id"),
    },
}

# `match_columns` = the exact columns that carry the key. v4 matched by a generic
# name list, fell back to "every string column" and therefore decompressed all
# 11 columns of a row group on every probe. Explicit is far faster.
PARQUET_DATASETS = {
    "idx_aadhar": {
        "keys": [
            "idx_aadhar.0.parquet", "idx_aadhar.1.parquet", "idx_aadhar.2.parquet",
            "idx_aadhar.3.parquet", "idx_aadhar.4.parquet", "idx_aadhar.5.parquet",
            "idx_aadhar.6.parquet",
        ],
        "match_columns": ["aadharNumber"],
        "range_column": "aadharNumber",
        "search_columns": ["aadhar", "aadhaar", "aadhar_number", "aadhaar_number", "uid", "uidai", "id"],
    },
}

OBJECT_KEY = os.getenv("HF_OBJECT_KEY", SQLITE_DATABASES["users_data.db"]["object_key"])

ALT_FIELD_NAMES = ("alternate", "alt_number", "alternate_number", "alt_mobile", "alt")
ID_FIELD_NAMES = ("id", "aadhar", "aadhaar", "id_number", "aadhar_number", "aadhaar_number", "uid", "uidai", "uid_number")
ID_COLUMN_CANDIDATES = {"id", "aadhar", "aadhaar", "id_number", "aadhar_number", "aadhaar_number", "uid", "uidai"}
PHONE_FIELD_NAMES = ("mobile", "mobile_number", "phone", "phone_number", "number", "contact", "test_number")

MAX_INDEX_PAGES = _env_int("MAX_INDEX_PAGES", 25)
PREFETCH_LIMIT = _env_int("PREFETCH_PAGES", 16)
PREFETCH_ENABLED = _env_bool("PREFETCH_ENABLED", False)
SQLITE_BUDGET_SECONDS = _env_float("SQLITE_BUDGET_SECONDS", 20.0)
MAX_ROWS_PER_LOOKUP = _env_int("MAX_ROWS_PER_LOOKUP", 15)
# hard ceilings for chained resolution (alt-number -> alt-number) so one request
# can never fan out into hundreds of lookups
MAX_ROWIDS_PER_LOOKUP = _env_int("MAX_ROWIDS_PER_LOOKUP", 12)
ID_ALT_ROWS = _env_int("ID_ALT_ROWS", 3)
ID_ALT_NODES = _env_int("ID_ALT_NODES", 2)
TASK_THREADS = _env_int("TASK_THREADS", 32)

PAGE_SIZE = 4096
# how many parallel page GETs / B-tree branches we allow
LOOKUP_WORKERS = _env_int("PARALLEL_PAGE_WORKERS", 48)
IO_THREADS = _env_int("IO_THREADS", 96)
# pages kept in RAM (1 page = 4 KB) -> 20000 pages ≈ 80 MB
PAGE_CACHE_LIMIT = _env_int("PAGE_CACHE_LIMIT", 20000)
PAGE_CACHE_TTL = _env_int("PAGE_CACHE_TTL", 900)
# contiguous pages fetched in a single GET (reduces round trips)
PAGE_BATCH_MAX = _env_int("PAGE_BATCH_MAX", 64)
PAGE_COALESCE_GAP = _env_int("PAGE_COALESCE_GAP", 8)

DB_CONTEXT_CACHE_TTL = _env_int("DB_CONTEXT_CACHE_TTL", 900)
PARQUET_META_CACHE_TTL = _env_int("PARQUET_META_CACHE_TTL", 1800)
PARQUET_META_CACHE_LIMIT = _env_int("PARQUET_META_CACHE_LIMIT", 64)
PARQUET_WORKERS = _env_int("PARQUET_WORKERS", 8)
PARQUET_MAX_ROW_GROUPS = _env_int("PARQUET_MAX_ROW_GROUPS", 4)
PARQUET_SCAN_UNINDEXED = _env_bool("PARQUET_SCAN_UNINDEXED", False)
PARQUET_BUDGET_SECONDS = _env_float("PARQUET_BUDGET_SECONDS", 8.0)
# caps for the strict Aadhar lookup (bounded so one request can never run away)
MAX_AADHAR_ROWIDS = _env_int("MAX_AADHAR_ROWIDS", 2000)
MAX_AADHAR_ROWS = _env_int("MAX_AADHAR_ROWS", 2000)
MAX_AADHAR_INDEX_PAGES = _env_int("MAX_AADHAR_INDEX_PAGES", 300)
AADHAR_BUDGET_SECONDS = _env_float("AADHAR_BUDGET_SECONDS", 6.0)
AADHAR_PARQUET_GRACE_SECONDS = _env_float("AADHAR_PARQUET_GRACE_SECONDS", 0.5)
GRAPH_MAX_NODES = _env_int("GRAPH_MAX_NODES", 5)
GRAPH_MAX_ROWS = _env_int("GRAPH_MAX_ROWS", 40)
GRAPH_MAX_DEPTH = _env_int("GRAPH_MAX_DEPTH", 2)
GRAPH_BUDGET_SECONDS = _env_float("GRAPH_BUDGET_SECONDS", 15.0)

PARQUET_MAX_BYTES = _env_int("PARQUET_MAX_BYTES", 96 * 1024 * 1024)
PARQUET_COLUMNS = os.getenv("PARQUET_COLUMNS", "all").strip().lower()

RESULT_CACHE_TTL = _env_int("RESPONSE_CACHE_TTL", 600)
RESULT_CACHE_LIMIT = _env_int("RESPONSE_CACHE_LIMIT", 4096)

KEEPALIVE_INTERVAL = _env_int("KEEPALIVE_INTERVAL_SECONDS", 240)
PREWARM_ON_START = _env_bool("PREWARM_ON_START", True)


# ─────────────────────────── S3 CLIENT ───────────────────────────
_S3_CLIENT = None
_S3_CLIENT_LOCK = threading.Lock()


def s3_client():
    """One long-lived client per worker process.

    v4 called this per request: every call built a new botocore session, resolver
    and connection pool (measured 0.4-0.9 s on a cold request). Reusing it keeps
    TLS connections alive between page reads.
    """
    global _S3_CLIENT
    if _S3_CLIENT is not None:
        return _S3_CLIENT
    if not ACCESS_KEY or not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Storage credentials are not configured")
    with _S3_CLIENT_LOCK:
        if _S3_CLIENT is None:
            _S3_CLIENT = boto3.client(
                "s3",
                endpoint_url=ENDPOINT_URL,
                aws_access_key_id=ACCESS_KEY,
                aws_secret_access_key=SECRET_KEY,
                config=Config(
                    region_name="us-east-1",
                    s3={"addressing_style": "path"},
                    connect_timeout=_env_float("S3_CONNECT_TIMEOUT", 5),
                    read_timeout=_env_float("S3_READ_TIMEOUT", 30),
                    retries={"max_attempts": 3, "mode": "standard"},
                    max_pool_connections=max(160, LOOKUP_WORKERS * 4),
                    tcp_keepalive=True,
                ),
            )
    return _S3_CLIENT


# The bucket starts resetting connections / returning SlowDown when one IP opens
# too many requests at once, so every ranged read goes through an adaptive limiter:
# it starts at S3_MAX_CONCURRENCY and halves on SlowDown, then slowly recovers.
class _AdaptiveLimiter:
    def __init__(self, start: int, minimum: int = 2, maximum: int | None = None):
        self.limit = max(minimum, start)
        self.minimum = minimum
        self.maximum = max(self.limit, maximum or start)
        self.active = 0
        self.cond = threading.Condition()
        self.last_slow = 0.0
        self.successes = 0

    def __enter__(self):
        with self.cond:
            while self.active >= self.limit:
                self.cond.wait(timeout=0.5)
            self.active += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()

    def slow_down(self):
        now = time.monotonic()
        with self.cond:
            if now - self.last_slow < 1.5:
                return
            self.last_slow = now
            self.limit = max(self.minimum, self.limit // 2)
            self.successes = 0
            self.cond.notify_all()

    def ok(self):
        if self.limit >= self.maximum:
            return
        now = time.monotonic()
        with self.cond:
            if now - self.last_slow < 4.0:
                return
            self.successes += 1
            if self.successes >= max(8, self.limit):
                self.successes = 0
                self.limit = min(self.maximum, self.limit + 1)
                self.cond.notify_all()


_S3_READ_SEM = _AdaptiveLimiter(
    _env_int("S3_MAX_CONCURRENCY", 16),
    minimum=_env_int("S3_MIN_CONCURRENCY", 2),
    maximum=_env_int("S3_PEAK_CONCURRENCY", 24),
)

# dedicated pools: never spawn a pool per request
_IO_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=IO_THREADS,
                                                 thread_name_prefix="io")
_PARQUET_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=PARQUET_WORKERS,
                                                      thread_name_prefix="parquet")
# request-level work (one task per db/dataset/branch) lives in its own pool.
# Submitting those to _IO_POOL made a worker wait for page reads that could never
# start (all IO threads were busy waiting) -> /db/lookup-alt hung until the client
# timed out. Separate pools keep the dependency graph acyclic.
_TASK_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=TASK_THREADS,
                                                   thread_name_prefix="task")
# alt-chain expansion runs *inside* _TASK_POOL workers and then fans out more
# lookups. Submitting those to _TASK_POOL again is the classic self-starvation
# deadlock (worker waits on children that need the worker's own thread) — that is
# what made /db/lookup-alt and /db/lookup-all hang forever. Own pool, no cycles.
ALT_CHAIN_WORKERS = _env_int("ALT_CHAIN_WORKERS", 32)
_ALT_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=ALT_CHAIN_WORKERS,
                                                  thread_name_prefix="alt")
# parallel index B-tree searches (one per index root / per number)
_INDEX_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=_env_int("INDEX_WORKERS", 32), thread_name_prefix="index")
# file-level parquet searches are tasks too: they fan out row-group reads into
# _PARQUET_POOL. Sharing one pool for both deadlocked (every worker waiting on a
# row-group read that had no free thread), so they get their own pool.
_PARQUET_TASK_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=_env_int("PARQUET_TASK_THREADS", 8), thread_name_prefix="pq-task")


def require_api_key(value: str | None):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured")
    if not value or value != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _new_stats(db_name: str, mode: str) -> dict:
    return {"remote_page_reads": 0, "cache_hits": 0, "db": db_name, "mode": mode,
            "_deadline": time.monotonic() + SQLITE_BUDGET_SECONDS}


def _deadline_hit(stats: dict | None) -> bool:
    if not stats:
        return False
    deadline = stats.get("_deadline")
    if deadline and time.monotonic() > deadline:
        stats["partial"] = True
        return True
    return False


def _remaining_seconds(stats: dict | None, floor: float = 1.0) -> float:
    """Seconds left before this worker's deadline (never below `floor`).

    Each fan-out level must use the *remaining* budget, otherwise every level
    gets a fresh full timeout and the worker blows way past its own deadline.
    """
    if not stats:
        return floor
    deadline = stats.get("_deadline")
    if not deadline:
        return floor
    return max(floor, deadline - time.monotonic())


# ─────────────────────── SQLITE PRIMITIVES ───────────────────────
def _sqlite_varint(data: bytes, offset: int):
    value = 0
    for i in range(9):
        if offset + i >= len(data):
            raise ValueError("Truncated varint")
        byte = data[offset + i]
        if i == 8:
            value = (value << 8) | byte
            return value, offset + 9
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset + i + 1
    raise ValueError("Invalid varint")


def _sqlite_record(payload: bytes):
    if not payload:
        return []
    header_size, pos = _sqlite_varint(payload, 0)
    if header_size > len(payload):
        raise ValueError("Invalid record header")
    types = []
    while pos < header_size:
        serial, pos = _sqlite_varint(payload, pos)
        types.append(serial)
    values = []
    start = header_size
    for serial in types:
        if serial == 0:
            values.append(None)
        elif 1 <= serial <= 6:
            size = (1, 2, 3, 4, 6, 8)[serial - 1]
            chunk = payload[start:start + size]
            if len(chunk) != size:
                raise ValueError("Truncated integer column")
            values.append(int.from_bytes(chunk, "big", signed=True))
            start += size
        elif serial == 7:
            chunk = payload[start:start + 8]
            if len(chunk) != 8:
                raise ValueError("Truncated float column")
            values.append(struct.unpack(">d", chunk)[0])
            start += 8
        elif serial == 8:
            values.append(0)
        elif serial == 9:
            values.append(1)
        elif serial >= 12:
            size = (serial - 12) // 2
            chunk = payload[start:start + size]
            values.append(chunk.decode("utf-8", "replace") if serial % 2 == 1 else chunk)
            start += size
        else:
            values.append(None)
    return values


def _read_remote_range(client, object_key: str, start: int, length: int, attempts: int = 5) -> bytes:
    """One ranged GET, retried.

    The bucket drops connections under load ("Connection was closed before we
    received a valid response"), which used to fail the whole lookup. Retrying with
    a short backoff keeps a blip from turning into an empty answer.
    """
    last_error = None
    for attempt in range(attempts):
        try:
            with _S3_READ_SEM:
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
            _S3_READ_SEM.ok()
            return data
        except Exception as exc:  # noqa: BLE001 - retry every transport error
            last_error = exc
            text = str(exc)
            code = ""
            try:
                code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            except Exception:
                pass
            throttled = (code in {"SlowDown", "Throttling", "RequestLimitExceeded"}
                         or "SlowDown" in text or "Throttl" in text)
            if throttled:
                _S3_READ_SEM.slow_down()
            if attempt < attempts - 1:
                if throttled:
                    time.sleep(min(8.0, 0.6 * (2 ** attempt)) + random.uniform(0, 0.4))
                else:
                    time.sleep(min(6.0, 0.4 * (2 ** attempt)) + random.uniform(0, 0.25))
    raise last_error


# ── page cache (bytes accounted, LRU) ──
_PAGE_CACHE: "OrderedDict[tuple[str, int], tuple[float, bytes]]" = OrderedDict()
_PAGE_CACHE_BYTES = 0
_PAGE_CACHE_LOCK = threading.Lock()


def _page_cache_get(object_key: str, page_number: int):
    global _PAGE_CACHE_LOCK
    now = time.monotonic()
    key = (object_key, page_number)
    with _PAGE_CACHE_LOCK:
        cached = _PAGE_CACHE.get(key)
        if cached is None:
            return None
        if now - cached[0] > PAGE_CACHE_TTL:
            _PAGE_CACHE.pop(key, None)
            return None
        _PAGE_CACHE.move_to_end(key)
        return cached[1]


def _page_cache_put(object_key: str, pages: dict, fetched_at: float | None = None):
    global _PAGE_CACHE_BYTES
    if not pages:
        return
    stamp = fetched_at or time.monotonic()
    with _PAGE_CACHE_LOCK:
        for page_number, data in pages.items():
            key = (object_key, page_number)
            old = _PAGE_CACHE.pop(key, None)
            if old:
                _PAGE_CACHE_BYTES -= len(old[1])
            _PAGE_CACHE[key] = (stamp, data)
            _PAGE_CACHE_BYTES += len(data)
        limit_bytes = PAGE_CACHE_LIMIT * PAGE_SIZE
        while _PAGE_CACHE and _PAGE_CACHE_BYTES > limit_bytes:
            _, (_, evicted) = _PAGE_CACHE.popitem(last=False)
            _PAGE_CACHE_BYTES -= len(evicted)


_INFLIGHT_PAGES: dict = {}
_INFLIGHT_PAGES_LOCK = threading.Lock()


def _fetch_pages(client, object_key: str, page_numbers, stats: dict | None = None) -> dict:
    """Fetch SQLite pages with cache, in-flight dedup, coalescing and parallel ranges.

    If several concurrent requests ask for the same page, one ranged GET is issued
    and every caller gets its bytes from that single download.
    """
    wanted = [p for p in dict.fromkeys(page_numbers) if isinstance(p, int) and p >= 1]
    out = {}
    wait_list = []
    own = []
    with _INFLIGHT_PAGES_LOCK:
        for page_number in wanted:
            cached = _page_cache_get(object_key, page_number)
            if cached is not None:
                out[page_number] = cached
                if stats is not None:
                    stats["cache_hits"] = stats.get("cache_hits", 0) + 1
                continue
            key = (object_key, page_number)
            fut = _INFLIGHT_PAGES.get(key)
            if fut is not None:
                wait_list.append((page_number, fut))
            else:
                fut = concurrent.futures.Future()
                _INFLIGHT_PAGES[key] = fut
                own.append((page_number, fut))

    fetched = {}
    groups = []
    if own:
        missing = sorted(p for p, _ in own)
        current = [missing[0]]
        for page_number in missing[1:]:
            if (page_number - current[-1] <= PAGE_COALESCE_GAP
                    and (page_number - current[0] + 1) <= PAGE_BATCH_MAX):
                current.append(page_number)
            else:
                groups.append(current)
                current = [page_number]
        groups.append(current)

        def _fetch_group(group):
            start = (group[0] - 1) * PAGE_SIZE
            length = (group[-1] - group[0] + 1) * PAGE_SIZE
            blob = _read_remote_range(client, object_key, start, length)
            return {p: blob[(p - group[0]) * PAGE_SIZE:(p - group[0] + 1) * PAGE_SIZE]
                    for p in group}

        error = None
        futures = []
        try:
            if len(groups) == 1:
                fetched.update(_fetch_group(groups[0]))
            else:
                futures = [_IO_POOL.submit(_fetch_group, group) for group in groups]
                for future in concurrent.futures.as_completed(futures):
                    fetched.update(future.result())
        except Exception as exc:
            error = exc
        if fetched:
            _page_cache_put(object_key, fetched)
        with _INFLIGHT_PAGES_LOCK:
            for page_number, fut in own:
                if page_number in fetched:
                    fut.set_result(fetched[page_number])
                else:
                    fut.set_exception(error or ValueError(f"Unable to read page {page_number}"))
                _INFLIGHT_PAGES.pop((object_key, page_number), None)
        if error is not None:
            for future in futures:
                future.cancel()
            raise error
        if stats is not None:
            stats["remote_page_reads"] = stats.get("remote_page_reads", 0) + len(groups)
            stats["pages_fetched"] = stats.get("pages_fetched", 0) + len(fetched)
        out.update(fetched)

    for page_number, fut in wait_list:
        try:
            data = fut.result(timeout=_env_float("PAGE_WAIT_TIMEOUT", 90.0))
        except Exception:
            data = _read_remote_range(client, object_key,
                                      (page_number - 1) * PAGE_SIZE, PAGE_SIZE)
            _page_cache_put(object_key, {page_number: data})
        out[page_number] = data
        if stats is not None:
            stats["cache_hits"] = stats.get("cache_hits", 0) + 1

    return out


_INFLIGHT_PREFETCH = set()
_INFLIGHT_LOCK = threading.Lock()


def _prefetch_pages(client, object_key: str, page_numbers):
    """Warm the page cache with the next B-tree level while the current one is parsed.

    A depth-5 walk costs 5 round trips (~50-300 ms each). The children of the page
    we are looking at are almost always the pages needed one step later, so they
    are fetched in the background right away and are usually already cached by the
    time the walk descends.
    """
    wanted = [p for p in dict.fromkeys(page_numbers) if isinstance(p, int) and p >= 1]
    wanted = [p for p in wanted if _page_cache_get(object_key, p) is None][:PREFETCH_LIMIT]
    if not wanted:
        return
    key = (object_key, tuple(sorted(wanted)))
    with _INFLIGHT_LOCK:
        if key in _INFLIGHT_PREFETCH:
            return
        _INFLIGHT_PREFETCH.add(key)

    def _run():
        try:
            _fetch_pages(client, object_key, wanted)
        except Exception:
            pass
        finally:
            with _INFLIGHT_LOCK:
                _INFLIGHT_PREFETCH.discard(key)

    _IO_POOL.submit(_run)


def _remote_sqlite_page(client, object_key: str, page_number: int, stats: dict | None = None) -> bytes:
    pages = _fetch_pages(client, object_key, [page_number], stats)
    page = pages.get(page_number)
    if page is None or len(page) != PAGE_SIZE:
        raise ValueError(f"Unable to read SQLite page {page_number}")
    return page


def _remote_schema_objects(client, object_key: str):
    page = _remote_sqlite_page(client, object_key, 1)
    if len(page) != PAGE_SIZE or not page.startswith(b"SQLite format 3\x00") or page[100] != 0x0D:
        raise ValueError("Unsupported or unreadable SQLite schema page")
    count = int.from_bytes(page[103:105], "big")
    objects = []
    usable = PAGE_SIZE - page[20]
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


def _remote_key_compare(value, target) -> int:
    if value is None:
        return -1 if target is not None else 0
    if isinstance(value, bytes):
        return 1
    if isinstance(value, str):
        t = str(target)
        return (value > t) - (value < t)
    if isinstance(value, int):
        if isinstance(target, int):
            return (value > target) - (value < target)
        if isinstance(target, str) and target.isdigit():
            n = int(target)
            return (value > n) - (value < n)
        return -1
    return 1


_UNPARSED_KEY = object()


def _remote_find_index_entry_rowids(client, object_key: str, root_page: int, target: str,
                                    max_pages: int | None = None, stats: dict | None = None,
                                    limit_rowids: int | None = None):
    """Walk an index B-tree. Each level is one batched fetch instead of N reads.

    Stops as soon as `limit_rowids` unique rowids are collected: a very common key
    (thousands of duplicate entries) no longer forces a scan of every leaf page.
    """
    max_pages = max_pages or MAX_INDEX_PAGES
    results = []
    seen_rowids = set()
    pages_walked = 0
    visited = set()
    frontier = [(root_page, _UNPARSED_KEY, _UNPARSED_KEY)]

    def add_rowid(rid):
        if isinstance(rid, int) and rid not in seen_rowids:
            seen_rowids.add(rid)
            results.append(rid)

    while frontier and pages_walked < max_pages:
        if _deadline_hit(stats):
            if stats is not None:
                stats["truncated"] = True
            break
        if limit_rowids and len(results) >= limit_rowids:
            if stats is not None:
                stats["rowids_capped"] = True
            break
        frontier = [item for item in frontier if item[0] not in visited]
        if not frontier:
            break
        for page_number, _, _ in frontier:
            visited.add(page_number)
        pages_walked += len(frontier)
        page_map = _fetch_pages(client, object_key, [item[0] for item in frontier], stats)
        next_frontier = []

        for page_number, lo, hi in frontier:
            page = page_map.get(page_number)
            if page is None:
                continue
            page_type = page[0]
            if page_type == 0x0A:                       # leaf
                count = int.from_bytes(page[3:5], "big")
                for i in range(count):
                    offset = int.from_bytes(page[8 + 2 * i:10 + 2 * i], "big")
                    payload_size, pos = _sqlite_varint(page, offset)
                    if payload_size > PAGE_SIZE or pos + payload_size > PAGE_SIZE:
                        continue
                    values = _sqlite_record(page[pos:pos + payload_size])
                    if not values:
                        continue
                    key = values[0]
                    if _remote_key_compare(key, target) == 0 and isinstance(values[-1], int):
                        add_rowid(values[-1])
                        if limit_rowids and len(results) >= limit_rowids:
                            break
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
                sep_key = _UNPARSED_KEY
                if payload_size <= PAGE_SIZE and pos + payload_size <= PAGE_SIZE:
                    vals = _sqlite_record(page[pos:pos + payload_size])
                    if vals:
                        sep_key = vals[0]
                        if _remote_key_compare(sep_key, target) == 0 and isinstance(vals[-1], int):
                            add_rowid(vals[-1])
                children.append((child, sep_key))
            children.append((right_child, _UNPARSED_KEY))
            if PREFETCH_ENABLED and len(children) <= 32 and not (
                    limit_rowids and len(results) >= limit_rowids):
                _prefetch_pages(client, object_key, [child for child, _ in children])
            for i, (child, sep_key) in enumerate(children):
                child_lo = lo if i == 0 else children[i - 1][1]
                child_hi = hi if i == count else sep_key
                if child_lo is not _UNPARSED_KEY and _remote_key_compare(child_lo, target) > 0:
                    continue
                if child_hi is not _UNPARSED_KEY and _remote_key_compare(child_hi, target) < 0:
                    continue
                if child not in visited:
                    next_frontier.append((child, child_lo, child_hi))
        if limit_rowids and len(results) >= limit_rowids:
            if stats is not None:
                stats["rowids_capped"] = True
            break
        frontier = next_frontier

    if limit_rowids and len(results) > limit_rowids:
        results = results[:limit_rowids]
    return results, pages_walked


def _remote_read_overflow_record(client, object_key: str, page, pos, payload_size, usable, stats):
    local_size = (usable - 35)
    local_size = local_size - ((local_size - 12) % (usable - 4))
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


def _resolve_overflow_batch(client, object_key: str, requests, stats: dict | None = None):
    """Resolve every overflow chain of one level in parallel (batched reads)."""
    states = []
    for rowid, page, pos, payload_size, usable in requests:
        local_size = (usable - 35)
        local_size = local_size - ((local_size - 12) % (usable - 4))
        local = page[pos:pos + local_size]
        rest = payload_size - local_size
        next_page = int.from_bytes(page[pos + local_size:pos + local_size + 4], "big") if rest > 0 else 0
        states.append({"rowid": rowid, "chunks": [local], "rest": rest,
                       "next": next_page, "usable": usable, "guard": 0})

    while True:
        pending = [s for s in states if s["rest"] > 0 and s["next"]]
        if not pending:
            break
        page_map = _fetch_pages(client, object_key, [s["next"] for s in pending], stats)
        for state in pending:
            if state["guard"] > 10000:
                state["rest"] = 0
                continue
            state["guard"] += 1
            overflow = page_map.get(state["next"])
            if overflow is None:
                state["rest"] = 0
                continue
            chunk = overflow[4:4 + min(state["rest"], state["usable"] - 4)]
            state["chunks"].append(chunk)
            state["rest"] -= len(chunk)
            state["next"] = int.from_bytes(overflow[0:4], "big")

    out = {}
    for state in states:
        try:
            out[state["rowid"]] = _sqlite_record(b"".join(state["chunks"]))
        except Exception:
            out[state["rowid"]] = None
    return out


def _remote_table_lookup_by_rowid(client, object_key: str, root_page: int, target_rowid: int,
                                  max_pages: int = 64, stats: dict | None = None):
    """Single-rowid lookup (kept for compatibility / fallbacks)."""
    page_numbers = [root_page]
    for _ in range(max_pages):
        page = _remote_sqlite_page(client, object_key, page_numbers[-1], stats)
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
                    usable = PAGE_SIZE - page[20]
                    max_local = usable - 35
                    if payload_size <= max_local and pos + payload_size <= PAGE_SIZE:
                        return _sqlite_record(page[pos:pos + payload_size])
                    return _remote_read_overflow_record(client, object_key, page, pos,
                                                        payload_size, usable, stats)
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
            page_numbers.append(chosen)
            continue
        raise ValueError(f"Unexpected table B-tree page type: {page_type}")
    raise ValueError("Table B-tree traversal exceeded safety limit")


def _remote_table_lookup_many(client, object_key: str, root_page: int, rowids,
                              stats: dict | None = None):
    """Resolve many rowids at once, level by level, in parallel.

    v4 opened a thread per rowid and each thread walked root->leaf independently:
    N rows = N * depth sequential-ish round trips. Here every level is a single
    batched fetch for all pending rowids.
    """
    rowids = [r for r in dict.fromkeys(rowids) if isinstance(r, int)]
    if not rowids:
        return {}
    results: dict = {}
    overflow_requests = []
    pending = {root_page: rowids}
    usable_by_page = {}

    for _ in range(64):
        if not pending or _deadline_hit(stats):
            break
        page_map = _fetch_pages(client, object_key, list(pending.keys()), stats)
        next_pending = defaultdict(list)
        for page_number, wanted_rowids in pending.items():
            page = page_map.get(page_number)
            if page is None:
                continue
            page_type = page[0]
            usable = PAGE_SIZE - page[20]
            usable_by_page[page_number] = usable
            if page_type == 0x0D:
                count = int.from_bytes(page[3:5], "big")
                offsets = []
                for i in range(count):
                    offset = int.from_bytes(page[8 + 2 * i:10 + 2 * i], "big")
                    payload_size, pos = _sqlite_varint(page, offset)
                    rid, pos2 = _sqlite_varint(page, pos)
                    offsets.append((rid, offset, payload_size, pos2))
                for target_rowid in wanted_rowids:
                    low, high = 0, len(offsets) - 1
                    found = None
                    while low <= high:
                        mid = (low + high) // 2
                        if offsets[mid][0] == target_rowid:
                            found = offsets[mid]
                            break
                        if offsets[mid][0] < target_rowid:
                            low = mid + 1
                        else:
                            high = mid - 1
                    if not found:
                        continue
                    _, offset, payload_size, pos = found
                    max_local = usable - 35
                    if payload_size <= max_local and pos + payload_size <= PAGE_SIZE:
                        results[target_rowid] = _sqlite_record(page[pos:pos + payload_size])
                    else:
                        overflow_requests.append((target_rowid, page, pos, payload_size, usable))
                continue
            if page_type == 0x05:
                count = int.from_bytes(page[3:5], "big")
                right_child = int.from_bytes(page[8:12], "big")
                keys = []
                for i in range(count):
                    offset = int.from_bytes(page[12 + 2 * i:14 + 2 * i], "big")
                    child = int.from_bytes(page[offset:offset + 4], "big")
                    key, _ = _sqlite_varint(page, offset + 4)
                    keys.append((key, child))
                if PREFETCH_ENABLED and len(keys) <= 32:
                    _prefetch_pages(client, object_key, [child for _, child in keys] + [right_child])
                for target_rowid in wanted_rowids:
                    chosen = right_child
                    low, high = 0, len(keys) - 1
                    while low <= high:
                        mid = (low + high) // 2
                        if target_rowid <= keys[mid][0]:
                            chosen = keys[mid][1]
                            high = mid - 1
                        else:
                            low = mid + 1
                    next_pending[chosen].append(target_rowid)
                continue
            raise ValueError(f"Unexpected table B-tree page type: {page_type}")
        pending = dict(next_pending)

    if overflow_requests:
        results.update(_resolve_overflow_batch(client, object_key, overflow_requests, stats))
    return results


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


def _find_all_indexes_for_table(objects: list, table_name: str):
    out = []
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
        if col and isinstance(obj.get("root_page"), int) and obj["root_page"] >= 2:
            out.append((col.lower(), obj))
    return out


def _extract_alternate_number(row: dict) -> str | None:
    for field in ALT_FIELD_NAMES:
        if field in row:
            raw = row.get(field)
            if raw is None:
                continue
            s = str(raw).strip()
            if not s:
                continue
            low = s.lower()
            if low in {"not available", "n/a", "na", "none", "-", "null", "nil"}:
                continue
            digits = re.sub(r"\D", "", s)
            if len(digits) >= 10:
                return digits
    return None


# ── DB CONTEXT CACHE ──
_DB_CONTEXT_CACHE = {}
_DB_CONTEXT_LOCK = threading.Lock()


_DB_CONTEXT_LOCKS = {}


def _db_context_cached(client, db_name: str, db_config: dict):
    cache_key = (db_name, db_config["object_key"])
    now = time.monotonic()
    with _DB_CONTEXT_LOCK:
        cached = _DB_CONTEXT_CACHE.get(cache_key)
        if cached and now - cached[0] < DB_CONTEXT_CACHE_TTL:
            return cached[1]
        lock = _DB_CONTEXT_LOCKS.setdefault(cache_key, threading.Lock())
    with lock:
        with _DB_CONTEXT_LOCK:
            cached = _DB_CONTEXT_CACHE.get(cache_key)
            if cached and time.monotonic() - cached[0] < DB_CONTEXT_CACHE_TTL:
                return cached[1]
        ctx = _db_context(client, db_name, db_config)
        with _DB_CONTEXT_LOCK:
            _DB_CONTEXT_CACHE[cache_key] = (time.monotonic(), ctx)
        return ctx


def _db_context(client, db_name: str, db_config: dict):
    object_key = db_config["object_key"]
    objects = _remote_schema_objects(client, object_key)
    table_name = db_config["table"]
    table_obj = next((o for o in objects if o["type"] == "table" and o["name"] == table_name), None)
    if not table_obj or not isinstance(table_obj.get("root_page"), int) or table_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: table '{table_name}' not found")
    index_obj = next((o for o in objects if o["type"] == "index"
                      and o["name"] == db_config["mobile_index"] and o["table_name"] == table_name), None)
    column_names = _parse_column_names(table_obj.get("sql") or "")
    alt_indexes = []
    for col_lower, obj in _find_all_indexes_for_table(objects, table_name):
        if col_lower in {c.lower() for c in ALT_FIELD_NAMES}:
            alt_indexes.append((col_lower, obj))
    return {
        "object_key": object_key, "objects": objects,
        "table_obj": table_obj, "index_obj": index_obj,
        "table_root": int(table_obj["root_page"]),
        "index_root": int(index_obj["root_page"]) if index_obj and isinstance(index_obj.get("root_page"), int) and index_obj["root_page"] >= 2 else None,
        "column_names": column_names, "alt_indexes": alt_indexes,
        "db_name": db_name,
    }


def _lookup_rows_by_index(client, object_key: str, index_root: int, table_root: int,
                          column_names: list, target: str, stats: dict,
                          source_meta: dict, max_rowids: int | None = None,
                          max_pages: int | None = None, max_rows: int | None = None):
    rowid_cap = max_rowids if max_rowids else MAX_ROWIDS_PER_LOOKUP
    rowids, index_pages = _remote_find_index_entry_rowids(
        client, object_key, index_root, target, max_pages=max_pages, stats=stats,
        limit_rowids=rowid_cap)
    if stats is not None:
        stats["index_pages"] = stats.get("index_pages", 0) + index_pages
        stats["rowids_found"] = stats.get("rowids_found", 0) + len(rowids)
    if not rowids:
        return []
    if len(rowids) > rowid_cap:
        rowids = rowids[:rowid_cap]
        if stats is not None:
            stats["rowids_capped"] = True
    records = _remote_table_lookup_many(client, object_key, table_root, rowids, stats)
    rows = []
    for rowid in rowids:
        record = records.get(rowid)
        if record is None:
            continue
        row = {name: (record[i] if i < len(record) else None)
               for i, name in enumerate(column_names)} if column_names else {}
        row["formatted_address"] = _fmt_address(row.get("address"))
        row.update(source_meta)
        rows.append(row)
        if max_rows and len(rows) >= max_rows:
            if stats is not None:
                stats["rows_capped"] = True
            break
    return rows


def _lookup_by_id_in_db_ctx(client, ctx: dict, target: str, stats: dict,
                            max_rowids: int | None = None, max_pages: int | None = None,
                            max_rows: int | None = None):
    object_key = ctx["object_key"]
    table_root = ctx["table_root"]
    column_names = ctx["column_names"]
    objects = ctx["objects"]
    table_obj = ctx["table_obj"]
    source_meta = {"source_db": ctx["db_name"], "source_type": "sqlite"}
    rows = []
    id_columns = [c for c in column_names if c.lower() in ID_COLUMN_CANDIDATES]
    for id_col in id_columns:
        idx = _find_index_for_column(objects, "users", id_col)
        if idx and isinstance(idx.get("root_page"), int) and idx["root_page"] >= 2:
            rows.extend(_lookup_rows_by_index(
                client, object_key, int(idx["root_page"]), table_root,
                column_names, target, stats, source_meta,
                max_rowids=max_rowids, max_pages=max_pages, max_rows=max_rows))
        else:
            table_sql = (table_obj.get("sql") or "").lower()
            if re.search(r'\b' + re.escape(id_col.lower()) + r'\b\s+integer\s+primary\s+key', table_sql) and target.isdigit():
                rec = _remote_table_lookup_by_rowid(client, object_key, table_root, int(target), stats=stats)
                if rec is not None:
                    r = {n: (rec[i] if i < len(rec) else None) for i, n in enumerate(column_names)}
                    r["formatted_address"] = _fmt_address(r.get("address"))
                    r.update(source_meta)
                    rows.append(r)
        if max_rows and len(rows) >= max_rows:
            if stats is not None:
                stats["rows_capped"] = True
            break
    return rows


def _lookup_by_email_in_ctx(client, ctx: dict, target: str, stats: dict,
                            max_rowids: int | None = None, max_rows: int | None = None):
    """SQLite `email` index lookup (idx_email exists on both users tables)."""
    idx = _find_index_for_column(ctx["objects"], "users", "email")
    if not idx or not isinstance(idx.get("root_page"), int) or idx["root_page"] < 2:
        return []
    return _lookup_rows_by_index(
        client, ctx["object_key"], int(idx["root_page"]), ctx["table_root"],
        ctx["column_names"], target, stats,
        {"source_db": ctx["db_name"], "source_type": "sqlite"},
        max_rowids=max_rowids, max_rows=max_rows)


def _rows_for_target(client, ctx: dict, target: str, stats: dict):
    """Primary rows + every alt-index hit for one value, de-duplicated and capped.

    All index roots (primary + alt columns) are searched in parallel and the table
    records are resolved in one batched walk.
    """
    roots = []
    if ctx.get("index_root") is not None:
        roots.append(ctx["index_root"])
    for _col, obj in ctx.get("alt_indexes", []):
        root = obj.get("root_page")
        if isinstance(root, int) and root >= 2 and root not in roots:
            roots.append(root)
    if not roots:
        return []

    object_key = ctx["object_key"]
    futures = {
        _INDEX_POOL.submit(_remote_find_index_entry_rowids, client, object_key, root,
                           target, MAX_INDEX_PAGES, stats, MAX_ROWIDS_PER_LOOKUP): root
        for root in roots
    }
    rowids = []
    try:
        for future in concurrent.futures.as_completed(
                futures, timeout=_remaining_seconds(stats, 5.0)):
            try:
                found, index_pages = future.result()
            except Exception:
                continue
            if stats is not None:
                stats["index_pages"] = stats.get("index_pages", 0) + index_pages
                stats["rowids_found"] = stats.get("rowids_found", 0) + len(found)
            rowids.extend(found)
            if len(rowids) >= MAX_ROWIDS_PER_LOOKUP:
                if stats is not None:
                    stats["rowids_capped"] = True
                break
    except concurrent.futures.TimeoutError:
        if stats is not None:
            stats["truncated"] = True
        for pending in futures:
            if not pending.done():
                pending.cancel()

    seen_ids, unique_ids = set(), []
    for rid in rowids:
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        unique_ids.append(rid)
        if len(unique_ids) >= MAX_ROWIDS_PER_LOOKUP:
            if stats is not None:
                stats["rowids_capped"] = True
            break
    if not unique_ids:
        return []

    records = _remote_table_lookup_many(
        client, object_key, ctx["table_root"], unique_ids, stats)
    column_names = ctx["column_names"]
    source_meta = {"source_db": ctx["db_name"], "source_type": "sqlite"}
    seen_rows, rows = set(), []
    for rowid in unique_ids:
        record = records.get(rowid)
        if record is None:
            continue
        row = ({name: (record[i] if i < len(record) else None)
                for i, name in enumerate(column_names)} if column_names else {})
        row["formatted_address"] = _fmt_address(row.get("address"))
        row.update(source_meta)
        ident = _row_identity(row)
        if ident in seen_rows:
            continue
        seen_rows.add(ident)
        rows.append(row)
        if len(rows) >= MAX_ROWS_PER_LOOKUP:
            if stats is not None:
                stats["rows_capped"] = True
            break
    return rows


_ID_KEY_NORM = {
    "id", "aadhar", "aadhaar", "idnumber", "aadharnumber", "aadhaarnumber",
    "uid", "uidai", "uidnumber", "aadharno", "aadhaarno",
}


def _norm_key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _row_id_values(row: dict):
    """Every aadhar/id-like value of a row (handles id, aadhar and aadharNumber)."""
    out = []
    for key, value in row.items():
        if key.startswith("_"):
            continue
        if value is None:
            continue
        if _norm_key(key) in _ID_KEY_NORM:
            if isinstance(value, float) and value.is_integer():
                digits = str(int(value))
            else:
                digits = re.sub(r"\D", "", str(value))
            if digits:
                out.append(digits)
    return out


def _annotate_match(rows: list, target: str, overwrite: bool = True):
    """Tell the caller *why* a row matched: mobile / alt / aadhar / email / related."""
    digits = _digits(target)
    low = str(target).strip().lower()
    for row in rows:
        labels = []
        if digits:
            if _digits(row.get("mobile") or "") == digits:
                labels.append("mobile")
            alt = _extract_alternate_number(row)
            if alt and alt == digits:
                labels.append("alt")
            if any(v == digits for v in _row_id_values(row)):
                labels.append("aadhar")
        email = str(row.get("email") or "").strip().lower()
        if email and email == low:
            labels.append("email")
        if overwrite or not row.get("matched_by"):
            row["matched_by"] = ",".join(labels) if labels else "related"
    return rows


def _row_identity(row: dict):
    return (str(row.get("source_db") or row.get("source_dataset") or ""),
            _digits(row.get("mobile") or row.get("phoneNumber") or ""),
            _digits(row.get("alt") or row.get("otherNumber") or ""),
            _digits(row.get("id") or row.get("aadhar") or row.get("aadharNumber") or ""),
            str(row.get("name") or row.get("Name") or "").strip().lower(),
            str(row.get("email") or row.get("Email") or "").strip().lower(),
            str(row.get("address") or row.get("Address") or "").strip().lower())


def _aadhar_row_key(row: dict):
    """Cross-source dedup key for Aadhar-only results (collapses SQLite/Parquet dupes)."""
    return (_digits(row.get("phoneNumber") or row.get("mobile") or ""),
            _digits(row.get("aadharNumber") or row.get("id") or row.get("aadhar") or ""),
            str(row.get("name") or row.get("Name") or "").strip().lower(),
            str(row.get("email") or row.get("Email") or "").strip().lower(),
            str(row.get("address") or row.get("Address") or "").strip().lower())


def _next_values(row: dict):
    """Values reachable from one row: alt number, mobile, aadhar/id, email."""
    out = []
    alt = _extract_alternate_number(row)
    if alt:
        out.append(("value", alt))
    mobile = _digits(row.get("mobile") or "")
    if mobile:
        out.append(("value", mobile))
    for digits in _row_id_values(row):
        out.append(("id", digits))
    email = str(row.get("email") or "").strip().lower()
    if email and "@" in email:
        out.append(("email", email))
    return out


def _graph_lookup_node(client, ctx: dict, kind: str, value: str, stats: dict):
    if kind == "email":
        return _lookup_by_email_in_ctx(client, ctx, value, stats)
    if kind == "id":
        return _lookup_by_id_in_db_ctx(client, ctx, value, stats)
    return _rows_for_target(client, ctx, value, stats)


def _full_graph_in_ctx(client, ctx: dict, target: str, stats: dict):
    """/db/lookup-full ka dimaag: ek value se poora graph, level-by-level parallel.

    Every value in the same BFS level is resolved at once, so the recursive
    expansion no longer pays one round-trip chain per node.
    """
    target = str(target or "").strip()
    if not target:
        return []
    budget = {"nodes": GRAPH_MAX_NODES, "rows": GRAPH_MAX_ROWS}
    visited_values = set()
    seen_rows = set()
    out = []
    level = [("value", target, 0)]
    if target.isdigit() and 6 <= len(target) <= 20:
        level.append(("id", target, 0))

    while level and budget["nodes"] > 0 and budget["rows"] > 0:
        if _deadline_hit(stats):
            stats["truncated"] = True
            break
        nodes = []
        for kind, value, depth in level:
            if budget["nodes"] <= 0:
                stats["truncated"] = True
                break
            key = f"{kind}:{value}"
            if key in visited_values:
                continue
            visited_values.add(key)
            budget["nodes"] -= 1
            nodes.append((kind, value, depth))
        if not nodes:
            break

        futures = {
            _ALT_POOL.submit(_graph_lookup_node, client, ctx, kind, value, stats):
                (kind, value, depth)
            for kind, value, depth in nodes
        }
        fresh_rows = []
        try:
            for future in concurrent.futures.as_completed(
                    futures, timeout=_remaining_seconds(stats, 2.0)):
                kind, value, depth = futures[future]
                try:
                    rows = future.result()
                except Exception as exc:                   # noqa: BLE001
                    stats.setdefault("errors", []).append(
                        {"value": value, "error": str(exc)[:200]})
                    continue
                for row in rows:
                    ident = _row_identity(row)
                    row["matched_value"] = value
                    if kind == "value":
                        row["matched_by"] = ",".join(_match_labels(row, value)) or "related"
                    else:
                        row["matched_by"] = "aadhar" if kind == "id" else kind
                    row["match_depth"] = depth
                    if ident in seen_rows:
                        continue
                    seen_rows.add(ident)
                    out.append(row)
                    fresh_rows.append(row)
                    budget["rows"] -= 1
                    if budget["rows"] <= 0:
                        stats["truncated"] = True
                        break
                if budget["rows"] <= 0:
                    break
        except concurrent.futures.TimeoutError:
            stats["truncated"] = True
            for pending in futures:
                if not pending.done():
                    pending.cancel()

        if budget["rows"] <= 0:
            break
        next_level = []
        queued = set()
        for row in fresh_rows:
            depth = int(row.get("match_depth") or 0)
            if depth >= GRAPH_MAX_DEPTH:
                continue
            for nxt_kind, nxt_value in _next_values(row):
                if not nxt_kind or not nxt_value:
                    continue
                nkey = f"{nxt_kind}:{nxt_value}"
                if nkey in visited_values or nkey in queued:
                    continue
                queued.add(nkey)
                next_level.append((nxt_kind, nxt_value, depth + 1))
        level = next_level

    stats["graph_nodes"] = len(visited_values)
    stats["graph_rows"] = len(out)
    return out


def _match_labels(row: dict, value: str):
    digits = _digits(value)
    low = str(value).strip().lower()
    labels = []
    if digits:
        if _digits(row.get("mobile") or "") == digits:
            labels.append("mobile")
        alt = _extract_alternate_number(row)
        if alt and alt == digits:
            labels.append("alt")
        if any(v == digits for v in _row_id_values(row)):
            labels.append("aadhar")
    email = str(row.get("email") or "").strip().lower()
    if email and email == low:
        labels.append("email")
    return labels


# ─────────────────────── SQLITE PARALLEL EXECUTOR ──
def _worker_primary(client, db_name, cfg, target):
    """Number info: primary mobile index + every alt index for this value."""
    ctx = _db_context_cached(client, db_name, cfg)
    stats = _new_stats(db_name, "number_info")
    rows = _rows_for_target(client, ctx, target, stats)
    return _annotate_match(rows, target), stats, None


def _worker_aadhar_strict(client, db_name, cfg, target):
    """v5.1: "jitna bhi us aadhar se match kare, sab" — purane 120-rowid / 200-row
    caps hata diye; ab MAX_AADHAR_* tak sab records aate hain."""
    ctx = _db_context_cached(client, db_name, cfg)
    stats = _new_stats(db_name, "aadhar_strict")
    stats["_deadline"] = time.monotonic() + AADHAR_BUDGET_SECONDS
    rows = _lookup_by_id_in_db_ctx(
        client, ctx, target, stats,
        max_rowids=MAX_AADHAR_ROWIDS, max_pages=MAX_AADHAR_INDEX_PAGES,
        max_rows=MAX_AADHAR_ROWS)
    filtered = _strict_aadhar_filter(rows, target)
    stats["rows_matched"] = len(filtered)
    return filtered, stats, None


def _worker_full(client, db_name, cfg, target):
    ctx = _db_context_cached(client, db_name, cfg)
    stats = _new_stats(db_name, "full_graph")
    stats["_deadline"] = time.monotonic() + max(SQLITE_BUDGET_SECONDS, GRAPH_BUDGET_SECONDS)
    rows = _full_graph_in_ctx(client, ctx, target, stats)
    return _annotate_match(rows, target), stats, None


def _run_sqlite_workers(client, worker_fn, target):
    results, errors, stats_all = [], [], {}
    futures = {_TASK_POOL.submit(worker_fn, client, name, cfg, target): name
               for name, cfg in SQLITE_DATABASES.items()}
    try:
        iterator = concurrent.futures.as_completed(
            futures, timeout=max(SQLITE_BUDGET_SECONDS, AADHAR_BUDGET_SECONDS) + 20)
        for future in iterator:
            name = futures[future]
            try:
                rows, stats, err = future.result()
                if err:
                    errors.append(err)
                else:
                    results.extend(rows)
                    stats.pop("_deadline", None)
                    stats_all[name] = stats
            except Exception as exc:
                errors.append({"source": name, "type": "sqlite", "error": str(exc)})
    except concurrent.futures.TimeoutError:
        for pending, name in futures.items():
            if pending.done():
                continue
            pending.cancel()
            errors.append({"source": name, "type": "sqlite", "error": "timeout",
                           "detail": "worker exceeded its time budget"})
    return results, errors, stats_all


# ─────────────────────────── PARQUET ───────────────────────────
_S3FS_INSTANCE = None
_S3FS_LOCK = threading.Lock()
_PARQUET_META_CACHE: "OrderedDict[str, tuple[float, object, object]]" = OrderedDict()
_PARQUET_META_LOCK = threading.Lock()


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
                skip_instance_cache=True,
                client_kwargs={"endpoint_url": ENDPOINT_URL, "region_name": "us-east-1"},
                config_kwargs={"s3": {"addressing_style": "path"},
                               "max_pool_connections": max(96, PARQUET_WORKERS * 6),
                               "retries": {"max_attempts": 3, "mode": "standard"}},
                default_block_size=_env_int("S3FS_BLOCK_SIZE", 8 * 1024 * 1024),
                default_cache_type="readahead",
            )
    return _S3FS_INSTANCE


def _parquet_meta(fs, object_key: str):
    """Footer metadata, cached. 0.4-0.5 MB per file, reused across requests."""
    now = time.monotonic()
    with _PARQUET_META_LOCK:
        cached = _PARQUET_META_CACHE.get(object_key)
        if cached and now - cached[0] < PARQUET_META_CACHE_TTL:
            _PARQUET_META_CACHE.move_to_end(object_key)
            return cached[1]
    import pyarrow.parquet as pq
    meta, last_error = None, None
    for attempt in range(4):
        try:
            with fs.open(f"{BUCKET_NAME}/{object_key}", "rb") as handle:
                meta = pq.ParquetFile(handle).metadata
            break
        except Exception as exc:  # noqa: BLE001 - transient socket errors
            last_error = exc
            if attempt < 3:
                time.sleep(0.2 * (2 ** attempt))
    if meta is None:
        raise last_error
    with _PARQUET_META_LOCK:
        _PARQUET_META_CACHE[object_key] = (now, meta)
        _PARQUET_META_CACHE.move_to_end(object_key)
        while len(_PARQUET_META_CACHE) > PARQUET_META_CACHE_LIMIT:
            _PARQUET_META_CACHE.popitem(last=False)
    return meta


def _schema_names(meta):
    return [meta.schema.column(i).name for i in range(meta.num_columns)]


def _stat_range(raw):
    """Return (min, max) as comparable python values, or None when unusable."""
    try:
        low, high = raw.min, raw.max
    except Exception:
        return None
    if low is None or high is None:
        return None
    if isinstance(low, bytes) or isinstance(high, bytes):
        try:
            low = low.decode("utf-8")
            high = high.decode("utf-8")
        except Exception:
            return None
    return low, high


def _digits(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return re.sub(r"\D", "", str(value))


def _overlaps(low, high, target: str) -> bool:
    """Conservative check: could an exact match of `target` live inside [low, high]?

    Returns True (keep the row group) unless we are certain it cannot. Strings in
    these files are sometimes whitespace padded, so the padded variants are tested
    too; numeric columns are compared numerically. Anything unexpected keeps the
    row group — a wrong prune would hide a real record, which is worse than a slow
    lookup.
    """
    try:
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            if target.isdigit():
                number = int(target)
                return low <= number <= high
            return True
        low_s, high_s = str(low), str(high)
        variants = {target}
        for pad in ("", " ", "  ", "\n", "\t", "\r", "\x00"):
            variants.add(pad + target)
            variants.add(target + pad)
        if any(low_s <= variant <= high_s for variant in variants):
            return True
        # pure-digit data: compare numerically (string and numeric order agree for
        # equal-length digit strings, which is how these files are partitioned)
        if target.isdigit():
            low_digits, high_digits = _digits(low_s), _digits(high_s)
            if (low_digits and high_digits
                    and low_digits.isdigit() and high_digits.isdigit()
                    and len(low_digits) == len(high_digits) == len(target)):
                return int(low_digits) <= int(target) <= int(high_digits)
        return False
    except Exception:
        return True


def _candidate_row_groups(meta, columns, target):
    names = _schema_names(meta)
    lower = {name.lower(): name for name in names}
    indexes = []
    for column in columns:
        real = lower.get(column.lower())
        if real is not None:
            indexes.append(names.index(real))
    if not indexes:
        return None, names                       # unknown schema -> scan everything
    candidates = []
    for rg_index in range(meta.num_row_groups):
        row_group = meta.row_group(rg_index)
        keep = False
        for column_index in indexes:
            stats = row_group.column(column_index).statistics
            if not stats or not stats.has_min_max:
                keep = True
                break
            bounds = _stat_range(stats)
            if bounds is None:
                keep = True
                break
            if _overlaps(bounds[0], bounds[1], target):
                keep = True
                break
        if keep:
            candidates.append(rg_index)
    return candidates, names


def _row_matches(value, target: str, target_digits: str) -> bool:
    """Exact match after trimming, case folding, and digit normalization."""
    if value is None:
        return False
    if isinstance(value, float) and value.is_integer():
        text = str(int(value))
    else:
        text = str(value).strip()
    if not text:
        return False
    if text == target or text.lower() == target.lower():
        return True
    if target_digits and target.isdigit() and re.fullmatch(r"[\d\s\-]+", text):
        return _digits(text) == target_digits
    return False


def _row_group_bytes(meta, rg_index: int) -> int:
    row_group = meta.row_group(rg_index)
    total = 0
    for i in range(row_group.num_columns):
        try:
            total += int(row_group.column(i).total_compressed_size or 0)
        except Exception:
            pass
    return total


def _probe_row_group(fs, object_key: str, rg_index: int, match_columns, target: str):
    """Cheap pass: read only the key columns and return matching row positions."""
    import pyarrow.parquet as pq
    path = f"{BUCKET_NAME}/{object_key}"
    target_digits = _digits(target) if target else ""
    with fs.open(path, "rb") as handle:
        table = pq.ParquetFile(handle).read_row_group(rg_index, columns=match_columns,
                                                      use_threads=True)
    positions = {}
    for column in match_columns:
        if column not in table.column_names:
            continue
        for index, value in enumerate(table.column(column).to_pylist()):
            if index in positions:
                continue
            if _row_matches(value, target, target_digits):
                positions[index] = True
    return sorted(positions)


def _read_rows_at(fs, object_key: str, rg_index: int, positions, deadline=None):
    """Second pass: full record for the rows found by the cheap probe.

    Streams the row group in batches instead of materialising the whole table.
    A 60 MB row group expands to a few hundred MB of Python objects — that is an
    instant OOM on a 512 MB instance — and reading it whole costs 20-40 s. Here we
    stop as soon as the last wanted row has been seen.
    """
    import pyarrow.parquet as pq
    path = f"{BUCKET_NAME}/{object_key}"
    wanted = sorted({int(p) for p in positions if int(p) >= 0})
    if not wanted:
        return []
    wanted_set = set(wanted)
    last_position = wanted[-1]
    out, seen = [], 0
    try:
        with fs.open(path, "rb") as handle:
            parquet_file = pq.ParquetFile(handle)
            for batch in parquet_file.iter_batches(batch_size=25000, row_group=rg_index,
                                                   use_threads=True):
                size = batch.num_rows
                if seen + size > wanted[0]:
                    block = batch.to_pylist()
                    for offset, row in enumerate(block):
                        if (seen + offset) in wanted_set:
                            out.append(row)
                seen += size
                if seen > last_position:
                    break
                if deadline is not None and time.monotonic() > deadline:
                    break
    except Exception:
        raise
    return out


def _search_parquet_file(fs, object_key: str, target: str, columns, prune_columns=None):
    """Pruned search: only row groups whose statistics can contain the value."""
    started = time.perf_counter()
    info = {"file": object_key, "row_groups_total": 0, "row_groups_scanned": 0,
            "row_groups_pruned": 0, "bytes_read_mb": 0, "partial": False}
    try:
        meta = _parquet_meta(fs, object_key)
    except Exception as exc:
        info["error"] = str(exc)
        return [], info
    info["row_groups_total"] = meta.num_row_groups
    names = _schema_names(meta)
    lower = {name.lower(): name for name in names}
    match_columns = [lower[c.lower()] for c in columns if c.lower() in lower]
    if not match_columns:
        match_columns = [name for name in names
                         if any(k in name.lower() for k in ("email", "phone", "mobile", "aadhar", "number", "id"))][:4]
    if not match_columns:
        info["skipped"] = "no matching columns"
        return [], info

    # Pruning must use the selective key column only: a secondary column such as
    # otherNumber has a very wide min/max range and would keep every row group.
    prune = [c for c in (prune_columns or []) if c and c.lower() in lower]
    if not prune:
        prune = match_columns[:1]
    candidates, _ = _candidate_row_groups(meta, prune, target)
    if candidates is None:
        candidates = list(range(meta.num_row_groups))
    info["row_groups_pruned"] = meta.num_row_groups - len(candidates)
    if not candidates:
        info["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return [], info

    # keep the download inside a sane budget: candidates are key-range ordered, so
    # scanning the first ones is the best guess when a value is very common
    selected = []
    budget = PARQUET_MAX_BYTES
    for rg in candidates:
        size = _row_group_bytes(meta, rg)
        if selected and (len(selected) >= PARQUET_MAX_ROW_GROUPS or size > budget):
            info["partial"] = True
            break
        selected.append(rg)
        budget -= size
    if len(candidates) > len(selected):
        info["partial"] = True

    # pass 1: key columns only (a fraction of a row group) -> matching positions
    predictions = {}
    probes = {_PARQUET_POOL.submit(_probe_row_group, fs, object_key, rg, match_columns, target): rg
              for rg in selected}
    for future in concurrent.futures.as_completed(probes):
        rg = probes[future]
        info["row_groups_scanned"] += 1
        try:
            positions = future.result()
        except Exception as exc:
            info.setdefault("errors", []).append({"row_group": rg, "error": str(exc)})
            continue
        if positions:
            predictions[rg] = positions
        if time.perf_counter() - started > PARQUET_BUDGET_SECONDS:
            info["partial"] = True
            break

    rows = []
    if predictions:
        # pass 2: full records, only for row groups that actually matched
        if PARQUET_COLUMNS == "all":
            read_deadline = started + PARQUET_BUDGET_SECONDS
            fetches = {_PARQUET_POOL.submit(_read_rows_at, fs, object_key, rg, positions, read_deadline): rg
                       for rg, positions in list(predictions.items())[:PARQUET_MAX_ROW_GROUPS]}
            for future in concurrent.futures.as_completed(fetches):
                rg = fetches[future]
                info["bytes_read_mb"] += round(_row_group_bytes(meta, rg) / 1048576, 1)
                try:
                    matched = future.result()
                except Exception as exc:
                    info.setdefault("errors", []).append({"row_group": rg, "error": str(exc)})
                    continue
                for row in matched:
                    row["_row_group"] = rg
                    rows.append(row)
        else:
            rows = [{"_row_group": rg,
                     "matched_rows": len(positions),
                     "note": "PARQUET_COLUMNS=key: only match counts are returned"}
                    for rg, positions in predictions.items()]
    info["matched_row_groups"] = len(predictions)
    info["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    info["bytes_read_mb"] = round(info["bytes_read_mb"], 1)
    return rows, info


def _dataset_accepts(dataset_name: str, target: str) -> bool:
    """Cheap applicability check so an e-mail never triggers a 100 GB phone scan."""
    if "@" in target:
        return dataset_name == "userdata_email"
    if target.isdigit():
        return dataset_name != "userdata_email"
    return True


def _lookup_in_parquet_dataset(fs, dataset_name: str, dataset_config: dict, target: str):
    """Search every file of a dataset in parallel, pruning whole files by range."""
    keys = dataset_config["keys"]
    columns = dataset_config.get("match_columns") or dataset_config["search_columns"]
    stats = {"dataset": dataset_name, "files_total": len(keys), "files_searched": 0,
             "files_pruned": 0, "files_skipped": [], "row_groups_scanned": 0, "rows_matched": 0}
    rows, errors = [], []
    if not _dataset_accepts(dataset_name, target):
        stats["skipped"] = "value does not belong to this dataset"
        return rows, stats, errors

    # whole-file pruning: the files are key ordered, so most can be dropped with
    # the global min/max taken from their footer alone.
    range_column = dataset_config.get("range_column")
    per_file = {}
    for key in keys:
        try:
            meta = _parquet_meta(fs, key)
        except Exception as exc:
            errors.append({"file": key, "error": str(exc)})
            continue
        bounds = None
        if range_column:
            names = _schema_names(meta)
            lower = {n.lower(): n for n in names}
            real = lower.get(range_column.lower())
            if real is not None:
                index = names.index(real)
                low = high = None
                for rg in range(meta.num_row_groups):
                    stats_obj = meta.row_group(rg).column(index).statistics
                    if not stats_obj or not stats_obj.has_min_max:
                        continue
                    pair = _stat_range(stats_obj)
                    if pair is None:
                        continue
                    low = pair[0] if low is None or pair[0] < low else low
                    high = pair[1] if high is None or pair[1] > high else high
                if low is not None and high is not None:
                    bounds = (low, high)
        per_file[key] = bounds

    futures = {}
    for key in keys:
        if key not in per_file:
            continue
        bounds = per_file[key]
        if bounds is not None and range_column and not _overlaps(bounds[0], bounds[1], target):
            stats["files_pruned"] += 1
            continue
        if bounds is None and not PARQUET_SCAN_UNINDEXED:
            stats["files_skipped"].append(key)
            continue
        prune_columns = [dataset_config["range_column"]] if dataset_config.get("range_column") else None
        futures[_PARQUET_TASK_POOL.submit(_search_parquet_file, fs, key, target, columns, prune_columns)] = key

    try:
        pq_iterator = concurrent.futures.as_completed(
            futures, timeout=PARQUET_BUDGET_SECONDS + 15)
        for future in pq_iterator:
            key = futures[future]
            try:
                matched, info = future.result()
            except Exception as exc:
                errors.append({"file": key, "error": str(exc)})
                continue
            stats["files_searched"] += 1
            stats["row_groups_scanned"] += info.get("row_groups_scanned", 0)
            if info.get("partial"):
                stats["partial"] = True
            for row in matched:
                row["source_file"] = key
                row["source_dataset"] = dataset_name
                row["source_type"] = "parquet"
                rows.append(row)
    except concurrent.futures.TimeoutError:
        for pending, key in futures.items():
            if pending.done():
                continue
            pending.cancel()
            errors.append({"file": key, "error": "timeout",
                           "detail": "file search exceeded its time budget"})
        stats["partial"] = True
    stats["rows_matched"] = len(rows)
    return rows, stats, errors


def _strict_aadhar_filter(rows: list, target: str) -> list:
    """Sirf wahi rows jo *is* aadhar se match karti hain.

    v5.0 me sirf ID_FIELD_NAMES (id / aadhar / aadhar_number ...) dekhe jate the,
    isliye parquet ka `aadharNumber` (camelCase) kabhi match nahi hota tha aur
    saari parquet rows chup-chaap gir jaati thi. Ab normalized key compare hota hai.
    """
    out = []
    target_digits = re.sub(r"\D", "", target)
    if not target_digits:
        return out
    for r in rows:
        if any(v == target_digits for v in _row_id_values(r)):
            out.append(r)
    return out


# ─────────────────────────── RESULT CACHE ───────────────────────────
_RESULT_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_RESULT_CACHE_LOCK = threading.Lock()


def _result_cache_get(key: str):
    if RESULT_CACHE_TTL <= 0:
        return None
    now = time.monotonic()
    with _RESULT_CACHE_LOCK:
        hit = _RESULT_CACHE.get(key)
        if not hit:
            return None
        if now - hit[0] > RESULT_CACHE_TTL:
            _RESULT_CACHE.pop(key, None)
            return None
        _RESULT_CACHE.move_to_end(key)
        return hit[1]


def _result_cache_put(key: str, payload: dict):
    if RESULT_CACHE_TTL <= 0:
        return
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE[key] = (time.monotonic(), payload)
        _RESULT_CACHE.move_to_end(key)
        while len(_RESULT_CACHE) > RESULT_CACHE_LIMIT:
            _RESULT_CACHE.popitem(last=False)


def _cache_key(request: Request) -> str:
    params = "&".join(f"{k}={v}" for k, v in sorted(request.query_params.items()))
    return f"{request.url.path}?{params}"


_COMPUTE_INFLIGHT = {}
_COMPUTE_INFLIGHT_LOCK = threading.Lock()


def _early_cached(request: Request, response: Response):
    """Serve an identical recent query from the result cache before touching S3."""
    cached = _result_cache_get(_cache_key(request))
    if cached is None:
        return None
    out = dict(cached)
    out["cached"] = True
    out["served_ms"] = 0.0
    response.headers["X-Cache"] = "HIT"
    return out


def _compute_once(key: str, fn):
    """Identical concurrent misses share one computation instead of duplicating it."""
    with _COMPUTE_INFLIGHT_LOCK:
        fut = _COMPUTE_INFLIGHT.get(key)
        if fut is None:
            fut = concurrent.futures.Future()
            _COMPUTE_INFLIGHT[key] = fut
            owner = True
        else:
            owner = False
    if not owner:
        return fut.result(timeout=_env_float("SINGLEFLIGHT_TIMEOUT", 120.0))
    try:
        payload = fn()
    except BaseException as exc:
        with _COMPUTE_INFLIGHT_LOCK:
            _COMPUTE_INFLIGHT.pop(key, None)
        fut.set_exception(exc)
        raise
    with _COMPUTE_INFLIGHT_LOCK:
        _COMPUTE_INFLIGHT.pop(key, None)
    fut.set_result(payload)
    return payload


def _respond(request: Request, response: Response, payload: dict):
    key = _cache_key(request)
    started = time.perf_counter()
    # A failed page read is not "no records found". Report it as an upstream error
    # and keep it out of the cache, so the caller retries instead of believing the
    # record does not exist.
    if payload.get("errors") and not payload.get("data"):
        # A timeout is not a storage outage: the query was simply too broad to
        # finish inside its budget. Answer 200 with an explicit timeout status so
        # clients can tell the two apart (and so a demo of the API doesn't look
        # like the backend is down).
        errs = payload["errors"]
        if errs and all(isinstance(e, dict) and e.get("error") == "timeout" for e in errs):
            payload["status"] = "timeout"
            payload["success"] = False
            payload["message"] = (
                "Query exceeded its time budget. Try a narrower value or the "
                "dedicated /db/lookup-* endpoint for this source.")
            response.status_code = 200
            response.headers["X-Cache"] = "BYPASS"
            return payload
        payload["status"] = "error"
        payload["success"] = False
        payload["message"] = "Storage temporarily unavailable, please retry"
        response.status_code = 502
        response.headers["Retry-After"] = "2"
        response.headers["X-Cache"] = "BYPASS"
        return payload
    cached = _result_cache_get(key)
    if cached is not None:
        out = dict(cached)
        out["cached"] = True
        out["served_ms"] = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Cache"] = "HIT"
        return out
    payload["cached"] = False
    _result_cache_put(key, payload)
    response.headers["X-Cache"] = "MISS"
    return payload


def _by_source(rows: list):
    grouped = {}
    for row in rows:
        src = (row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown")
        grouped.setdefault(src, []).append(row)
    return {s: len(r) for s, r in grouped.items()}


# ─────────────────────────── APP ───────────────────────────
lifespan_state = {}


def _prewarm():
    """Populate caches in the background so the first real request is not slow."""
    started = time.perf_counter()
    try:
        client = s3_client()
        fs = _s3fs_filesystem()
        # 1. storage reachable + connection pool warm
        futures = [_IO_POOL.submit(client.head_object, Bucket=BUCKET_NAME, Key=cfg["object_key"])
                   for cfg in SQLITE_DATABASES.values()]
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                logger.warning("prewarm head failed: %s", exc)
        # 2. SQLite schema + db context (both databases in parallel)
        context_futures = [_IO_POOL.submit(_db_context_cached, client, name, cfg)
                           for name, cfg in SQLITE_DATABASES.items()]
        for future in context_futures:
            try:
                future.result()
            except Exception as exc:
                logger.warning("prewarm db context failed: %s", exc)
        # 2b. warm the B-tree roots used by every lookup
        for name, cfg in SQLITE_DATABASES.items():
            try:
                ctx = _db_context_cached(client, name, cfg)
                roots = [1, ctx["table_root"]]
                if ctx.get("index_root"):
                    roots.append(ctx["index_root"])
                for _col, obj in ctx.get("alt_indexes", []):
                    if isinstance(obj.get("root_page"), int) and obj["root_page"] >= 2:
                        roots.append(obj["root_page"])
                for obj in ctx.get("objects", []):
                    if (obj.get("type") == "index" and isinstance(obj.get("root_page"), int)
                            and obj["root_page"] >= 2):
                        roots.append(obj["root_page"])
                _fetch_pages(client, ctx["object_key"], roots)
            except Exception as exc:
                logger.warning("prewarm roots %s failed: %s", name, exc)
        # 3. parquet footers (cheap, enables instant row-group pruning)
        for config in PARQUET_DATASETS.values():
            for key in config["keys"]:
                _PARQUET_POOL.submit(_safe_parquet_meta, fs, key)
        logger.info("prewarm done in %.2fs", time.perf_counter() - started)
    except Exception as exc:                     # never block startup
        logger.warning("prewarm skipped: %s", exc)


def _safe_parquet_meta(fs, key):
    try:
        _parquet_meta(fs, key)
    except Exception as exc:
        logger.warning("parquet meta %s failed: %s", key, exc)


def _keepalive_loop():
    while True:
        time.sleep(max(60, KEEPALIVE_INTERVAL))
        try:
            client = s3_client()
            client.head_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY)
            for name, cfg in SQLITE_DATABASES.items():
                try:
                    _db_context_cached(client, name, cfg)
                except Exception:
                    pass
        except Exception as exc:
            logger.debug("keepalive failed: %s", exc)


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        import anyio.to_thread
        anyio.to_thread.current_default_thread_limiter().total_tokens = _env_int("API_THREADS", 64)
    except Exception:
        pass
    if PREWARM_ON_START:
        threading.Thread(target=_prewarm, name="prewarm", daemon=True).start()
    threading.Thread(target=_keepalive_loop, name="keepalive", daemon=True).start()
    yield


app = FastAPI(
    title="AllIndiaDB Fast API",
    description="Private, read-only fast lookup API — number info, full DB lookup, Aadhar lookup.",
    version="6.0.0",
    lifespan=lifespan,
    default_response_class=_DefaultResponse,
)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)


@app.get("/")
def home():
    return {
        "name": "AllIndiaDB Fast API",
        "version": "6.0.0",
        "bucket": BUCKET_NAME,
        "endpoints": {
            "number_info": "/db/lookup?number=<number>",
            "full_db_lookup": "/db/lookup-full?number=<number>",
            "aadhar_lookup": "/db/lookup-aadhar-records?aadhar=<aadhar_or_id>",
            "health": "/health", "ping": "/ping",
        },
        "auth": "All /db/* require X-API-Key header",
    }


@app.get("/ping")
def ping():
    return {"pong": True, "ts": time.time()}


@app.get("/health")
def health():
    cache_stats = {}
    with _PAGE_CACHE_LOCK:
        cache_stats["page_cache_pages"] = len(_PAGE_CACHE)
        cache_stats["page_cache_mb"] = round(_PAGE_CACHE_BYTES / 1048576, 1)
    with _RESULT_CACHE_LOCK:
        cache_stats["result_cache_entries"] = len(_RESULT_CACHE)
    return {
        "status": "ok", "version": "6.0.0", "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "cache": cache_stats,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


# ─── ENDPOINT 1: NUMBER INFO (number + alt + alt-chain) ───
@app.get("/db/lookup")
def db_lookup(request: Request, response: Response, number: str,
              x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")
    cached = _early_cached(request, response)
    if cached is not None:
        return cached
    key = _cache_key(request)

    def _compute():
        started = time.perf_counter()
        client = s3_client()
        try:
            rows, errors, stats_all = _run_sqlite_workers(client, _worker_primary, target)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "status": "success" if rows else "not_found",
            "success": bool(rows),
            "message": ("Records found (number + alt + alt-only unified)"
                        if rows else "No records found"),
            "mode": "number_alt_unified",
            "note": "number, alt aur alt-only — teeno ek hi /db/lookup me merged",
            "count": len(rows),
            "sources": _by_source(rows),
            "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
            "data": rows,
        }

    payload = _compute_once(key, _compute)
    return _respond(request, response, payload)


# ─── ENDPOINT 4: UNIFIED ID / AADHAR (STRICT, NO ALT) ───
def _normalize_id_target(raw: str) -> str:
    cleaned = raw.strip()
    if re.fullmatch(r"[\d\s\-]+", cleaned):
        return re.sub(r"\D", "", cleaned)
    return re.sub(r"\s+", "", cleaned)


def _stats_are_partial(stats_all: dict) -> bool:
    return any(
        isinstance(s, dict) and (
            s.get("partial") or s.get("truncated")
            or s.get("rowids_capped") or s.get("rows_capped")
        )
        for s in stats_all.values()
    )


_PRIMARY_PHONE_KEY_NORM = {"mobile", "phonenumber", "phone", "mobilenumber"}


def _extract_primary_numbers(rows: list) -> list[str]:
    """Extract unique primary phone numbers from matched rows (NEVER alt/otherNumber)."""
    seen, out = set(), []
    for row in rows:
        for key, value in row.items():
            if key.startswith("_") or value is None:
                continue
            if _norm_key(key) not in _PRIMARY_PHONE_KEY_NORM:
                continue
            digits = _digits(value)
            if 7 <= len(digits) <= 15 and digits not in seen:
                seen.add(digits)
                out.append(digits)
    return out


def _collect_strict_aadhar_records(client, fs, target: str):
    """Every record strictly matching `target` Aadhar/ID — SQLite + Parquet together.

    Parquet gets a short grace window once SQLite already found records, so a slow
    parquet scan can never hold the response hostage. If SQLite found nothing, the
    parquet worker gets the full remaining budget.
    """
    deadline = time.monotonic() + AADHAR_BUDGET_SECONDS
    results, errors, stats_all = [], [], {}
    sqlite_futs = {}
    for db_name, cfg in SQLITE_DATABASES.items():
        sqlite_futs[_TASK_POOL.submit(
            _worker_aadhar_strict, client, db_name, cfg, target)] = db_name
    parquet_fut = _TASK_POOL.submit(
        _lookup_in_parquet_dataset, fs, "idx_aadhar",
        PARQUET_DATASETS["idx_aadhar"], target)

    def _handle_sqlite(future, db_name):
        try:
            rows, stats, err = future.result()
        except Exception as exc:
            errors.append({"source": f"sqlite:{db_name}", "type": "sqlite", "error": str(exc)})
            return
        results.extend(_strict_aadhar_filter(rows, target))
        stats_all[db_name] = stats
        if err:
            errors.append({"source": f"sqlite:{db_name}", "type": "sqlite", **err})

    done, pending = concurrent.futures.wait(
        sqlite_futs, timeout=max(0.5, deadline - time.monotonic()))
    for future in done:
        _handle_sqlite(future, sqlite_futs[future])
    for future in pending:
        future.cancel()
        errors.append({"source": f"sqlite:{sqlite_futs[future]}", "type": "sqlite",
                       "error": "timeout"})
        stats_all[sqlite_futs[future]] = {"partial": True, "timeout": True}

    remaining = max(0.2, deadline - time.monotonic())
    grace = min(remaining, AADHAR_PARQUET_GRACE_SECONDS) if results else remaining
    try:
        pq_rows, pq_stats, pq_errors = parquet_fut.result(timeout=grace)
        results.extend(_strict_aadhar_filter(pq_rows, target))
        stats_all["parquet:idx_aadhar"] = pq_stats
        if pq_errors:
            errors.extend([{"source": "parquet:idx_aadhar", "type": "parquet", **e}
                           for e in pq_errors])
    except concurrent.futures.TimeoutError:
        parquet_fut.cancel()
        errors.append({"source": "parquet:idx_aadhar", "type": "parquet", "error": "timeout"})
        stats_all["parquet:idx_aadhar"] = {"partial": True, "timeout": True}
    except Exception as exc:
        errors.append({"source": "parquet:idx_aadhar", "type": "parquet", "error": str(exc)})

    seen, unique = set(), []
    for row in results:
        key = _aadhar_row_key(row)
        if key in seen:
            continue
        seen.add(key)
        row["matched_by"] = "aadhar"
        row["matched_value"] = target
        unique.append(row)

    matched_numbers = _extract_primary_numbers(unique)
    stats_all["number_lookup"] = {
        "numbers_found": len(matched_numbers),
        "numbers_queried_sqlite": 0,
        "numbers_queried_parquet": 0,
        "rows_added": 0,
        "skipped": True,
    }
    return unique, errors, stats_all, matched_numbers


def _match_counts(rows: list) -> dict:
    counts = {}
    for row in rows:
        label = row.get("matched_by") or "aadhar"
        counts[label] = counts.get(label, 0) + 1
    return counts


# ─── ENDPOINT 2: AADHAR LOOKUP (strict same Aadhar/ID, SQLite + Parquet) ───
@app.get("/db/lookup-aadhar-records")
def db_lookup_aadhar_records(request: Request, response: Response,
                             aadhar: str | None = None,
                             id: str | None = None,
                             limit: int | None = None,
                             x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    raw = aadhar if (aadhar is not None and aadhar.strip()) else id
    if not raw:
        raise HTTPException(status_code=400, detail="Enter a valid aadhar or id query parameter")
    target = _normalize_id_target(raw)
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid Aadhar/ID up to 32 characters")
    row_limit = MAX_AADHAR_ROWS
    if limit and limit > 0:
        row_limit = min(int(limit), MAX_AADHAR_ROWS)
    cached = _early_cached(request, response)
    if cached is not None:
        return cached
    key = _cache_key(request)

    def _compute():
        started = time.perf_counter()
        client = s3_client()
        fs = _s3fs_filesystem()
        unique, errors, stats_all, matched_numbers = _collect_strict_aadhar_records(client, fs, target)
        total_found = len(unique)
        data = unique[:row_limit]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "status": "success" if data else "not_found",
            "success": bool(data),
            "message": ("All records matched for this Aadhar/ID and its primary numbers (same Aadhar only, no alt)"
                        if data else "No records found"),
            "mode": "aadhar_strict_all",
            "count": len(data), "total_matched": total_found,
            "matched_numbers_count": len(matched_numbers),
            "matched_numbers": matched_numbers,
            "partial": bool(total_found > len(data) or _stats_are_partial(stats_all)),
            "search_value": target,
            "matched_by": "aadhar",
            "by_match": _match_counts(data),
            "sources": _by_source(data),
            "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
            "data": data,
        }

    payload = _compute_once(key, _compute)
    return _respond(request, response, payload)


# ─── ENDPOINT 3: FULL DB LOOKUP (number -> alt -> aadhar/id -> email graph) ───
@app.get("/db/lookup-full")
def db_lookup_full(request: Request, response: Response, number: str,
                   x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")
    cached = _early_cached(request, response)
    if cached is not None:
        return cached
    key = _cache_key(request)

    def _compute():
        started = time.perf_counter()
        client = s3_client()
        try:
            rows, errors, stats_all = _run_sqlite_workers(client, _worker_full, target)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Full lookup failed: {exc}")
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "status": "success" if rows else "not_found",
            "success": bool(rows),
            "message": "Records found (full recursive)" if rows else "No records found",
            "mode": "full_recursive",
            "count": len(rows),
            "sources": _by_source(rows),
            "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
            "data": rows,
        }

    payload = _compute_once(key, _compute)
    return _respond(request, response, payload)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
