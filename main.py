# language: Python, file: main.py, runtime: Python 3.10+
# deps: fastapi uvicorn boto3 s3fs pyarrow
# run: uvicorn main:app --host 0.0.0.0 --port 8000

import os
import re
import logging
import time
import threading
import struct
import asyncio
import concurrent.futures
from collections import OrderedDict
from datetime import datetime, timezone

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, Header, HTTPException

logger = logging.getLogger("allindiadb.aadhar")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="AllIndiaDB Aadhar/ID API",
    description="Fast Aadhar/ID lookup — SQLite + Parquet, all matching rows, all parts, no alt chain.",
    version="6.1.0",
)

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

ID_FIELD_NAMES = (
    "aadhar", "aadhaar", "aadhar_number", "aadhaar_number",
    "uid", "uidai", "id", "id_number", "aadhar_no", "aadhaar_no",
)
ID_COLUMN_CANDIDATES = {f.lower() for f in ID_FIELD_NAMES}
EXCLUDE_FIELDS = {"alternate", "alt_number", "alternate_number", "alt_mobile", "alt", "alt_data"}

LOOKUP_WORKERS = 32
PAGE_CACHE_TTL = 600
PAGE_CACHE_LIMIT = 4096
DB_CONTEXT_CACHE_TTL = 600
PARQUET_FOOTER_CACHE_TTL = 600
PARQUET_FOOTER_CACHE_LIMIT = 128
INDEX_MAX_PAGES = 256
TABLE_MAX_PAGES = 64
MAX_MATCHES = int(os.getenv("MAX_MATCHES", "2000"))


def require_api_key(value: str | None):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured")
    if not value or value != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ─── SHARED S3 CLIENT ───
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
                    connect_timeout=5,
                    read_timeout=30,
                    retries={"max_attempts": 2, "mode": "standard"},
                    max_pool_connections=LOOKUP_WORKERS * 8,
                ),
            )
    return _S3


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


# ─── SQLITE CORE ───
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


_REMOTE_PAGE_CACHE = OrderedDict()
_REMOTE_PAGE_CACHE_LOCK = threading.Lock()


def _remote_sqlite_page(client, object_key: str, page_number: int, stats: dict | None = None) -> bytes:
    if page_number < 1:
        raise ValueError("Invalid SQLite page number")
    cache_key = (object_key, page_number)
    now = time.monotonic()
    with _REMOTE_PAGE_CACHE_LOCK:
        cached = _REMOTE_PAGE_CACHE.get(cache_key)
        if cached and now - cached[0] < PAGE_CACHE_TTL:
            _REMOTE_PAGE_CACHE.move_to_end(cache_key)
            if stats is not None:
                stats["cache_hits"] = stats.get("cache_hits", 0) + 1
            return cached[1]
        if cached:
            _REMOTE_PAGE_CACHE.pop(cache_key, None)
    data = _read_remote_range(client, object_key, (page_number - 1) * 4096, 4096)
    with _REMOTE_PAGE_CACHE_LOCK:
        _REMOTE_PAGE_CACHE[cache_key] = (now, data)
        _REMOTE_PAGE_CACHE.move_to_end(cache_key)
        while len(_REMOTE_PAGE_CACHE) > PAGE_CACHE_LIMIT:
            _REMOTE_PAGE_CACHE.popitem(last=False)
    if stats is not None:
        stats["remote_page_reads"] = stats.get("remote_page_reads", 0) + 1
    return data


def _prefetch_pages(client, object_key: str, page_numbers: list[int], stats: dict | None = None):
    need = []
    now = time.monotonic()
    with _REMOTE_PAGE_CACHE_LOCK:
        for p in page_numbers:
            if p < 1:
                continue
            key = (object_key, p)
            cached = _REMOTE_PAGE_CACHE.get(key)
            if not cached or now - cached[0] >= PAGE_CACHE_TTL:
                need.append(p)
    if not need:
        return
    need = list(dict.fromkeys(need))

    def _fetch(p):
        try:
            return p, _read_remote_range(client, object_key, (p - 1) * 4096, 4096)
        except Exception:
            return p, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, len(need))) as ex:
        for p, data in ex.map(_fetch, need):
            if data is None:
                continue
            with _REMOTE_PAGE_CACHE_LOCK:
                _REMOTE_PAGE_CACHE[(object_key, p)] = (time.monotonic(), data)
                _REMOTE_PAGE_CACHE.move_to_end((object_key, p))
                while len(_REMOTE_PAGE_CACHE) > PAGE_CACHE_LIMIT:
                    _REMOTE_PAGE_CACHE.popitem(last=False)
            if stats is not None:
                stats["remote_page_reads"] = stats.get("remote_page_reads", 0) + 1


def _remote_schema_objects(client, object_key: str):
    page = _remote_sqlite_page(client, object_key, 1)
    if len(page) != 4096 or not page.startswith(b"SQLite format 3\x00") or page[100] != 0x0D:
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
    """Compare index key with target — string/number dono handle."""
    if isinstance(value, str):
        return (value > target) - (value < target)
    if isinstance(value, int):
        if target.isdigit():
            n = int(target)
            return (value > n) - (value < n)
        # target non-digit, int key — string compare
        s = str(value)
        return (s > target) - (s < target)
    if isinstance(value, float):
        try:
            return (value > float(target)) - (value < float(target))
        except Exception:
            return 1
    # unknown type — string fallback
    s = str(value)
    return (s > target) - (s < target)


def _remote_find_index_entry_rowids(client, object_key: str, root_page: int, target: str,
                                    max_pages: int = INDEX_MAX_PAGES, stats: dict | None = None):
    """Index B-tree walk — rowid last column me, key pehle column me."""
    results = []
    pages_walked = 0
    visited = set()
    stack = [(root_page, None, None)]

    while stack and pages_walked < max_pages:
        batch = []
        while stack and len(batch) < LOOKUP_WORKERS and pages_walked + len(batch) < max_pages:
            item = stack.pop()
            if item[0] not in visited:
                batch.append(item)
        if not batch:
            break
        _prefetch_pages(client, object_key, [b[0] for b in batch], stats)

        for page_number, lo, hi in batch:
            if page_number in visited:
                continue
            visited.add(page_number)
            pages_walked += 1
            try:
                page = _remote_sqlite_page(client, object_key, page_number, stats)
            except Exception:
                continue
            page_type = page[0]
            if page_type == 0x0A:
                count = int.from_bytes(page[3:5], "big")
                for i in range(count):
                    offset = int.from_bytes(page[8 + 2 * i:10 + 2 * i], "big")
                    payload_size, pos = _sqlite_varint(page, offset)
                    if payload_size > 4096 or pos + payload_size > 4096:
                        continue
                    values = _sqlite_record(page[pos:pos + payload_size])
                    if not values:
                        continue
                    key = values[0]
                    if lo is not None and _remote_key_compare(key, lo) <= 0:
                        continue
                    if hi is not None and _remote_key_compare(key, hi) > 0:
                        continue
                    if _remote_key_compare(key, target) == 0:
                        # index entry: [key..., rowid] — last value rowid
                        for v in reversed(values):
                            if isinstance(v, int):
                                results.append(v)
                                break
                continue
            if page_type != 0x02:
                continue
            count = int.from_bytes(page[3:5], "big")
            right_child = int.from_bytes(page[8:12], "big")
            children = []
            for i in range(count):
                offset = int.from_bytes(page[12 + 2 * i:14 + 2 * i], "big")
                child = int.from_bytes(page[offset:offset + 4], "big")
                payload_size, pos = _sqlite_varint(page, offset + 4)
                sep_key = None
                if payload_size <= 4096 and pos + payload_size <= 4096:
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
                                  max_pages: int = TABLE_MAX_PAGES, stats: dict | None = None):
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


def _remote_table_lookup_rowids_batch(client, object_key: str, root_page: int,
                                      rowids: list[int], max_pages: int = TABLE_MAX_PAGES,
                                      stats: dict | None = None):
    if not rowids:
        return {}
    targets = list(dict.fromkeys(rowids))

    def _one(rid):
        try:
            return rid, _remote_table_lookup_by_rowid(client, object_key, root_page, rid, max_pages, stats)
        except Exception:
            return rid, None

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, len(targets))) as ex:
        for rid, rec in ex.map(_one, targets):
            if rec is not None:
                out[rid] = rec
    return out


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


def _strip_excluded(row: dict) -> dict:
    if not isinstance(row, dict):
        return row
    out = {}
    excluded = {f.lower() for f in EXCLUDE_FIELDS}
    for k, v in row.items():
        if k.lower() in excluded:
            continue
        out[k] = v
    return out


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


# ─── DB CONTEXT CACHE ───
_DB_CONTEXT_CACHE = {}
_DB_CONTEXT_LOCK = threading.Lock()


def _db_context_cached(client, db_name: str, db_config: dict):
    cache_key = (db_name, db_config["object_key"])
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
    objects = _remote_schema_objects(client, object_key)
    table_name = db_config["table"]
    table_obj = next((o for o in objects if o["type"] == "table" and o["name"] == table_name), None)
    if not table_obj:
        table_obj = next((o for o in objects if o["type"] == "table"), None)
    if not table_obj or not isinstance(table_obj.get("root_page"), int) or table_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: table '{table_name}' not found")
    actual_table = table_obj["name"]
    column_names = _parse_column_names(table_obj.get("sql") or "")
    id_indexes = []
    for c in column_names:
        if c.lower() in ID_COLUMN_CANDIDATES:
            idx = _find_index_for_column(objects, actual_table, c)
            if idx and isinstance(idx.get("root_page"), int) and idx["root_page"] >= 2:
                id_indexes.append((c, int(idx["root_page"])))
    if not id_indexes:
        for obj in objects:
            if obj["type"] == "index" and obj.get("table_name") == actual_table:
                if isinstance(obj.get("root_page"), int) and obj["root_page"] >= 2:
                    id_indexes.append((obj.get("name", "idx"), int(obj["root_page"])))
    # table columns me id column ka type bhi note karo
    id_column_types = {}
    table_sql = table_obj.get("sql") or ""
    for c in column_names:
        if c.lower() in ID_COLUMN_CANDIDATES:
            m = re.search(r'\b' + re.escape(c) + r'\b\s+([A-Za-z]+)', table_sql, flags=re.IGNORECASE)
            if m:
                id_column_types[c] = m.group(1).upper()
    return {
        "object_key": object_key, "objects": objects,
        "table_obj": table_obj,
        "table_name": actual_table,
        "table_root": int(table_obj["root_page"]),
        "column_names": column_names,
        "id_indexes": id_indexes,
        "id_column_types": id_column_types,
        "db_name": db_name,
    }


def _lookup_by_id_in_db_ctx(client, ctx: dict, target: str, stats: dict):
    object_key = ctx["object_key"]
    table_root = ctx["table_root"]
    column_names = ctx["column_names"]
    table_obj = ctx["table_obj"]
    source_meta = {"source_db": ctx["db_name"], "source_type": "sqlite"}
    rows = []
    rowid_set = set()
    idx_stats = []

    def _walk_idx(idx_root):
        try:
            rids, walked = _remote_find_index_entry_rowids(client, object_key, idx_root, target, stats=stats)
            return rids, walked
        except Exception as e:
            logger.debug(f"index walk failed {object_key} root={idx_root}: {e}")
            return [], 0

    if ctx["id_indexes"]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ctx["id_indexes"])) as ex:
            for (col, _), (rids, walked) in zip(ctx["id_indexes"], ex.map(lambda t: _walk_idx(t[1]), ctx["id_indexes"])):
                rowid_set.update(rids)
                idx_stats.append({"index": col, "rowids": len(rids), "pages": walked})

    # primary key fallback
    table_sql = (table_obj.get("sql") or "").lower()
    for c in column_names:
        if c.lower() in ID_COLUMN_CANDIDATES and re.search(
                r'\b' + re.escape(c.lower()) + r'\b\s+integer\s+primary\s+key', table_sql) and target.isdigit():
            rowid_set.add(int(target))

    stats["index_stats"] = idx_stats
    stats["rowids_found"] = len(rowid_set)
    if not rowid_set:
        return rows

    rowids = list(rowid_set)[:MAX_MATCHES]
    _prefetch_pages(client, object_key, [table_root], stats)
    recs = _remote_table_lookup_rowids_batch(client, object_key, table_root, rowids, stats=stats)
    stats["rows_fetched"] = len(recs)
    for rid, record in recs.items():
        row = {name: (record[i] if i < len(record) else None)
               for i, name in enumerate(column_names)} if column_names else {}
        row["formatted_address"] = _fmt_address(row.get("address"))
        row.update(source_meta)
        rows.append(_strip_excluded(row))
    return rows


def _worker_id(client, db_name, cfg, target):
    ctx = _db_context_cached(client, db_name, cfg)
    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": db_name, "mode": "id"}
    rows = _lookup_by_id_in_db_ctx(client, ctx, target, stats)
    return rows, stats, None


def _run_sqlite_workers(client, worker_fn, target):
    results, errors, stats_all = [], [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES)) as pool:
        futs = {}
        for name, cfg in SQLITE_DATABASES.items():
            futs[pool.submit(worker_fn, client, name, cfg, target)] = name
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            try:
                rows, stats, err = fut.result()
                if err:
                    errors.append(err)
                else:
                    results.extend(rows)
                    stats_all[name] = stats
            except Exception as exc:
                errors.append({"source": name, "type": "sqlite", "error": str(exc)})
    return results, errors, stats_all


# ─── PARQUET ───
_S3FS_INSTANCE = None
_S3FS_LOCK = threading.Lock()
_PARQUET_FOOTER_CACHE = OrderedDict()
_PARQUET_FOOTER_CACHE_LOCK = threading.Lock()


def _s3fs_filesystem():
    global _S3FS_INSTANCE
    if _S3FS_INSTANCE is not None:
        return _S3FS_INSTANCE
    with _S3FS_LOCK:
        if _S3FS_INSTANCE is None:
            import s3fs
            # NOTE: config sirf config_kwargs me, client_kwargs me nahi —
            # warna aiobotocore "multiple values for keyword argument 'config'" deta hai
            _S3FS_INSTANCE = s3fs.S3FileSystem(
                key=ACCESS_KEY,
                secret=SECRET_KEY,
                client_kwargs={"endpoint_url": ENDPOINT_URL, "region_name": "us-east-1"},
                config_kwargs={
                    "s3": {"addressing_style": "path"},
                    "retries": {"max_attempts": 2, "mode": "standard"},
                    "max_pool_connections": LOOKUP_WORKERS * 8,
                },
            )
    return _S3FS_INSTANCE


def _cached_parquet_schema(fs, object_key: str):
    now = time.monotonic()
    with _PARQUET_FOOTER_CACHE_LOCK:
        cached = _PARQUET_FOOTER_CACHE.get(object_key)
        if cached and now - cached[0] < PARQUET_FOOTER_CACHE_TTL:
            _PARQUET_FOOTER_CACHE.move_to_end(object_key)
            return cached[1]
    import pyarrow.parquet as pq
    path = f"{BUCKET_NAME}/{object_key}"
    with fs.open(path, "rb") as f:
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        names = [field.name for field in schema]
        meta = (names, schema)
    with _PARQUET_FOOTER_CACHE_LOCK:
        _PARQUET_FOOTER_CACHE[object_key] = (now, meta)
        _PARQUET_FOOTER_CACHE.move_to_end(object_key)
        while len(_PARQUET_FOOTER_CACHE) > PARQUET_FOOTER_CACHE_LIMIT:
            _PARQUET_FOOTER_CACHE.popitem(last=False)
    return meta


def _search_parquet_file_fast(fs, object_key: str, target: str, search_columns: list[str]):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    import pyarrow as pa

    names, schema = _cached_parquet_schema(fs, object_key)
    schema_names_lower = {c.lower(): c for c in names}
    matched = [schema_names_lower[sc.lower()] for sc in search_columns if sc.lower() in schema_names_lower]
    if not matched:
        matched = [c for c in names
                   if pa.types.is_string(schema.field(c).type)
                   or pa.types.is_large_string(schema.field(c).type)]
    if not matched:
        return []
    path = f"{BUCKET_NAME}/{object_key}"

    with fs.open(path, "rb") as f:
        pf = pq.ParquetFile(f)
        # pushdown with proper type cast
        try:
            filters = []
            for col in matched:
                t = schema.field(col).type
                if pa.types.is_integer(t):
                    if not target.isdigit():
                        continue
                    filters.append((col, "==", int(target)))
                elif pa.types.is_floating(t):
                    try:
                        filters.append((col, "==", float(target)))
                    except Exception:
                        pass
                else:
                    filters.append((col, "==", target))
            if filters:
                table = pf.read(filters=filters)
                if table.num_rows > 0:
                    return [_strip_excluded(r) for r in table.to_pylist()]
        except Exception as e:
            logger.debug(f"parquet pushdown failed {object_key}: {e}")
        # fallback: full read + mask
        try:
            table = pf.read()
            mask = None
            for col in matched:
                try:
                    cond = pc.equal(pc.cast(table.column(col), "string"), target)
                    mask = cond if mask is None else pc.or_(mask, cond)
                except Exception:
                    continue
            if mask is None:
                return []
            table = table.filter(mask)
            if table.num_rows == 0:
                return []
            return [_strip_excluded(r) for r in table.to_pylist()]
        except Exception as e:
            logger.debug(f"parquet fallback failed {object_key}: {e}")
            return []


def _lookup_in_parquet_dataset(fs, dataset_name: str, dataset_config: dict, target: str):
    keys = dataset_config["keys"]
    stats = {"files_read": 0, "rows_matched": 0, "dataset": dataset_name,
             "files_total": len(keys), "per_file": {}}
    rows = []
    errors = []

    def _one(key):
        try:
            matched = _search_parquet_file_fast(fs, key, target, dataset_config["search_columns"])
            return key, matched, None
        except Exception as exc:
            return key, [], {"file": key, "error": str(exc)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, max(1, len(keys)))) as ex:
        futs = {ex.submit(_one, k): k for k in keys}
        for fut in concurrent.futures.as_completed(futs):
            key, matched, err = fut.result()
            if err:
                errors.append(err)
                stats["per_file"][key] = {"error": err["error"], "rows": 0}
                continue
            stats["files_read"] += 1
            stats["per_file"][key] = {"rows": len(matched)}
            for r in matched:
                r["source_file"] = key
                r["source_dataset"] = dataset_name
                r["source_type"] = "parquet"
                rows.append(r)
            stats["rows_matched"] += len(matched)
    return rows, stats, errors


# ─── STRICT AADHAR FILTER ───
def _strict_aadhar_filter(rows: list, target: str) -> list:
    out = []
    target_digits = re.sub(r"\D", "", target)
    if not target_digits:
        return out
    for r in rows:
        matched = False
        for field in ID_FIELD_NAMES:
            v = r.get(field)
            if v is None:
                continue
            v_digits = re.sub(r"\D", "", str(v))
            if v_digits and v_digits == target_digits:
                matched = True
                break
        if matched:
            out.append(_strip_excluded(r))
    return out


# ─── ROUTES ───
@app.get("/")
def home():
    return {
        "name": "AllIndiaDB Aadhar/ID API",
        "version": "6.1.0",
        "bucket": BUCKET_NAME,
        "endpoints": {
            "health": "/health",
            "status": "/db/status",
            "lookup_id": "/db/lookup-id?id=123456789012  (all matching rows, all parts)",
            "lookup_aadhar": "/db/lookup-aadhar-records?aadhar=123456789012  (strict aadhar, all parts)",
        },
        "auth": "X-API-Key header required",
    }


@app.get("/health")
def health():
    return {
        "status": "ok", "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "parquet_datasets": list(PARQUET_DATASETS.keys()),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/db/status")
def db_status(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        data = read_object_metadata()
        return {"connected": data["connected"], "object_found": data["object_found"],
                "bucket": data["bucket"], "object": data["object"], "size_bytes": data["size_bytes"]}
    except ClientError as exc:
        return {"connected": True, "object_found": False,
                "provider_code": str(exc.response.get("Error", {}).get("Code", "Unknown"))}
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Could not reach bucket")


async def _run_lookup(target: str, strict: bool):
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}

        sql_rows, sql_errors, sql_stats = _run_sqlite_workers(client, _worker_id, target)
        if strict:
            sql_rows = _strict_aadhar_filter(sql_rows, target)
        results.extend(sql_rows)
        errors.extend(sql_errors)
        stats_all.update(sql_stats)

        def _parquet_worker(ds_name, ds_cfg):
            try:
                rows, stats, errs = _lookup_in_parquet_dataset(fs, ds_name, ds_cfg, target)
                if strict:
                    rows = _strict_aadhar_filter(rows, target)
                return rows, stats, errs
            except Exception as exc:
                return [], {}, [{"error": str(exc)}]

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(PARQUET_DATASETS))) as pool:
            futs = {pool.submit(_parquet_worker, name, cfg): name for name, cfg in PARQUET_DATASETS.items()}
            for fut in concurrent.futures.as_completed(futs):
                ds_name = futs[fut]
                try:
                    rows, stats, errs = fut.result()
                    results.extend(rows)
                    stats_all[f"parquet:{ds_name}"] = stats
                    if errs:
                        errors.extend([{"source": f"parquet:{ds_name}", "type": "parquet", **e} for e in errs])
                except Exception as exc:
                    errors.append({"source": f"parquet:{ds_name}", "type": "parquet", "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": ("Records matched strictly" if strict else "Records found") if rows else "No records found",
        "mode": "aadhar_strict" if strict else "id_unified",
        "count": len(rows), "search_value": target,
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


@app.get("/db/lookup-id")
async def db_lookup_id(id: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = re.sub(r"\s+", "", id.strip())
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid ID up to 32 characters")
    return await _run_lookup(target, strict=False)


@app.get("/db/lookup-aadhar-records")
async def db_lookup_aadhar_records(aadhar: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = re.sub(r"\s+", "", aadhar.strip())
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid Aadhar/ID up to 32 characters")
    return await _run_lookup(target, strict=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), workers=1)