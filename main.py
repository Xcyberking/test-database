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
from fastapi.responses import HTMLResponse

logger = logging.getLogger("allindiadb.lookup")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="AllIndiaDB Bucket API",
    description="Private, read-only multi-source lookup API (SQLite + Parquet) — all endpoints preserved, strict aadhar, fast.",
    version="3.7.0",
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

PARQUET_DATASETS = {
    "idx_aadhar": {
        "keys": [
            "idx_aadhar.3.parquet", "idx_aadhar.4.parquet",
            "idx_aadhar.5.parquet", "idx_aadhar.6.parquet",
        ],
        "search_columns": ["aadhar", "aadhaar", "aadhar_number", "aadhaar_number", "uid", "uidai", "id"],
    },
    "idx_phone": {
        "keys": [
            "idx_phone.0.parquet", "idx_phone.1.parquet",
            "idx_phone.2.parquet", "idx_phone.3.parquet",
            "idx_phone.4.parquet", "idx_phone.5.parquet",
            "idx_phone.6.parquet",
        ],
        "search_columns": ["phone", "mobile", "mobile_number", "phone_number", "number", "contact", "id"],
    },
    "userdata_email": {
        "keys": ["userdata.email.parquet"],
        "search_columns": ["email", "email_address", "mail", "email_id", "id"],
    },
}

OBJECT_KEY = os.getenv("HF_OBJECT_KEY", SQLITE_DATABASES["users_data.db"]["object_key"])

ALT_FIELD_NAMES = ("alternate", "alt_number", "alternate_number", "alt_mobile", "alt")
ID_FIELD_NAMES = ("id", "aadhar", "aadhaar", "id_number", "aadhar_number", "aadhaar_number", "uid", "uidai", "uid_number")
ID_COLUMN_CANDIDATES = {"id", "aadhar", "aadhaar", "id_number", "aadhar_number", "aadhaar_number", "uid", "uidai"}
PHONE_FIELD_NAMES = ("mobile", "mobile_number", "phone", "phone_number", "number", "contact", "test_number")

MAX_RESOLVE_DEPTH = 3
MAX_ROWS_PER_LOOKUP = 200
LOOKUP_WORKERS = 16
PAGE_CACHE_TTL = 300
PAGE_CACHE_LIMIT = 2048
DB_CONTEXT_CACHE_TTL = 300
PARQUET_FOOTER_CACHE_TTL = 300
PARQUET_FOOTER_CACHE_LIMIT = 128


def require_api_key(value: str | None):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured")
    if not value or value != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def s3_client():
    if not ACCESS_KEY or not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Storage credentials are not configured")
    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        config=Config(
            region_name="us-east-1",
            s3={"addressing_style": "path"},
            connect_timeout=8,
            read_timeout=60,
            retries={"max_attempts": 2, "mode": "standard"},
            max_pool_connections=LOOKUP_WORKERS * 2,
        ),
    )


def read_object_metadata(object_key: str | None = None):
    key = object_key or OBJECT_KEY
    started = time.perf_counter()
    response = s3_client().head_object(Bucket=BUCKET_NAME, Key=key)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    size = response.get("ContentLength")
    modified = response.get("LastModified")
    return {
        "connected": True, "object_found": True,
        "bucket": BUCKET_NAME, "object": key,
        "size_bytes": size,
        "size_gb_decimal": round(size / 1_000_000_000, 3) if size is not None else None,
        "size_gib": round(size / (1024 ** 3), 3) if size is not None else None,
        "last_modified": modified.isoformat() if modified else None,
        "content_type": response.get("ContentType"),
        "etag": response.get("ETag"),
        "request_latency_ms": latency_ms,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "read_only": True, "content_downloaded": False,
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


def _extract_id_value(row: dict) -> tuple[str | None, str | None]:
    for field in ID_FIELD_NAMES:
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
            if len(digits) >= 6:
                return field, s
    return None, None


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
                          source_meta: dict):
    rowids, _ = _remote_find_index_entry_rowids(client, object_key, index_root, target, stats=stats)
    rows = []
    if not rowids:
        return rows
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, max(1, len(rowids)))) as ex:
        futs = {ex.submit(_remote_table_lookup_by_rowid, client, object_key, table_root, rid, 64, stats): rid for rid in rowids}
        for fut in concurrent.futures.as_completed(futs):
            try:
                record = fut.result()
            except Exception:
                continue
            if record is None:
                continue
            row = {name: (record[i] if i < len(record) else None)
                   for i, name in enumerate(column_names)} if column_names else {}
            row["formatted_address"] = _fmt_address(row.get("address"))
            row.update(source_meta)
            rows.append(row)
    return rows


def _lookup_by_id_in_db_ctx(client, ctx: dict, target: str, stats: dict):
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
            extra = _lookup_rows_by_index(client, object_key, int(idx["root_page"]), table_root,
                                          column_names, target, stats, source_meta)
            rows.extend(extra)
        else:
            table_sql = (table_obj.get("sql") or "").lower()
            if re.search(r'\b' + re.escape(id_col.lower()) + r'\b\s+integer\s+primary\s+key', table_sql) and target.isdigit():
                rec = _remote_table_lookup_by_rowid(client, object_key, table_root, int(target), stats=stats)
                if rec is not None:
                    r = {n: (rec[i] if i < len(rec) else None) for i, n in enumerate(column_names)}
                    r["formatted_address"] = _fmt_address(r.get("address"))
                    r.update(source_meta)
                    rows.append(r)
    return rows


def _primary_lookup_in_ctx(client, ctx: dict, target: str, stats: dict):
    if ctx["index_root"] is None:
        return []
    return _lookup_rows_by_index(
        client, ctx["object_key"], ctx["index_root"], ctx["table_root"],
        ctx["column_names"], target, stats,
        {"source_db": ctx["db_name"], "source_type": "sqlite"},
    )


def _alt_chain_in_ctx(client, ctx: dict, target: str, stats: dict,
                      depth: int = 0, visited: set | None = None):
    if visited is None:
        visited = set()
    visit_key = f"num:{ctx['db_name']}:{target}"
    if visit_key in visited or depth > MAX_RESOLVE_DEPTH:
        return []
    visited.add(visit_key)
    rows = _primary_lookup_in_ctx(client, ctx, target, stats)
    if ctx["index_root"] is not None and ctx["alt_indexes"]:
        for _col, obj in ctx["alt_indexes"]:
            try:
                extra = _lookup_rows_by_index(
                    client, ctx["object_key"], int(obj["root_page"]), ctx["table_root"],
                    ctx["column_names"], target, stats,
                    {"source_db": ctx["db_name"], "source_type": "sqlite"},
                )
                rows.extend(extra)
            except Exception:
                continue
    if rows:
        seen = set()
        uniq = []
        for r in rows:
            k = (r.get("mobile"), r.get("id"), r.get("aadhar"))
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        rows = uniq
    if len(rows) > MAX_ROWS_PER_LOOKUP:
        rows = rows[:MAX_ROWS_PER_LOOKUP]
    if rows:
        alt_targets = []
        for row in rows:
            alt = _extract_alternate_number(row)
            if alt and alt != target:
                alt_targets.append((row, alt))
        if alt_targets:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(LOOKUP_WORKERS, len(alt_targets))) as ex:
                futs = {}
                for row, alt in alt_targets:
                    futs[ex.submit(_alt_chain_in_ctx, client, ctx, alt, stats, depth + 1, visited)] = (row, alt)
                for fut in concurrent.futures.as_completed(futs):
                    row, alt = futs[fut]
                    try:
                        row["alt_number"] = alt
                        row["alt_data"] = fut.result()
                    except Exception:
                        row["alt_number"] = alt
                        row["alt_data"] = []
    return rows


def _full_resolve_in_ctx(client, ctx: dict, target: str, stats: dict,
                         depth: int = 0, visited: set | None = None):
    if visited is None:
        visited = set()
    visit_key = f"num:{ctx['db_name']}:{target}"
    if visit_key in visited or depth > MAX_RESOLVE_DEPTH:
        return []
    visited.add(visit_key)
    rows = _primary_lookup_in_ctx(client, ctx, target, stats)
    if ctx["index_root"] is not None and ctx["alt_indexes"]:
        for _col, obj in ctx["alt_indexes"]:
            try:
                extra = _lookup_rows_by_index(
                    client, ctx["object_key"], int(obj["root_page"]), ctx["table_root"],
                    ctx["column_names"], target, stats,
                    {"source_db": ctx["db_name"], "source_type": "sqlite"},
                )
                rows.extend(extra)
            except Exception:
                continue
    if len(rows) > MAX_ROWS_PER_LOOKUP:
        rows = rows[:MAX_ROWS_PER_LOOKUP]
    for row in rows:
        alt = _extract_alternate_number(row)
        if alt and alt != target:
            row["alt_number"] = alt
            row["alt_data"] = _full_resolve_in_ctx(client, ctx, alt, stats, depth + 1, visited)
        id_field, id_val = _extract_id_value(row)
        if id_field and id_val:
            id_key = f"id:{ctx['db_name']}:{id_val}"
            if id_key not in visited:
                visited.add(id_key)
                id_rows = _lookup_by_id_in_db_ctx(client, ctx, id_val, stats)
                for ir in id_rows:
                    alt2 = _extract_alternate_number(ir)
                    if alt2 and alt2 != str(ir.get("mobile") or ""):
                        ir["alt_number"] = alt2
                        ir["alt_data"] = _full_resolve_in_ctx(client, ctx, alt2, stats, depth + 2, visited)
                row["id_field"] = id_field
                row["id_number"] = id_val
                row["id_data"] = id_rows
    return rows


# ─── PARQUET (WITH FOOTER CACHE) ───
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
            _S3FS_INSTANCE = s3fs.S3FileSystem(
                key=ACCESS_KEY,
                secret=SECRET_KEY,
                client_kwargs={"endpoint_url": ENDPOINT_URL, "region_name": "us-east-1",
                               "config": {"max_pool_connections": LOOKUP_WORKERS * 2}},
                config_kwargs={"s3": {"addressing_style": "path"}, "retries": {"max_attempts": 2}},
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
        filters = [(col, "==", target) for col in matched]
        try:
            table = pf.read(filters=filters)
        except Exception:
            table = pf.read(columns=matched)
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
        return table.to_pylist()


def _lookup_in_parquet_dataset(fs, dataset_name: str, dataset_config: dict, target: str):
    keys = dataset_config["keys"]
    stats = {"files_read": 0, "rows_matched": 0, "dataset": dataset_name, "files_total": len(keys)}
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
                logger.warning(f"parquet {key} failed: {err['error']}")
                continue
            stats["files_read"] += 1
            for r in matched:
                r["source_file"] = key
                r["source_dataset"] = dataset_name
                r["source_type"] = "parquet"
            rows.extend(matched)
            stats["rows_matched"] += len(matched)
    return rows, stats, errors


def _parquet_file_info(fs, object_key: str, client=None):
    import pyarrow.parquet as pq
    path = f"{BUCKET_NAME}/{object_key}"
    with fs.open(path, "rb") as f:
        pf = pq.ParquetFile(f)
        schema = [{"name": field.name, "type": str(field.type)} for field in pf.schema_arrow]
        info = {"key": object_key, "num_rows": pf.metadata.num_rows,
                "num_row_groups": pf.metadata.num_row_groups, "columns": schema}
    if client is not None:
        try:
            head = client.head_object(Bucket=BUCKET_NAME, Key=object_key)
            info["size_bytes"] = head.get("ContentLength")
            if head.get("LastModified"):
                info["last_modified"] = head["LastModified"].isoformat()
        except Exception:
            pass
    return info


# ─── STRICT AADHAR FILTER ───
def _strict_aadhar_filter(rows: list, target: str) -> list:
    """Keep only rows where the aadhar/id field EXACTLY matches target."""
    out = []
    target_digits = re.sub(r"\D", "", target)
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
            out.append(r)
    return out


# ─── UNIFIED SQLITE LOOKUP (primary + alternate) ───
def _unified_sqlite_lookup(client, target: str):
    results, errors, stats_all = [], [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES)) as pool:
        futs = {}
        for name, cfg in SQLITE_DATABASES.items():
            try:
                ctx = _db_context_cached(client, name, cfg)
                stats = {"remote_page_reads": 0, "cache_hits": 0, "db": name}
                futs[pool.submit(_alt_chain_in_ctx, client, ctx, target, stats)] = (name, stats)
            except Exception as exc:
                errors.append({"source": name, "type": "sqlite", "error": str(exc)})
        for fut in concurrent.futures.as_completed(futs):
            name, stats = futs[fut]
            try:
                rows = fut.result()
                results.extend(rows)
                stats_all[name] = stats
            except Exception as exc:
                errors.append({"source": name, "type": "sqlite", "error": str(exc)})
    return results, errors, stats_all


# ─── ROUTES ───
@app.get("/")
def home():
    return {
        "name": "AllIndiaDB Bucket API",
        "version": "3.7.0",
        "mode": "multi-source lookup — all endpoints preserved, strict aadhar, fast",
        "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "parquet_datasets": {k: v["keys"] for k, v in PARQUET_DATASETS.items()},
        "endpoints": {
            "dashboard": "/dashboard", "docs": "/docs", "health": "/health",
            "lookup": "/db/lookup?number=9876543210  (UNIFIED — primary + alternate chain)",
            "lookup_alt": "/db/lookup-alt?number=9876543210  (alternate chain only)",
            "lookup_alt_only": "/db/lookup-alt-only?number=9876543211  (alternate column only)",
            "lookup_id": "/db/lookup-id?id=123456789012  (SQLite + Parquet id/aadhar)",
            "lookup_aadhar_records": "/db/lookup-aadhar-records?aadhar=123456789012  (STRICT aadhar — full records)",
            "lookup_full": "/db/lookup-full?number=9876543210  (full recursive)",
            "lookup_email": "/db/lookup-email?email=x@y.com  (Parquet email)",
            "lookup_all": "/db/lookup-all?value=X  (EVERYTHING)",
            "parquet_list": "/db/parquet/list",
        },
        "auth": "All /db/* require X-API-Key header",
    }


@app.get("/health")
def health():
    return {
        "status": "ok", "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "parquet_datasets": list(PARQUET_DATASETS.keys()),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


# ─── DEMO ───
import sqlite3
DEMO_DB = sqlite3.connect(":memory:", check_same_thread=False)
DEMO_DB.row_factory = sqlite3.Row
DEMO_DB.execute("""
    CREATE TABLE demo_records (
        test_number TEXT PRIMARY KEY, name TEXT NOT NULL,
        father_name TEXT NOT NULL, address TEXT NOT NULL,
        alternate TEXT NOT NULL, aadhar TEXT, record_type TEXT NOT NULL
    )
""")
DEMO_DB.executemany(
    "INSERT INTO demo_records VALUES (?, ?, ?, ?, ?, ?, ?)",
    [
        ("9000000001", "Aarav Demo", "Rohan Demo", "Sample Street, Demo Nagar", "9000000002", "123456789012", "Fictional Test Record"),
        ("9000000002", "Kabir Example", "Dev Example", "Demo Colony, Sample City", "9000000003", "123456789012", "Fictional Test Record"),
        ("9000000003", "Ishita Sample", "Karan Sample", "Example Road, Testpur", "Not Available", "123456789099", "Fictional Test Record"),
    ],
)
DEMO_DB.commit()


@app.get("/demo/lookup")
def demo_lookup(number: str):
    cleaned = number.strip()
    if not cleaned or len(cleaned) > 32:
        raise HTTPException(status_code=400, detail="Provide a demo test number (max 32 characters)")
    row = DEMO_DB.execute(
        "SELECT name, father_name, address, alternate, aadhar, record_type FROM demo_records WHERE test_number = ?",
        (cleaned,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="No fictional demo record for this test number")
    return {"success": True, "mode": "demo_only", "search_value": cleaned, "data": dict(row)}


# ─── METADATA ───
@app.get("/db/inspect")
def db_inspect(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        client = s3_client()
        started = time.perf_counter()
        response = client.get_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY, Range="bytes=0-99")
        header = response["Body"].read(100)
        response["Body"].close()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        is_sqlite = header.startswith(b"SQLite format 3\x00")
        return {"success": True, "bucket": BUCKET_NAME, "object": OBJECT_KEY,
                "bytes_received": len(header), "is_sqlite": is_sqlite,
                "request_latency_ms": elapsed_ms,
                "checked_at": datetime.now(timezone.utc).isoformat()}
    except ClientError as exc:
        raise HTTPException(status_code=502, detail={"message": "range read failed",
            "provider_code": str(exc.response.get("Error", {}).get("Code"))})
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Storage range inspection failed")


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


@app.get("/db/info")
def db_info(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        data = read_object_metadata()
        return {k: data[k] for k in (
            "bucket", "object", "size_bytes", "size_gb_decimal", "size_gib",
            "last_modified", "content_type", "read_only", "content_downloaded")}
    except ClientError:
        raise HTTPException(status_code=404, detail="Object not found")
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Could not read metadata")


@app.get("/db/monitor")
def db_monitor(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        return read_object_metadata()
    except ClientError as exc:
        return {"connected": True, "object_found": False,
                "provider_code": str(exc.response.get("Error", {}).get("Code", "Unknown")),
                "checked_at": datetime.now(timezone.utc).isoformat()}
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Monitoring failed")


@app.get("/db/parquet/list")
def parquet_list(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        client = s3_client()
        fs = _s3fs_filesystem()
        result = {}
        for dataset_name, cfg in PARQUET_DATASETS.items():
            files = []
            for object_key in cfg["keys"]:
                try:
                    files.append(_parquet_file_info(fs, object_key, client))
                except Exception as exc:
                    files.append({"key": object_key, "error": str(exc)})
            result[dataset_name] = {"search_columns": cfg["search_columns"], "files": files}
        return {"success": True, "bucket": BUCKET_NAME, "datasets": result}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Parquet listing failed: {exc}")


# ─── UNIFIED LOOKUP (primary + alternate) ───
@app.get("/db/lookup")
async def db_lookup(number: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        return _unified_sqlite_lookup(client, target)

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found (primary + alternate chain)" if rows else "No records found",
        "count": len(rows),
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


# ─── ALTERNATE CHAIN ───
@app.get("/db/lookup-alt")
async def db_lookup_alt(number: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        return _unified_sqlite_lookup(client, target)

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Alt lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found (alternate chain)" if rows else "No records found",
        "count": len(rows),
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


# ─── ALT-ONLY ───
@app.get("/db/lookup-alt-only")
async def db_lookup_alt_only(number: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        results, errors, stats_all = [], [], {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES)) as pool:
            futs = {}
            for name, cfg in SQLITE_DATABASES.items():
                try:
                    ctx = _db_context_cached(client, name, cfg)
                    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": name}
                    futs[pool.submit(_alt_only_worker, client, ctx, target, stats)] = (name, stats)
                except Exception as exc:
                    errors.append({"source": name, "type": "sqlite", "error": str(exc)})
            for fut in concurrent.futures.as_completed(futs):
                name, stats = futs[fut]
                try:
                    rows = fut.result()
                    results.extend(rows)
                    stats_all[name] = stats
                except Exception as exc:
                    errors.append({"source": name, "type": "sqlite", "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Alt-only lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found via alternate column" if rows else "No records found",
        "count": len(rows),
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


def _alt_only_worker(client, ctx, target, stats):
    rows = []
    if ctx["index_root"] is not None:
        for _col, obj in ctx["alt_indexes"]:
            try:
                extra = _lookup_rows_by_index(
                    client, ctx["object_key"], int(obj["root_page"]), ctx["table_root"],
                    ctx["column_names"], target, stats,
                    {"source_db": ctx["db_name"], "source_type": "sqlite"},
                )
                rows.extend(extra)
            except Exception:
                continue
    return rows


# ─── UNIFIED ID/AADHAR ───
@app.get("/db/lookup-id")
async def db_lookup_id(id: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = re.sub(r"\s+", "", id.strip())
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid ID up to 32 characters")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}

        def _sqlite_worker(name, cfg):
            try:
                ctx = _db_context_cached(client, name, cfg)
                stats = {"remote_page_reads": 0, "cache_hits": 0, "db": name}
                rows = _lookup_by_id_in_db_ctx(client, ctx, target, stats)
                for row in rows:
                    alt = _extract_alternate_number(row)
                    if alt:
                        row["alt_number"] = alt
                        row["alt_data"] = _alt_chain_in_ctx(client, ctx, alt, stats)
                return rows, stats, None
            except Exception as exc:
                return [], {}, {"source": name, "type": "sqlite", "error": str(exc)}

        def _parquet_worker(ds_name, ds_cfg):
            try:
                rows, stats, errs = _lookup_in_parquet_dataset(fs, ds_name, ds_cfg, target)
                return rows, stats, errs
            except Exception as exc:
                return [], {}, [{"error": str(exc)}]

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES) + 1) as pool:
            futs = {}
            for name, cfg in SQLITE_DATABASES.items():
                futs[pool.submit(_sqlite_worker, name, cfg)] = ("sqlite", name)
            if "idx_aadhar" in PARQUET_DATASETS:
                futs[pool.submit(_parquet_worker, "idx_aadhar", PARQUET_DATASETS["idx_aadhar"])] = ("parquet", "idx_aadhar")

            for fut in concurrent.futures.as_completed(futs):
                kind, name = futs[fut]
                key = f"{kind}:{name}"
                try:
                    if kind == "sqlite":
                        rows, stats, err = fut.result()
                        if err:
                            errors.append(err)
                        else:
                            results.extend(rows)
                            stats_all[key] = stats
                    else:
                        rows, stats, errs = fut.result()
                        results.extend(rows)
                        stats_all[key] = stats
                        if errs:
                            errors.extend([{"source": key, "type": "parquet", **e} for e in errs])
                except Exception as exc:
                    errors.append({"source": key, "type": kind, "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"ID lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found (SQLite + Parquet aadhar)" if rows else "No records found",
        "count": len(rows), "search_value": target,
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


# ─── STRICT AADHAR → ONLY THAT AADHAR'S RECORDS ───
@app.get("/db/lookup-aadhar-records")
async def db_lookup_aadhar_records(aadhar: str, x_api_key: str | None = Header(default=None)):
    """
    STRICT aadhar lookup: returns ONLY records where the aadhar/id field exactly matches.
    - SQLite both DBs (id index lookup) — full rows, filtered strictly
    - Parquet idx_aadhar (pushdown filter) — full rows, filtered strictly
    No alternate chain expansion — sirf usi aadhar ka data.
    All parallel + fast (footer cache + context cache + pushdown).
    """
    require_api_key(x_api_key)
    target = re.sub(r"\s+", "", aadhar.strip())
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid Aadhar/ID up to 32 characters")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}

        def _sqlite_worker(name, cfg):
            try:
                ctx = _db_context_cached(client, name, cfg)
                stats = {"remote_page_reads": 0, "cache_hits": 0, "db": name}
                rows = _lookup_by_id_in_db_ctx(client, ctx, target, stats)
                rows = _strict_aadhar_filter(rows, target)
                return rows, stats, None
            except Exception as exc:
                return [], {}, {"source": name, "type": "sqlite", "error": str(exc)}

        def _parquet_worker(ds_name, ds_cfg):
            try:
                rows, stats, errs = _lookup_in_parquet_dataset(fs, ds_name, ds_cfg, target)
                rows = _strict_aadhar_filter(rows, target)
                return rows, stats, errs
            except Exception as exc:
                return [], {}, [{"error": str(exc)}]

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(SQLITE_DATABASES) + 1
        ) as pool:
            futs = {}
            for name, cfg in SQLITE_DATABASES.items():
                futs[pool.submit(_sqlite_worker, name, cfg)] = ("sqlite", name)
            if "idx_aadhar" in PARQUET_DATASETS:
                futs[pool.submit(_parquet_worker, "idx_aadhar", PARQUET_DATASETS["idx_aadhar"])] = ("parquet", "idx_aadhar")

            for fut in concurrent.futures.as_completed(futs):
                kind, name = futs[fut]
                key = f"{kind}:{name}"
                try:
                    if kind == "sqlite":
                        rows, stats, err = fut.result()
                        if err:
                            errors.append(err)
                        else:
                            results.extend(rows)
                            stats_all[key] = stats
                    else:
                        rows, stats, errs = fut.result()
                        results.extend(rows)
                        stats_all[key] = stats
                        if errs:
                            errors.extend([{"source": key, "type": "parquet", **e} for e in errs])
                except Exception as exc:
                    errors.append({"source": key, "type": kind, "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Aadhar records lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("lookup-aadhar-records target=%s* rows=%d errors=%d latency=%sms",
                target[:3], len(rows), len(errors), elapsed_ms)
    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records matched strictly for this Aadhar/ID" if rows else "No records found",
        "count": len(rows), "search_value": target,
        "matched_by": "aadhar",
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


# ─── FULL RECURSIVE ───
@app.get("/db/lookup-full")
async def db_lookup_full(number: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        results, errors, stats_all = [], [], {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES)) as pool:
            futs = {}
            for name, cfg in SQLITE_DATABASES.items():
                try:
                    ctx = _db_context_cached(client, name, cfg)
                    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": name}
                    futs[pool.submit(_full_resolve_in_ctx, client, ctx, target, stats)] = (name, stats)
                except Exception as exc:
                    errors.append({"source": name, "type": "sqlite", "error": str(exc)})
            for fut in concurrent.futures.as_completed(futs):
                name, stats = futs[fut]
                try:
                    rows = fut.result()
                    results.extend(rows)
                    stats_all[name] = stats
                except Exception as exc:
                    errors.append({"source": name, "type": "sqlite", "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Full lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found (full recursive)" if rows else "No records found",
        "count": len(rows),
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
        "note": "Slow full-expansion. Use /db/lookup for fast primary only.",
    }


# ─── EMAIL ───
@app.get("/db/lookup-email")
async def db_lookup_email(email: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = email.strip().lower()
    if not target or len(target) > 254:
        raise HTTPException(status_code=400, detail="Enter a valid email or value")
    started = time.perf_counter()

    def _sync():
        fs = _s3fs_filesystem()
        return _lookup_in_parquet_dataset(fs, "userdata_email", PARQUET_DATASETS["userdata_email"], target)

    try:
        rows, stats, errs = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Email lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found successfully" if rows else "No records found",
        "count": len(rows), "search_type": "email", "search_value": target,
        "stats": stats, "errors": errs, "latency_ms": elapsed_ms, "data": rows,
    }


# ─── UNIVERSAL ───
def _universal_sqlite_worker(client, db_name: str, db_config: dict, target: str):
    ctx = _db_context_cached(client, db_name, db_config)
    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": db_name}
    rows = []
    if target.isdigit():
        rows = _alt_chain_in_ctx(client, ctx, target, stats)
    id_rows = _lookup_by_id_in_db_ctx(client, ctx, target, stats)
    if id_rows:
        existing_keys = {(r.get("mobile"), r.get("id"), r.get("aadhar")) for r in rows}
        for ir in id_rows:
            k = (ir.get("mobile"), ir.get("id"), ir.get("aadhar"))
            if k not in existing_keys:
                alt = _extract_alternate_number(ir)
                if alt:
                    ir["alt_number"] = alt
                    ir["alt_data"] = _alt_chain_in_ctx(client, ctx, alt, stats)
                rows.append(ir)
    return rows, stats


@app.get("/db/lookup-all")
async def db_lookup_all(value: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = value.strip()
    if not target or len(target) > 254:
        raise HTTPException(status_code=400, detail="Invalid search value")
    started = time.perf_counter()

    def _sync():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}
        tasks = []
        for name, cfg in SQLITE_DATABASES.items():
            tasks.append(("sqlite", name, cfg, target))
        for ds_name, ds_cfg in PARQUET_DATASETS.items():
            tasks.append(("parquet", ds_name, ds_cfg, target))

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks) or 1) as pool:
            futs = {}
            for kind, name, cfg, tgt in tasks:
                if kind == "sqlite":
                    futs[pool.submit(_universal_sqlite_worker, client, name, cfg, tgt)] = ("sqlite", name)
                else:
                    futs[pool.submit(_lookup_in_parquet_dataset, fs, name, cfg, tgt)] = ("parquet", name)

            for fut in concurrent.futures.as_completed(futs):
                kind, name = futs[fut]
                key = f"{kind}:{name}"
                try:
                    res = fut.result()
                    if kind == "sqlite":
                        rows, stats = res
                        results.extend(rows)
                        stats_all[key] = stats
                    else:
                        rows, stats, errs = res
                        results.extend(rows)
                        stats_all[key] = stats
                        if errs:
                            errors.extend([{"source": key, "type": "parquet", **e} for e in errs])
                except Exception as exc:
                    errors.append({"source": key, "type": kind, "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync)
    except Exception as exc:
        logger.exception("universal lookup crashed")
        raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found successfully" if rows else "No records found",
        "count": len(rows), "search_value": target,
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors, "stats": stats_all, "latency_ms": elapsed_ms,
        "data": rows,
    }


# ─── DASHBOARD ───
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    sqlite_list = ", ".join(SQLITE_DATABASES.keys())
    parquet_list = ", ".join(f"{k} ({len(v['keys'])} files)" for k, v in PARQUET_DATASETS.items())
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AllIndiaDB Monitor</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#07111f;color:#eaf2ff;font:15px system-ui,sans-serif}}
main{{max-width:1000px;margin:32px auto;padding:18px}}.top{{display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap}}
h1{{margin:0;font-size:25px}}.muted{{color:#9db0c9}}.panel,.card{{background:#101f33;border:1px solid #263b56;border-radius:16px;padding:18px}}
.panel{{margin:20px 0}}.row{{display:flex;gap:10px;flex-wrap:wrap}}input{{flex:1;min-width:220px;background:#07111f;color:white;border:1px solid #36506e;border-radius:10px;padding:14px;font-size:15px}}
button{{background:#2385f5;color:white;border:0;border-radius:10px;padding:14px 20px;font-weight:700;cursor:pointer;font-size:15px}}
button:disabled{{opacity:0.5;cursor:not-allowed}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.label{{color:#9db0c9;font-size:13px}}.value{{font-size:22px;font-weight:700;margin-top:8px;overflow-wrap:anywhere}}
#message{{margin-top:12px;color:#9db0c9}}.ok{{color:#54e0a0}}.bad{{color:#ff8585}}
pre{{background:#07111f;border:1px solid #263b56;border-radius:10px;padding:12px;overflow:auto;max-height:600px;font-size:12px;white-space:pre-wrap;word-break:break-word}}
footer{{margin-top:18px;color:#8297b3;font-size:13px}}
.search-big{{font-size:16px;padding:16px}}
</style></head><body><main><div class="top"><div><h1>AllIndiaDB Monitor</h1><div class="muted">SQLite: {sqlite_list}<br>Parquet: {parquet_list}</div></div><button onclick="checkNow()">Refresh status</button></div>
<section class="panel"><div class="row"><input id="key" type="password" placeholder="Enter API key (kept only in this tab)"><button onclick="saveKey()">Connect</button></div><div id="message">Enter your API key to check storage status.</div></section>
<section class="grid">
<div class="card"><div class="label">Connection</div><div class="value" id="connection">—</div></div>
<div class="card"><div class="label">Bucket</div><div class="value" id="object">—</div></div>
<div class="card"><div class="label">File size</div><div class="value" id="size">—</div></div>
<div class="card"><div class="label">Latency</div><div class="value" id="latency">—</div></div>
<div class="card"><div class="label">Last modified</div><div class="value" id="modified">—</div></div>
<div class="card"><div class="label">Last checked</div><div class="value" id="checked">—</div></div>
</section>
<section class="panel">
<div class="label" style="margin-bottom:10px">🔍 Universal Search — phone, ID, Aadhar, Email, or any text</div>
<div class="row"><input id="anySearch" class="search-big" placeholder="Search anything — number, ID, aadhar, email, name..."><button onclick="lookupAll()" id="searchBtn">Search Everything</button></div>
<pre id="lookupResult" style="margin-top:14px;display:none"></pre>
</section>
<footer>Read-only. SQLite = indexed page range reads. Parquet = footer + row-group reads via s3fs with pushdown filters.</footer></main>
<script>
function saveKey(){{const k=document.getElementById('key').value.trim();if(!k){{msg('Please enter the API key.',false);return}}sessionStorage.setItem('allindiadb_api_key',k);checkNow()}}
function msg(t,ok){{const e=document.getElementById('message');e.textContent=t;e.className=ok?'ok':'bad'}}
function pretty(n){{if(n==null)return '—';return (n/1e9).toFixed(3)+' GB / '+(n/1073741824).toFixed(3)+' GiB'}}
async function checkNow(){{const k=document.getElementById('key').value.trim()||sessionStorage.getItem('allindiadb_api_key');if(!k){{msg('Enter API key first.',false);return}}
document.getElementById('key').value=k;msg('Checking…',true);
try{{const r=await fetch('/db/monitor',{{headers:{{'X-API-Key':k}}}});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Request failed');
document.getElementById('connection').textContent=d.object_found?'Connected':'Unavailable';
document.getElementById('connection').className='value '+(d.object_found?'ok':'bad');
document.getElementById('object').textContent=d.bucket||'—';document.getElementById('size').textContent=pretty(d.size_bytes);
document.getElementById('latency').textContent=(d.request_latency_ms==null?'—':d.request_latency_ms+' ms');
document.getElementById('modified').textContent=d.last_modified?new Date(d.last_modified).toLocaleString():'—';
document.getElementById('checked').textContent=d.checked_at?new Date(d.checked_at).toLocaleString():'—';
msg(d.object_found?'Storage healthy.':'Response: '+(d.provider_code||'unknown'),!!d.object_found);
}}catch(e){{msg(e.message,false);document.getElementById('connection').textContent='Check failed';document.getElementById('connection').className='value bad'}}}}
async function lookupAll(){{const v=document.getElementById('anySearch').value.trim();const k=sessionStorage.getItem('allindiadb_api_key');
if(!v){{msg('Enter a value to search.',false);return}}
if(!k){{msg('Enter API key first.',false);return}}
const btn=document.getElementById('searchBtn');btn.disabled=true;btn.textContent='Searching...';
const el=document.getElementById('lookupResult');el.style.display='block';el.textContent='Searching across all sources...';
try{{const r=await fetch('/db/lookup-all?value='+encodeURIComponent(v),{{headers:{{'X-API-Key':k}}}});const d=await r.json();el.textContent=JSON.stringify(d,null,2);
}}catch(e){{el.textContent='Error: '+e.message}}
btn.disabled=false;btn.textContent='Search Everything';
}}
document.getElementById('anySearch').addEventListener('keypress',function(e){{if(e.key==='Enter')lookupAll()}});
document.getElementById('key').value=sessionStorage.getItem('allindiadb_api_key')||'';
</script></body></html>""")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))