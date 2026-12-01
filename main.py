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
    description="Private, read-only metadata and monitoring API for a Hugging Face Storage Bucket.",
    version="1.0.0",
)

# ─── CONFIG ───
ENDPOINT_URL = os.getenv("HF_S3_ENDPOINT", "https://anandsinghsarkar.s3.hf.co")
BUCKET_NAME = os.getenv("HF_BUCKET_NAME", "allindiadb")
ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
API_KEY = os.getenv("API_KEY")

# Multi-database config: har db ka object key, table name, mobile index, id index
DATABASES = {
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
    "icmr.db": {
        "object_key": os.getenv("HF_OBJECT_ICMR", "icmr.db"),
        "table": os.getenv("HF_TABLE_ICMR", "users"),
        "mobile_index": os.getenv("HF_IDX_MOBILE_ICMR", "idx_mobile"),
        "id_index": os.getenv("HF_IDX_ID_ICMR", "idx_id"),
    },
}

# Backward compat: single object key (default first db)
OBJECT_KEY = os.getenv("HF_OBJECT_KEY", DATABASES["users_data.db"]["object_key"])


# ─── AUTH ───
def require_api_key(value: str | None):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured")
    if not value or value != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ─── S3 CLIENT ───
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
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            connect_timeout=8,
            read_timeout=15,
            retries={"max_attempts": 2, "mode": "standard"},
        ),
    )


# ─── METADATA ───
def read_object_metadata(object_key: str | None = None):
    key = object_key or OBJECT_KEY
    started = time.perf_counter()
    response = s3_client().head_object(Bucket=BUCKET_NAME, Key=key)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    size = response.get("ContentLength")
    modified = response.get("LastModified")
    return {
        "connected": True,
        "object_found": True,
        "bucket": BUCKET_NAME,
        "object": key,
        "size_bytes": size,
        "size_gb_decimal": round(size / 1_000_000_000, 3) if size is not None else None,
        "size_gib": round(size / (1024 ** 3), 3) if size is not None else None,
        "last_modified": modified.isoformat() if modified else None,
        "content_type": response.get("ContentType"),
        "etag": response.get("ETag"),
        "request_latency_ms": latency_ms,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "content_downloaded": False,
    }


# ─── SQLITE HELPERS ───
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
_REMOTE_PAGE_CACHE_TTL = 90
_REMOTE_PAGE_CACHE_LIMIT = 512


def _remote_sqlite_page(client, object_key: str, page_number: int, stats: dict | None = None) -> bytes:
    if page_number < 1:
        raise ValueError("Invalid SQLite page number")
    cache_key = (object_key, page_number)
    now = time.monotonic()
    with _REMOTE_PAGE_CACHE_LOCK:
        cached = _REMOTE_PAGE_CACHE.get(cache_key)
        if cached and now - cached[0] < _REMOTE_PAGE_CACHE_TTL:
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
        while len(_REMOTE_PAGE_CACHE) > _REMOTE_PAGE_CACHE_LIMIT:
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
                                    max_pages: int = 256, stats: dict | None = None):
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


# ─── SINGLE-DB LOOKUP HELPERS ───
def _lookup_by_number_in_db(client, db_name: str, db_config: dict, target: str):
    object_key = db_config["object_key"]
    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": db_name}

    objects = _remote_schema_objects(client, object_key)
    index_name = db_config["mobile_index"]
    table_name = db_config["table"]

    index_obj = next((o for o in objects if o["type"] == "index"
                      and o["name"] == index_name and o["table_name"] == table_name), None)
    table_obj = next((o for o in objects if o["type"] == "table"
                      and o["name"] == table_name), None)

    if not index_obj or not isinstance(index_obj.get("root_page"), int) or index_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: index '{index_name}' not found")
    if not table_obj or not isinstance(table_obj.get("root_page"), int) or table_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: table '{table_name}' not found")

    sql = index_obj.get("sql") or ""
    match = re.search(
        r'\bON\s+(?:[\"\[]?[\w]+[\"\]]?)\s*\(\s*(?:"([^"]+)"|\[([^\]]+)\]|([A-Za-z_][A-Za-z0-9_]*))',
        sql, flags=re.IGNORECASE,
    )
    column = None
    if match:
        column = next((c for c in match.groups() if c), None)
    if column and column.lower() not in {"mobile", "mobile_number", "phone", "phone_number", "number"}:
        raise ValueError(f"{db_name}: '{index_name}' is not a mobile-number index")

    column_names = _parse_column_names(table_obj.get("sql") or "")

    rowids, pages_walked = _remote_find_index_entry_rowids(
        client, object_key, int(index_obj["root_page"]), target, stats=stats
    )

    rows = []
    for rowid in rowids:
        record = _remote_table_lookup_by_rowid(
            client, object_key, int(table_obj["root_page"]), rowid, stats=stats
        )
        if record is None:
            continue
        row = {name: (record[i] if i < len(record) else None)
               for i, name in enumerate(column_names)}
        row["formatted_address"] = _fmt_address(row.get("address"))
        row["source_db"] = db_name
        rows.append(row)

    stats["pages_walked"] = pages_walked
    stats["rowids"] = len(rowids)
    return rows, stats


def _lookup_by_id_in_db(client, db_name: str, db_config: dict, target: str):
    object_key = db_config["object_key"]
    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": db_name}

    objects = _remote_schema_objects(client, object_key)
    table_name = db_config["table"]
    table_obj = next((o for o in objects if o["type"] == "table"
                      and o["name"] == table_name), None)
    if not table_obj or not isinstance(table_obj.get("root_page"), int) or table_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: table '{table_name}' not found")

    column_names = _parse_column_names(table_obj.get("sql") or "")
    if "id" not in [c.lower() for c in column_names]:
        raise ValueError(f"{db_name}: no 'id' column")

    id_index = None
    id_index_name = db_config.get("id_index")
    for obj in objects:
        if obj["type"] != "index" or obj.get("table_name") != table_name:
            continue
        if id_index_name and obj["name"] != id_index_name:
            continue
        sql = obj.get("sql") or ""
        m = re.search(
            r'\bON\s+(?:[\"\[]?[\w]+[\"\]]?)\s*\(\s*(?:"([^"]+)"|\[([^\]]+)\]|([A-Za-z_][A-Za-z0-9_]*))',
            sql, flags=re.IGNORECASE,
        )
        if not m:
            continue
        col = next((c for c in m.groups() if c), None)
        if col and col.lower() == "id":
            id_index = obj
            break

    rows = []
    raw_count = 0
    pages_walked = 0

    if id_index and isinstance(id_index.get("root_page"), int) and id_index["root_page"] >= 2:
        rowids, pages_walked = _remote_find_index_entry_rowids(
            client, object_key, int(id_index["root_page"]), target, stats=stats
        )
        raw_count = len(rowids)
        for rowid in rowids:
            record = _remote_table_lookup_by_rowid(
                client, object_key, int(table_obj["root_page"]), rowid, stats=stats
            )
            if record is None:
                continue
            row = {name: (record[i] if i < len(record) else None)
                   for i, name in enumerate(column_names)}
            row["formatted_address"] = _fmt_address(row.get("address"))
            row["source_db"] = db_name
            rows.append(row)
    else:
        table_sql = (table_obj.get("sql") or "").lower()
        is_int_pk = bool(re.search(r'\bid\b\s+integer\s+primary\s+key', table_sql))
        if not is_int_pk:
            raise ValueError(f"{db_name}: no id index and not INTEGER PRIMARY KEY")
        if not target.isdigit():
            raise ValueError(f"{db_name}: id must be numeric")
        record = _remote_table_lookup_by_rowid(
            client, object_key, int(table_obj["root_page"]), int(target), stats=stats
        )
        if record is not None:
            row = {name: (record[i] if i < len(record) else None)
                   for i, name in enumerate(column_names)}
            row["formatted_address"] = _fmt_address(row.get("address"))
            row["source_db"] = db_name
            rows.append(row)
            raw_count = 1

    stats["pages_walked"] = pages_walked
    stats["rowids"] = raw_count
    return rows, stats


# ─── ROUTES ───
@app.get("/")
def home():
    return {
        "name": "AllIndiaDB Bucket API",
        "version": "1.0.0",
        "mode": "read-only metadata, monitoring, and multi-db indexed lookup",
        "bucket": BUCKET_NAME,
        "databases": list(DATABASES.keys()),
        "dashboard": "/dashboard",
        "docs": "/docs",
        "health": "/health",
        "inspect": "/db/inspect (requires X-API-Key)",
        "inspect_layout": "/db/inspect-layout (requires X-API-Key)",
        "schema_check": "/db/schema-check (requires X-API-Key)",
        "lookup": "/db/lookup?number=9876543210 (requires X-API-Key)",
        "lookup_id": "/db/lookup-id?id=12345 (requires X-API-Key)",
        "demo_lookup": "/demo/lookup?number=9876543210",
    }


@app.get("/health")
def health():
    return {"status": "ok", "bucket": BUCKET_NAME,
            "databases": list(DATABASES.keys()),
            "checked_at": datetime.now(timezone.utc).isoformat()}


# Demo DB (fictional, in-memory) — same as before
import sqlite3
DEMO_DB = sqlite3.connect(":memory:", check_same_thread=False)
DEMO_DB.row_factory = sqlite3.Row
DEMO_DB.execute("""
    CREATE TABLE demo_records (
        test_number TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        father_name TEXT NOT NULL,
        address TEXT NOT NULL,
        alternate TEXT NOT NULL,
        record_type TEXT NOT NULL
    )
""")
DEMO_DB.executemany(
    """INSERT INTO demo_records
       (test_number, name, father_name, address, alternate, record_type)
       VALUES (?, ?, ?, ?, ?, ?)""",
    [
        ("9000000001", "Aarav Demo", "Rohan Demo", "Sample Street, Demo Nagar", "9000000002", "Fictional Test Record"),
        ("9000000003", "Ishita Sample", "Karan Sample", "Example Road, Testpur", "Not Available", "Fictional Test Record"),
        ("9000000004", "Kabir Example", "Dev Example", "Demo Colony, Sample City", "9000000005", "Fictional Test Record"),
    ],
)
DEMO_DB.commit()


@app.get("/demo/lookup")
def demo_lookup(number: str):
    cleaned = number.strip()
    if not cleaned or len(cleaned) > 32:
        raise HTTPException(status_code=400, detail="Provide a demo test number (max 32 characters)")
    row = DEMO_DB.execute(
        "SELECT name, father_name, address, alternate, record_type "
        "FROM demo_records WHERE test_number = ?",
        (cleaned,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="No fictional demo record for this test number")
    return {
        "success": True,
        "mode": "demo_only",
        "source": "isolated_in_memory_demo_database",
        "demo_database_queried": True,
        "huggingface_database_queried": False,
        "message": "Fictional test data only. The Hugging Face database is not queried.",
        "search_value": cleaned,
        "data": dict(row),
    }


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

        sqlite_magic = b"SQLite format 3\x00"
        is_sqlite = header.startswith(sqlite_magic)
        signatures = [
            (b"\x1f\x8b", "GZIP compressed"),
            (b"PK\x03\x04", "ZIP archive"),
            (b"PAR1", "Apache Parquet"),
            (b"\x28\xb5\x2f\xfd", "Zstandard compressed"),
            (b"\x7fELF", "ELF binary"),
            (b"\x89PNG\r\n\x1a\n", "PNG image"),
            (b"%PDF-", "PDF document"),
        ]
        detected_format = "SQLite 3" if is_sqlite else next(
            (label for magic, label in signatures if header.startswith(magic)),
            "Unknown binary or custom format",
        )
        if not is_sqlite and header.lstrip().startswith((b"{", b"[")):
            detected_format = "JSON-like text"
        elif not is_sqlite and header and all(byte in b"\t\n\r" or 32 <= byte <= 126 for byte in header[:32]):
            if detected_format == "Unknown binary or custom format":
                detected_format = "Plain-text or custom text format"

        page_size = None
        if is_sqlite and len(header) >= 18:
            page_size = int.from_bytes(header[16:18], "big")
            if page_size == 1:
                page_size = 65536

        return {
            "success": True,
            "bucket": BUCKET_NAME,
            "object": OBJECT_KEY,
            "range_requested": "bytes=0-99",
            "bytes_received": len(header),
            "content_range": response.get("ContentRange"),
            "range_request_supported": len(header) > 0,
            "format": detected_format,
            "is_sqlite": is_sqlite,
            "sqlite_page_size_bytes": page_size,
            "etag": response.get("ETag"),
            "request_latency_ms": elapsed_ms,
            "full_file_downloaded": False,
            "records_read": False,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        raise HTTPException(status_code=502, detail={"message": "Could not read a small byte range", "provider_code": str(code)})
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Storage range inspection failed")


@app.get("/db/inspect-layout")
def db_inspect_layout(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        client = s3_client()
        head = client.head_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY)
        total = int(head.get("ContentLength") or 0)
        if total < 1:
            raise HTTPException(status_code=422, detail="Object is empty")

        sample_size = 64
        offsets = {
            "start": 0,
            "middle": max(0, (total // 2) - (sample_size // 2)),
            "end": max(0, total - sample_size),
        }

        def classify(data: bytes):
            if data.startswith(b"SQLite format 3\x00"):
                label = "SQLite 3"
            elif data.startswith(b"\x1f\x8b"):
                label = "GZIP"
            elif data.startswith(b"PK\x03\x04"):
                label = "ZIP"
            elif data.startswith(b"PAR1"):
                label = "Apache Parquet"
            elif data.startswith(b"\x28\xb5\x2f\xfd"):
                label = "Zstandard"
            elif data.startswith(b"\x04\x22\x4d\x18"):
                label = "LZ4 frame"
            elif data.startswith(b"\xfd7zXZ\x00"):
                label = "XZ"
            elif data.startswith(b"BZh"):
                label = "BZIP2"
            elif data.startswith(b"\x7fELF"):
                label = "ELF binary"
            elif data.startswith(b"%PDF-"):
                label = "PDF"
            elif data.startswith((b"{", b"[")):
                label = "JSON-like text"
            elif data and all(b in (9, 10, 13) or 32 <= b <= 126 for b in data):
                label = "Plain text"
            else:
                label = "Unknown binary/custom format"

            printable = sum(1 for b in data if b in (9, 10, 13) or 32 <= b <= 126)
            unique = len(set(data))
            return {
                "format_guess": label,
                "sample_bytes": len(data),
                "printable_byte_percent": round((printable / len(data)) * 100, 1) if data else 0,
                "unique_byte_values": unique,
                "high_byte_percent": round((sum(1 for b in data if b >= 128) / len(data)) * 100, 1) if data else 0,
            }

        samples = {}
        started = time.perf_counter()
        for label, offset in offsets.items():
            end = min(total - 1, offset + sample_size - 1)
            response = client.get_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY, Range=f"bytes={offset}-{end}")
            data = response["Body"].read(sample_size)
            response["Body"].close()
            samples[label] = {"range": f"bytes={offset}-{end}", **classify(data)}

        return {
            "success": True,
            "bucket": BUCKET_NAME,
            "object": OBJECT_KEY,
            "object_size_bytes": total,
            "object_size_gb_decimal": round(total / 1_000_000_000, 3),
            "range_requests_supported": True,
            "samples": samples,
            "total_sampled_bytes": sum(item["sample_bytes"] for item in samples.values()),
            "full_file_downloaded": False,
            "raw_bytes_returned": False,
            "records_read": False,
            "request_latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
    except HTTPException:
        raise
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        raise HTTPException(status_code=502, detail={"message": "Could not inspect byte ranges", "provider_code": str(code)})
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Remote layout inspection failed")


@app.get("/db/status")
def db_status(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        data = read_object_metadata()
        return {"connected": data["connected"], "object_found": data["object_found"],
                "bucket": data["bucket"], "object": data["object"], "size_bytes": data["size_bytes"]}
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        return {"connected": True, "object_found": False, "provider_code": str(code)}
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Could not reach the storage bucket")


@app.get("/db/info")
def db_info(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        data = read_object_metadata()
        return {k: data[k] for k in (
            "bucket", "object", "size_bytes", "size_gb_decimal", "size_gib",
            "last_modified", "content_type", "read_only", "content_downloaded"
        )}
    except ClientError:
        raise HTTPException(status_code=404, detail="Database object not found or not accessible")
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Could not read object metadata")


@app.get("/db/monitor")
def db_monitor(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        return read_object_metadata()
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        return {"connected": True, "object_found": False, "provider_code": str(code),
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "read_only": True, "content_downloaded": False}
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="Storage monitoring request failed")


@app.get("/db/sqlite-header")
def sqlite_header(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        client = s3_client()
        started = time.perf_counter()
        response = client.get_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY, Range="bytes=0-99")
        header = response["Body"].read(100)
        response["Body"].close()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        total_size = int(response.get("ContentRange", "").split("/")[-1]) if "/" in response.get("ContentRange", "") else None

        if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
            return {"success": False, "is_sqlite": False,
                    "reason": "Object does not contain a complete standard SQLite 3 header.",
                    "bytes_read": len(header), "request_latency_ms": elapsed_ms}

        page_size = int.from_bytes(header[16:18], "big")
        if page_size == 1:
            page_size = 65536
        valid_page_size = page_size >= 512 and page_size <= 65536 and (page_size & (page_size - 1)) == 0
        reserved_bytes = header[20]
        page_count = int.from_bytes(header[28:32], "big")
        schema_format = int.from_bytes(header[44:48], "big")
        encoding_value = int.from_bytes(header[56:60], "big")
        encoding = {1: "UTF-8", 2: "UTF-16le", 3: "UTF-16be"}.get(encoding_value, "Unknown")
        expected_size = page_count * page_size if page_count and valid_page_size else None

        return {
            "success": True, "is_sqlite": True, "header_complete": True,
            "page_size_bytes": page_size, "page_size_valid": valid_page_size,
            "reserved_bytes_per_page": reserved_bytes,
            "usable_page_size_bytes": page_size - reserved_bytes if valid_page_size else None,
            "header_database_page_count": page_count,
            "object_size_bytes": total_size,
            "header_expected_size_bytes": expected_size,
            "size_matches_header_page_count": expected_size == total_size if expected_size is not None and total_size is not None else None,
            "schema_format": schema_format, "text_encoding": encoding,
            "write_version": header[18], "read_version": header[19],
            "change_counter": int.from_bytes(header[24:28], "big"),
            "sqlite_version_number": int.from_bytes(header[96:100], "big"),
            "request_latency_ms": elapsed_ms, "bytes_read": len(header),
            "full_file_downloaded": False, "records_read": False,
        }
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "Unknown")
        raise HTTPException(status_code=502, detail={"message": "Could not read SQLite header", "provider_code": str(code)})
    except BotoCoreError:
        raise HTTPException(status_code=502, detail="SQLite header range request failed")


@app.get("/db/schema-check")
def db_schema_check(x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    try:
        client = s3_client()
        started = time.perf_counter()
        response = client.get_object(Bucket=BUCKET_NAME, Key=OBJECT_KEY, Range="bytes=0-4095")
        page = response["Body"].read(4096)
        response["Body"].close()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

        if len(page) != 4096 or not page.startswith(b"SQLite format 3\x00"):
            raise HTTPException(status_code=422, detail="Could not read a complete 4096-byte SQLite page 1")
        usable = 4096 - page[20]
        page_type = page[100]
        if page_type != 0x0D:
            return {"success": False, "reason": "Page 1 not table-leaf",
                    "page_type": page_type, "bytes_read": len(page)}

        cell_count = int.from_bytes(page[103:105], "big")
        schema_objects = []
        skipped_overflow = 0
        for i in range(cell_count):
            cell_offset = int.from_bytes(page[108 + 2 * i:110 + 2 * i], "big")
            payload_size, pos = _sqlite_varint(page, cell_offset)
            _, pos = _sqlite_varint(page, pos)
            max_local = usable - 35
            if payload_size > max_local or pos + payload_size > len(page):
                skipped_overflow += 1
                continue
            values = _sqlite_record(page[pos:pos + payload_size])
            if len(values) >= 5:
                obj_type, name, table_name, rootpage, sql_text = values[:5]
                if obj_type in ("table", "index", "view", "trigger") and isinstance(name, str):
                    schema_objects.append({
                        "type": obj_type, "name": name,
                        "table_name": table_name if isinstance(table_name, str) else None,
                        "root_page": rootpage if isinstance(rootpage, int) else None,
                        "sql_available": isinstance(sql_text, str) and bool(sql_text),
                    })

        return {
            "success": True, "database": OBJECT_KEY,
            "sqlite_page_size_bytes": 4096,
            "schema_cell_count": cell_count,
            "schema_objects_parsed": len(schema_objects),
            "tables": [x for x in schema_objects if x["type"] == "table"],
            "indexes": [x for x in schema_objects if x["type"] == "index"],
            "views": [x for x in schema_objects if x["type"] == "view"],
            "triggers": [x for x in schema_objects if x["type"] == "trigger"],
            "skipped_overflow_cells": skipped_overflow,
            "bytes_read": len(page),
            "request_latency_ms": elapsed_ms,
            "full_file_downloaded": False, "user_table_records_read": False,
        }
    except HTTPException:
        raise
    except (ClientError, BotoCoreError):
        raise HTTPException(status_code=502, detail="Could not read SQLite page 1")
    except (ValueError, IndexError, UnicodeError):
        raise HTTPException(status_code=422, detail="SQLite page 1 could not be parsed safely")


# ─── MULTI-DB LOOKUP ROUTES ───
@app.get("/db/lookup")
async def db_lookup(number: str, x_api_key: str | None = Header(default=None)):
    """Search ALL databases in parallel for the mobile number. Merge results."""
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric test value up to 32 digits")

    started = time.perf_counter()

    def _sync_worker():
        client = s3_client()
        results = []
        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(DATABASES)) as pool:
            futures = {
                pool.submit(_lookup_by_number_in_db, client, name, cfg, target): name
                for name, cfg in DATABASES.items()
            }
            for fut in concurrent.futures.as_completed(futures):
                db_name = futures[fut]
                try:
                    rows, stats = fut.result()
                    results.extend(rows)
                    logger.info(f"lookup {db_name}: {len(rows)} rows, pages={stats['pages_walked']}")
                except Exception as exc:
                    errors.append({"db": db_name, "error": str(exc)})
                    logger.warning(f"lookup {db_name} failed: {exc}")
        return results, errors

    try:
        rows, errors = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        logger.exception("multi-db lookup crashed")
        raise HTTPException(status_code=502, detail=f"Lookup failed: {str(exc)}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("lookup target=%s* rows=%d errors=%d latency_ms=%s",
                target[:2], len(rows), len(errors), elapsed_ms)

    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)

    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found successfully" if rows else "No records found",
        "count": len(rows),
        "sources": {db: len(r) for db, r in by_source.items()},
        "errors": errors,
        "data": rows,
    }


@app.get("/db/lookup-id")
async def db_lookup_id(id: str, x_api_key: str | None = Header(default=None)):
    """Lookup ALL databases by id. Merge results."""
    require_api_key(x_api_key)
    target = id.strip()
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid ID value up to 32 characters")

    started = time.perf_counter()

    def _sync_worker():
        client = s3_client()
        results = []
        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(DATABASES)) as pool:
            futures = {
                pool.submit(_lookup_by_id_in_db, client, name, cfg, target): name
                for name, cfg in DATABASES.items()
            }
            for fut in concurrent.futures.as_completed(futures):
                db_name = futures[fut]
                try:
                    rows, stats = fut.result()
                    results.extend(rows)
                    logger.info(f"lookup-id {db_name}: {len(rows)} rows, pages={stats['pages_walked']}")
                except Exception as exc:
                    errors.append({"db": db_name, "error": str(exc)})
                    logger.warning(f"lookup-id {db_name} failed: {exc}")
        return results, errors

    try:
        rows, errors = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        logger.exception("multi-db lookup-id crashed")
        raise HTTPException(status_code=502, detail=f"Lookup failed: {str(exc)}")

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info("lookup-id target=%s rows=%d errors=%d latency_ms=%s",
                target[:8], len(rows), len(errors), elapsed_ms)

    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)

    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found successfully" if rows else "No records found",
        "count": len(rows),
        "sources": {db: len(r) for db, r in by_source.items()},
        "errors": errors,
        "data": rows,
    }


# ─── DASHBOARD (updated to show multi-db) ───
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    db_list = ", ".join(DATABASES.keys())
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AllIndiaDB Monitor</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#07111f;color:#eaf2ff;font:15px system-ui,sans-serif}}
main{{max-width:900px;margin:32px auto;padding:18px}}.top{{display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap}}
h1{{margin:0;font-size:25px}}.muted{{color:#9db0c9}}.panel,.card{{background:#101f33;border:1px solid #263b56;border-radius:16px;padding:18px}}
.panel{{margin:20px 0}}.row{{display:flex;gap:10px;flex-wrap:wrap}}input{{flex:1;min-width:190px;background:#07111f;color:white;border:1px solid #36506e;border-radius:10px;padding:12px}}
button{{background:#2385f5;color:white;border:0;border-radius:10px;padding:12px 17px;font-weight:700;cursor:pointer}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.label{{color:#9db0c9;font-size:13px}}.value{{font-size:22px;font-weight:700;margin-top:8px;overflow-wrap:anywhere}}
#message{{margin-top:12px;color:#9db0c9}}.ok{{color:#54e0a0}}.bad{{color:#ff8585}}
pre{{background:#07111f;border:1px solid #263b56;border-radius:10px;padding:12px;overflow:auto;max-height:400px;font-size:12px}}
footer{{margin-top:18px;color:#8297b3;font-size:13px}}
</style></head><body><main><div class="top"><div><h1>AllIndiaDB Monitor</h1><div class="muted">Multi-DB read-only lookup — {db_list}</div></div><button onclick="checkNow()">Refresh status</button></div>
<section class="panel"><div class="row"><input id="key" type="password" placeholder="Enter API key (kept only in this tab)"><button onclick="saveKey()">Connect</button></div><div id="message">Enter your API key to check storage status.</div></section>
<section class="grid">
<div class="card"><div class="label">Connection</div><div class="value" id="connection">—</div></div>
<div class="card"><div class="label">Bucket</div><div class="value" id="object">—</div></div>
<div class="card"><div class="label">File size</div><div class="value" id="size">—</div></div>
<div class="card"><div class="label">Request latency</div><div class="value" id="latency">—</div></div>
<div class="card"><div class="label">Last modified</div><div class="value" id="modified">—</div></div>
<div class="card"><div class="label">Last checked</div><div class="value" id="checked">—</div></div>
</section>
<section class="panel">
<div class="label" style="margin-bottom:10px">Lookup (searches ALL databases: {db_list})</div>
<div class="row" style="margin-bottom:10px"><input id="numSearch" placeholder="Search by mobile number"><button onclick="lookupNumber()">Find by Number</button></div>
<div class="row"><input id="idSearch" placeholder="Search by ID"><button onclick="lookupId()">Find by ID</button></div>
<pre id="lookupResult" style="margin-top:12px;display:none"></pre>
</section>
<footer>Metadata-only HEAD request. The database files are not downloaded. Lookup uses indexed range reads only.</footer></main>
<script>
function saveKey(){{const k=document.getElementById('key').value.trim();if(!k){{msg('Please enter the API key.',false);return}}sessionStorage.setItem('allindiadb_api_key',k);checkNow()}}
function msg(t,ok){{const e=document.getElementById('message');e.textContent=t;e.className=ok?'ok':'bad'}}
function pretty(n){{if(n==null)return '—';return (n/1e9).toFixed(3)+' GB / '+(n/1073741824).toFixed(3)+' GiB'}}
async function checkNow(){{const k=document.getElementById('key').value.trim()||sessionStorage.getItem('allindiadb_api_key');if(!k){{msg('Enter your API key first.',false);return}}
document.getElementById('key').value=k;msg('Checking storage…',true);
try{{const r=await fetch('/db/monitor',{{headers:{{'X-API-Key':k}}}});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Request failed');
document.getElementById('connection').textContent=d.object_found?'Connected':'Object unavailable';
document.getElementById('connection').className='value '+(d.object_found?'ok':'bad');
document.getElementById('object').textContent=d.bucket||'—';document.getElementById('size').textContent=pretty(d.size_bytes);
document.getElementById('latency').textContent=d.request_latency_ms==null?'—':d.request_latency_ms+' ms';
document.getElementById('modified').textContent=d.last_modified?new Date(d.last_modified).toLocaleString():'—';
document.getElementById('checked').textContent=d.checked_at?new Date(d.checked_at).toLocaleString():'—';
msg(d.object_found?'Storage connection is healthy. Metadata check only.':('Storage response: '+(d.provider_code||'object not found')),!!d.object_found);
}}catch(e){{msg(e.message,false);document.getElementById('connection').textContent='Check failed';document.getElementById('connection').className='value bad'}}}}
function showResult(d){{const el=document.getElementById('lookupResult');el.style.display='block';el.textContent=JSON.stringify(d,null,2)}}
async function lookupNumber(){{const n=document.getElementById('numSearch').value.trim();const k=sessionStorage.getItem('allindiadb_api_key');if(!n||!k){{msg('Number and API key required',false);return}}
try{{const r=await fetch('/db/lookup?number='+encodeURIComponent(n),{{headers:{{'X-API-Key':k}}}});const d=await r.json();showResult(d)}}catch(e){{showResult({{error:e.message}})}}}}
async function lookupId(){{const i=document.getElementById('idSearch').value.trim();const k=sessionStorage.getItem('allindiadb_api_key');if(!i||!k){{msg('ID and API key required',false);return}}
try{{const r=await fetch('/db/lookup-id?id='+encodeURIComponent(i),{{headers:{{'X-API-Key':k}}}});const d=await r.json();showResult(d)}}catch(e){{showResult({{error:e.message}})}}}}
document.getElementById('key').value=sessionStorage.getItem('allindiadb_api_key')||'';
</script></body></html>""")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))