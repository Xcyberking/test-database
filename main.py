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
    description="Private, read-only metadata, monitoring, and multi-source lookup API for a Hugging Face Storage Bucket.",
    version="2.1.0",
)

# ─── CONFIG ───
ENDPOINT_URL = os.getenv("HF_S3_ENDPOINT", "https://anandsinghsarkar.s3.hf.co")
BUCKET_NAME = os.getenv("HF_BUCKET_NAME", "allindiadb")
ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
API_KEY = os.getenv("API_KEY")

# ─── SQLITE DATABASES (icmr.db removed) ───
SQLITE_DATABASES = {
    "users_data.db": {
        "object_key": os.getenv("HF_OBJECT_USERS", "users_data.db"),
        "table": os.getenv("HF_TABLE_USERS", "users"),
        "mobile_index": os.getenv("HF_IDX_MOBILE_USERS", "idx_mobile"),
        "id_index": os.getenv("HF_IDX_ID_USERS", "idx_id"),
        "email_index": os.getenv("HF_IDX_EMAIL_USERS", "idx_email"),
    },
    "users1_data.db": {
        "object_key": os.getenv("HF_OBJECT_USERS1", "users1_data.db"),
        "table": os.getenv("HF_TABLE_USERS1", "users"),
        "mobile_index": os.getenv("HF_IDX_MOBILE_USERS1", "idx_mobile"),
        "id_index": os.getenv("HF_IDX_ID_USERS1", "idx_id"),
        "email_index": os.getenv("HF_IDX_EMAIL_USERS1", "idx_email"),
    },
}

# ─── PARQUET DATASETS ───
PARQUET_DATASETS = {
    "idx_aadhar": {
        "keys": [
            "idx_aadhar.3.parquet", "idx_aadhar.4.parquet",
            "idx_aadhar.5.parquet", "idx_aadhar.6.parquet",
        ],
        "search_columns": ["aadhar", "aadhaar", "aadhar_number", "uid"],
    },
    "idx_phone": {
        "keys": [
            "idx_phone.0.parquet", "idx_phone.1.parquet",
            "idx_phone.2.parquet", "idx_phone.3.parquet",
            "idx_phone.4.parquet", "idx_phone.5.parquet",
            "idx_phone.6.parquet",
        ],
        "search_columns": ["phone", "mobile", "mobile_number", "phone_number", "number"],
    },
    "userdata_email": {
        "keys": ["userdata.email.parquet"],
        "search_columns": ["email", "email_address", "mail"],
    },
}

OBJECT_KEY = os.getenv("HF_OBJECT_KEY", SQLITE_DATABASES["users_data.db"]["object_key"])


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
            read_timeout=60,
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
_REMOTE_PAGE_CACHE_LIMIT = 1024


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


def _row_from_record(record, column_names, db_name):
    row = {name: (record[i] if i < len(record) else None)
           for i, name in enumerate(column_names)}
    row["formatted_address"] = _fmt_address(row.get("address"))
    row["source_db"] = db_name
    row["source_type"] = "sqlite"
    return row


# ─── SQLITE LOOKUP HELPERS ───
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

    column_names = _parse_column_names(table_obj.get("sql") or "")
    rowids, pages_walked = _remote_find_index_entry_rowids(
        client, object_key, int(index_obj["root_page"]), target, stats=stats
    )

    rows = []
    for rowid in rowids:
        record = _remote_table_lookup_by_rowid(
            client, object_key, int(table_obj["root_page"]), rowid, stats=stats
        )
        if record is not None:
            rows.append(_row_from_record(record, column_names, db_name))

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
            if record is not None:
                rows.append(_row_from_record(record, column_names, db_name))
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
            rows.append(_row_from_record(record, column_names, db_name))
            raw_count = 1

    stats["pages_walked"] = pages_walked
    stats["rowids"] = raw_count
    return rows, stats


def _find_email_index(objects, table_name, preferred_name=None):
    """Find an index on the 'email' column (explicit name preferred, else by SQL)."""
    for obj in objects:
        if obj["type"] != "index" or obj.get("table_name") != table_name:
            continue
        if preferred_name and obj["name"] == preferred_name:
            sql = (obj.get("sql") or "").lower()
            if "email" in sql or not sql:
                return obj
            # even if SQL doesn't mention it, trust the configured name
            return obj
    for obj in objects:
        if obj["type"] != "index" or obj.get("table_name") != table_name:
            continue
        sql = obj.get("sql") or ""
        m = re.search(
            r'\bON\s+(?:[\"\[]?[\w]+[\"\]]?)\s*\(\s*(?:"([^"]+)"|\[([^\]]+)\]|([A-Za-z_][A-Za-z0-9_]*))',
            sql, flags=re.IGNORECASE,
        )
        if not m:
            continue
        col = next((c for c in m.groups() if c), None)
        if col and col.lower() in ("email", "email_address", "mail", "e_mail"):
            return obj
    return None


def _lookup_by_email_in_db(client, db_name: str, db_config: dict, target: str):
    """Look up rows by email in a SQLite DB — uses email index if present,
    else falls back to full table scan via index over known email column."""
    object_key = db_config["object_key"]
    stats = {"remote_page_reads": 0, "cache_hits": 0, "db": db_name, "strategy": None}

    objects = _remote_schema_objects(client, object_key)
    table_name = db_config["table"]
    table_obj = next((o for o in objects if o["type"] == "table"
                      and o["name"] == table_name), None)
    if not table_obj or not isinstance(table_obj.get("root_page"), int) or table_obj["root_page"] < 2:
        raise ValueError(f"{db_name}: table '{table_name}' not found")

    column_names = _parse_column_names(table_obj.get("sql") or "")
    lower_cols = [c.lower() for c in column_names]
    email_col_idx = None
    for cand in ("email", "email_address", "mail", "e_mail"):
        if cand in lower_cols:
            email_col_idx = lower_cols.index(cand)
            break
    if email_col_idx is None:
        raise ValueError(f"{db_name}: no email column in table")

    email_idx = _find_email_index(objects, table_name, db_config.get("email_index"))
    rows = []
    pages_walked = 0

    if email_idx and isinstance(email_idx.get("root_page"), int) and email_idx["root_page"] >= 2:
        stats["strategy"] = "email_index"
        rowids, pages_walked = _remote_find_index_entry_rowids(
            client, object_key, int(email_idx["root_page"]), target, stats=stats
        )
        for rowid in rowids:
            record = _remote_table_lookup_by_rowid(
                client, object_key, int(table_obj["root_page"]), rowid, stats=stats
            )
            if record is not None:
                rows.append(_row_from_record(record, column_names, db_name))
    else:
        # Fallback: full table scan (bounded) matching email column value
        stats["strategy"] = "table_scan"
        root_page = int(table_obj["root_page"])
        stack = [root_page]
        visited = set()
        scanned_pages = 0
        max_scan_pages = 20000
        while stack and scanned_pages < max_scan_pages:
            pn = stack.pop()
            if pn in visited:
                continue
            visited.add(pn)
            scanned_pages += 1
            page = _remote_sqlite_page(client, object_key, pn, stats)
            ptype = page[0]
            if ptype == 0x05:
                count = int.from_bytes(page[3:5], "big")
                right_child = int.from_bytes(page[8:12], "big")
                for i in range(count):
                    offset = int.from_bytes(page[12 + 2 * i:14 + 2 * i], "big")
                    child = int.from_bytes(page[offset:offset + 4], "big")
                    stack.append(child)
                stack.append(right_child)
            elif ptype == 0x0D:
                count = int.from_bytes(page[3:5], "big")
                usable = 4096 - page[20]
                for i in range(count):
                    offset = int.from_bytes(page[8 + 2 * i:10 + 2 * i], "big")
                    payload_size, pos = _sqlite_varint(page, offset)
                    try:
                        if payload_size <= usable - 35 and pos + payload_size <= 4096:
                            record = _sqlite_record(page[pos:pos + payload_size])
                        else:
                            record = _remote_read_overflow_record(
                                client, object_key, page, pos, payload_size, usable, stats
                            )
                    except Exception:
                        continue
                    if record and email_col_idx < len(record):
                        val = record[email_col_idx]
                        if isinstance(val, str) and val.strip().lower() == target.lower():
                            rows.append(_row_from_record(record, column_names, db_name))
        pages_walked = scanned_pages

    stats["pages_walked"] = pages_walked
    stats["rowids"] = len(rows)
    return rows, stats


# ─── PARQUET HELPERS ───
def _s3fs_filesystem():
    """Create s3fs filesystem pointing to HuggingFace S3 endpoint."""
    import s3fs
    return s3fs.S3FileSystem(
        key=ACCESS_KEY,
        secret=SECRET_KEY,
        client_kwargs={
            "endpoint_url": ENDPOINT_URL,
            "region_name": "us-east-1",
        },
        config_kwargs={
            "s3": {"addressing_style": "path"},
            "retries": {"max_attempts": 2},
        },
    )


def _read_parquet_file(fs, object_key: str):
    """Read a Parquet file from S3 via s3fs + pyarrow."""
    import pyarrow.parquet as pq
    path = f"{BUCKET_NAME}/{object_key}"
    with fs.open(path, "rb") as f:
        table = pq.read_table(f)
    return table


def _search_parquet_table(table, target: str, search_columns: list[str]):
    """Search a pyarrow Table for target value in any of search_columns."""
    import pyarrow.compute as pc
    column_names = [c for c in table.column_names]
    matched_columns = [c for c in column_names if c.lower() in [s.lower() for s in search_columns]]
    if not matched_columns:
        matched_columns = [c for c in column_names if str(table.schema.field(c).type) == "string"]
        if not matched_columns:
            return []

    mask = None
    for col in matched_columns:
        try:
            col_data = table.column(col)
            cond = pc.equal(pc.cast(col_data, "string"), target)
            mask = cond if mask is None else pc.or_(mask, cond)
        except Exception:
            continue
    if mask is None:
        return []

    filtered = table.filter(mask)
    if filtered.num_rows == 0:
        return []

    return filtered.to_pylist()


def _lookup_in_parquet_dataset(fs, dataset_name: str, dataset_config: dict, target: str):
    """Search across all parquet files in a dataset."""
    stats = {"files_read": 0, "rows_matched": 0, "dataset": dataset_name}
    rows = []
    errors = []

    for object_key in dataset_config["keys"]:
        try:
            table = _read_parquet_file(fs, object_key)
            stats["files_read"] += 1
            matched = _search_parquet_table(table, target, dataset_config["search_columns"])
            for r in matched:
                r["source_file"] = object_key
                r["source_dataset"] = dataset_name
                r["source_type"] = "parquet"
            rows.extend(matched)
            stats["rows_matched"] += len(matched)
        except Exception as exc:
            errors.append({"file": object_key, "error": str(exc)})
            logger.warning(f"parquet {object_key} failed: {exc}")

    return rows, stats, errors


# ─── ROUTES ───
@app.get("/")
def home():
    return {
        "name": "AllIndiaDB Bucket API",
        "version": "2.1.0",
        "mode": "multi-source: SQLite + Parquet, indexed lookup (number/id/email)",
        "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "parquet_datasets": {k: v["keys"] for k, v in PARQUET_DATASETS.items()},
        "endpoints": {
            "dashboard": "/dashboard",
            "docs": "/docs",
            "health": "/health",
            "lookup_phone": "/db/lookup?number=9876543210 (requires X-API-Key)",
            "lookup_id": "/db/lookup-id?id=12345 (requires X-API-Key)",
            "lookup_aadhar": "/db/lookup-aadhar?aadhar=123412341234 (requires X-API-Key)",
            "lookup_email": "/db/lookup-email?email=x@y.com (requires X-API-Key)",
            "lookup_all": "/db/lookup-all?value=X (requires X-API-Key)",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "bucket": BUCKET_NAME,
        "sqlite_databases": list(SQLITE_DATABASES.keys()),
        "parquet_datasets": list(PARQUET_DATASETS.keys()),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


# ─── DEMO DB ───
import sqlite3
DEMO_DB = sqlite3.connect(":memory:", check_same_thread=False)
DEMO_DB.row_factory = sqlite3.Row
DEMO_DB.execute("""
    CREATE TABLE demo_records (
        test_number TEXT PRIMARY KEY, name TEXT NOT NULL,
        father_name TEXT NOT NULL, address TEXT NOT NULL,
        alternate TEXT NOT NULL, record_type TEXT NOT NULL
    )
""")
DEMO_DB.executemany(
    "INSERT INTO demo_records VALUES (?, ?, ?, ?, ?, ?)",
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
        "SELECT name, father_name, address, alternate, record_type FROM demo_records WHERE test_number = ?",
        (cleaned,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="No fictional demo record for this test number")
    return {"success": True, "mode": "demo_only", "search_value": cleaned, "data": dict(row)}


# ─── METADATA ROUTES ───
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
        return {
            "success": True, "bucket": BUCKET_NAME, "object": OBJECT_KEY,
            "bytes_received": len(header), "is_sqlite": is_sqlite,
            "request_latency_ms": elapsed_ms,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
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
    """List all parquet files + their sizes + columns + row counts."""
    require_api_key(x_api_key)
    try:
        client = s3_client()
        fs = _s3fs_filesystem()
        result = {}
        for dataset_name, cfg in PARQUET_DATASETS.items():
            files = []
            for object_key in cfg["keys"]:
                try:
                    head = client.head_object(Bucket=BUCKET_NAME, Key=object_key)
                    import pyarrow.parquet as pq
                    path = f"{BUCKET_NAME}/{object_key}"
                    with fs.open(path, "rb") as f:
                        pf = pq.ParquetFile(f)
                        schema = [{"name": fld.name, "type": str(fld.type)} for fld in pf.schema_arrow]
                        num_rows = pf.metadata.num_rows
                        num_row_groups = pf.metadata.num_row_groups
                    files.append({
                        "key": object_key,
                        "size_bytes": head.get("ContentLength"),
                        "last_modified": head["LastModified"].isoformat() if head.get("LastModified") else None,
                        "num_rows": num_rows,
                        "num_row_groups": num_row_groups,
                        "columns": schema,
                    })
                except Exception as exc:
                    files.append({"key": object_key, "error": str(exc)})
            result[dataset_name] = {"search_columns": cfg["search_columns"], "files": files}
        return {"success": True, "bucket": BUCKET_NAME, "datasets": result}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Parquet listing failed: {exc}")


# ─── LOOKUP BY NUMBER (all SQLite + parquet phone + parquet aadhar if 12-16 digits) ───
@app.get("/db/lookup")
async def db_lookup(number: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = number.strip()
    if not target or len(target) > 32 or not target.isdigit():
        raise HTTPException(status_code=400, detail="Enter a numeric value up to 32 digits")

    started = time.perf_counter()
    is_aadhar = 12 <= len(target) <= 16

    def _sync_worker():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES) + 2) as pool:
            futures = {}
            for name, cfg in SQLITE_DATABASES.items():
                futures[pool.submit(_lookup_by_number_in_db, client, name, cfg, target)] = ("sqlite", name)
            futures[pool.submit(_lookup_in_parquet_dataset, fs, "idx_phone",
                                 PARQUET_DATASETS["idx_phone"], target)] = ("parquet", "idx_phone")
            if is_aadhar:
                futures[pool.submit(_lookup_in_parquet_dataset, fs, "idx_aadhar",
                                     PARQUET_DATASETS["idx_aadhar"], target)] = ("parquet", "idx_aadhar")
            for fut in concurrent.futures.as_completed(futures):
                kind, name = futures[fut]
                try:
                    res = fut.result()
                    if kind == "sqlite":
                        rows, stats = res
                        results.extend(rows)
                        stats_all[name] = stats
                    else:
                        rows, stats, errs = res
                        results.extend(rows)
                        stats_all[name] = stats
                        if errs:
                            errors.extend([{"source": name, "type": "parquet", **e} for e in errs])
                except Exception as exc:
                    errors.append({"source": name, "type": kind, "error": str(exc)})

        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        logger.exception("multi-source number lookup crashed")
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
        "count": len(rows),
        "search_type": "aadhar_or_phone" if is_aadhar else "phone",
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors,
        "stats": stats_all,
        "data": rows,
    }


# ─── LOOKUP BY ID (all SQLite) ───
@app.get("/db/lookup-id")
async def db_lookup_id(id: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = id.strip()
    if not target or len(target) > 32:
        raise HTTPException(status_code=400, detail="Enter a valid ID up to 32 characters")

    started = time.perf_counter()

    def _sync_worker():
        client = s3_client()
        results, errors, stats_all = [], [], {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES)) as pool:
            futures = {
                pool.submit(_lookup_by_id_in_db, client, name, cfg, target): name
                for name, cfg in SQLITE_DATABASES.items()
            }
            for fut in concurrent.futures.as_completed(futures):
                name = futures[fut]
                try:
                    rows, stats = fut.result()
                    results.extend(rows)
                    stats_all[name] = stats
                except Exception as exc:
                    errors.append({"source": name, "type": "sqlite", "error": str(exc)})
        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")

    by_source = {}
    for row in rows:
        src = row.get("source_db", "unknown")
        by_source.setdefault(src, []).append(row)

    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found successfully" if rows else "No records found",
        "count": len(rows),
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors,
        "stats": stats_all,
        "data": rows,
    }


# ─── LOOKUP BY EMAIL (all SQLite email index/scan + parquet email) ───
@app.get("/db/lookup-email")
async def db_lookup_email(email: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = email.strip()
    if not target or "@" not in target or len(target) > 254:
        raise HTTPException(status_code=400, detail="Enter a valid email address")

    started = time.perf_counter()

    def _sync_worker():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES) + 1) as pool:
            futures = {}
            for name, cfg in SQLITE_DATABASES.items():
                futures[pool.submit(_lookup_by_email_in_db, client, name, cfg, target)] = ("sqlite", name)
            futures[pool.submit(_lookup_in_parquet_dataset, fs, "userdata_email",
                                 PARQUET_DATASETS["userdata_email"], target)] = ("parquet", "userdata_email")
            for fut in concurrent.futures.as_completed(futures):
                kind, name = futures[fut]
                try:
                    res = fut.result()
                    if kind == "sqlite":
                        rows, stats = res
                        results.extend(rows)
                        stats_all[name] = stats
                    else:
                        rows, stats, errs = res
                        results.extend(rows)
                        stats_all[name] = stats
                        if errs:
                            errors.extend([{"source": name, "type": "parquet", **e} for e in errs])
                except Exception as exc:
                    errors.append({"source": name, "type": kind, "error": str(exc)})

        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Email lookup failed: {exc}")

    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)

    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found" if rows else "No records found",
        "count": len(rows),
        "search_type": "email",
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors,
        "stats": stats_all,
        "data": rows,
    }


# ─── LOOKUP BY AADHAR (parquet only) ───
@app.get("/db/lookup-aadhar")
async def db_lookup_aadhar(aadhar: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = re.sub(r"\s+", "", aadhar.strip())
    if not target or not target.isdigit() or not (12 <= len(target) <= 16):
        raise HTTPException(status_code=400, detail="Aadhar must be 12-16 digits")

    started = time.perf_counter()

    def _sync_worker():
        fs = _s3fs_filesystem()
        return _lookup_in_parquet_dataset(fs, "idx_aadhar", PARQUET_DATASETS["idx_aadhar"], target)

    try:
        rows, stats, errs = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Aadhar lookup failed: {exc}")

    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found" if rows else "No records found",
        "count": len(rows),
        "search_type": "aadhar",
        "stats": stats,
        "errors": errs,
        "data": rows,
    }


# ─── LOOKUP-ALL (auto-detect: number / aadhar / email) ───
@app.get("/db/lookup-all")
async def db_lookup_all(value: str, x_api_key: str | None = Header(default=None)):
    require_api_key(x_api_key)
    target = value.strip()
    if not target or len(target) > 254:
        raise HTTPException(status_code=400, detail="Invalid search value")

    is_digits = target.isdigit()
    is_email = "@" in target
    is_aadhar = is_digits and 12 <= len(target) <= 16

    started = time.perf_counter()

    def _sync_worker():
        client = s3_client()
        fs = _s3fs_filesystem()
        results, errors, stats_all = [], [], {}

        if is_email:
            # SQLite email (both DBs) + parquet email
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES) + 1) as pool:
                futures = {}
                for name, cfg in SQLITE_DATABASES.items():
                    futures[pool.submit(_lookup_by_email_in_db, client, name, cfg, target)] = ("sqlite", name)
                futures[pool.submit(_lookup_in_parquet_dataset, fs, "userdata_email",
                                     PARQUET_DATASETS["userdata_email"], target)] = ("parquet", "userdata_email")
                for fut in concurrent.futures.as_completed(futures):
                    kind, name = futures[fut]
                    try:
                        res = fut.result()
                        if kind == "sqlite":
                            rows, stats = res
                            results.extend(rows)
                            stats_all[name] = stats
                        else:
                            rows, stats, errs = res
                            results.extend(rows)
                            stats_all[name] = stats
                            if errs:
                                errors.extend([{"source": name, "type": "parquet", **e} for e in errs])
                    except Exception as exc:
                        errors.append({"source": name, "type": kind, "error": str(exc)})

        elif is_digits:
            # SQLite by number + parquet phone + parquet aadhar (if 12+ digits)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(SQLITE_DATABASES) + 2) as pool:
                futures = {}
                for name, cfg in SQLITE_DATABASES.items():
                    futures[pool.submit(_lookup_by_number_in_db, client, name, cfg, target)] = ("sqlite", name)
                futures[pool.submit(_lookup_in_parquet_dataset, fs, "idx_phone",
                                     PARQUET_DATASETS["idx_phone"], target)] = ("parquet", "idx_phone")
                if is_aadhar:
                    futures[pool.submit(_lookup_in_parquet_dataset, fs, "idx_aadhar",
                                         PARQUET_DATASETS["idx_aadhar"], target)] = ("parquet", "idx_aadhar")
                for fut in concurrent.futures.as_completed(futures):
                    kind, name = futures[fut]
                    try:
                        res = fut.result()
                        if kind == "sqlite":
                            rows, stats = res
                            results.extend(rows)
                            stats_all[name] = stats
                        else:
                            rows, stats, errs = res
                            results.extend(rows)
                            stats_all[name] = stats
                            if errs:
                                errors.extend([{"source": name, "type": "parquet", **e} for e in errs])
                    except Exception as exc:
                        errors.append({"source": name, "type": kind, "error": str(exc)})

        else:
            # Plain text — try email parquet only
            try:
                rows, stats, errs = _lookup_in_parquet_dataset(
                    fs, "userdata_email", PARQUET_DATASETS["userdata_email"], target)
                results.extend(rows)
                stats_all["userdata_email"] = stats
                if errs:
                    errors.extend([{"source": "userdata_email", "type": "parquet", **e} for e in errs])
            except Exception as exc:
                errors.append({"source": "userdata_email", "type": "parquet", "error": str(exc)})

        return results, errors, stats_all

    try:
        rows, errors, stats_all = await asyncio.get_event_loop().run_in_executor(None, _sync_worker)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lookup failed: {exc}")

    by_source = {}
    for row in rows:
        src = row.get("source_db") or row.get("source_dataset") or row.get("source_file") or "unknown"
        by_source.setdefault(src, []).append(row)

    search_type = "email" if is_email else ("aadhar_or_phone" if is_aadhar else ("phone" if is_digits else "text"))
    return {
        "status": "success" if rows else "not_found",
        "success": bool(rows),
        "message": "Records found" if rows else "No records found",
        "count": len(rows),
        "search_type": search_type,
        "sources": {s: len(r) for s, r in by_source.items()},
        "errors": errors,
        "stats": stats_all,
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
main{{max-width:960px;margin:32px auto;padding:18px}}.top{{display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap}}
h1{{margin:0;font-size:25px}}.muted{{color:#9db0c9}}.panel,.card{{background:#101f33;border:1px solid #263b56;border-radius:16px;padding:18px}}
.panel{{margin:20px 0}}.row{{display:flex;gap:10px;flex-wrap:wrap}}input{{flex:1;min-width:190px;background:#07111f;color:white;border:1px solid #36506e;border-radius:10px;padding:12px}}
button{{background:#2385f5;color:white;border:0;border-radius:10px;padding:12px 17px;font-weight:700;cursor:pointer}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.label{{color:#9db0c9;font-size:13px}}.value{{font-size:22px;font-weight:700;margin-top:8px;overflow-wrap:anywhere}}
#message{{margin-top:12px;color:#9db0c9}}.ok{{color:#54e0a0}}.bad{{color:#ff8585}}
pre{{background:#07111f;border:1px solid #263b56;border-radius:10px;padding:12px;overflow:auto;max-height:500px;font-size:12px}}
footer{{margin-top:18px;color:#8297b3;font-size:13px}}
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
<div class="label" style="margin-bottom:10px">Unified Lookup (all sources)</div>
<div class="row" style="margin-bottom:10px"><input id="anySearch" placeholder="Phone / Aadhar / Email / ID"><button onclick="lookupAll()">Search All</button></div>
<div class="row" style="margin-bottom:10px"><input id="numSearch" placeholder="Mobile number (SQLite + parquet phone)"><button onclick="lookupNumber()">Find by Number</button></div>
<div class="row" style="margin-bottom:10px"><input id="aadharSearch" placeholder="Aadhar number (parquet)"><button onclick="lookupAadhar()">Find by Aadhar</button></div>
<div class="row" style="margin-bottom:10px"><input id="emailSearch" placeholder="Email (SQLite + parquet)"><button onclick="lookupEmail()">Find by Email</button></div>
<div class="row"><input id="idSearch" placeholder="ID (SQLite)"><button onclick="lookupId()">Find by ID</button></div>
<pre id="lookupResult" style="margin-top:12px;display:none"></pre>
</section>
<footer>Read-only. Lookup uses indexed range reads (SQLite) and parquet footer+row-group reads.</footer></main>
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
function show(d){{const el=document.getElementById('lookupResult');el.style.display='block';el.textContent=JSON.stringify(d,null,2)}}
async function call(url){{const k=sessionStorage.getItem('allindiadb_api_key');if(!k){{msg('API key required',false);return}}
try{{const r=await fetch(url,{{headers:{{'X-API-Key':k}}}});const d=await r.json();show(d)}}catch(e){{show({{error:e.message}})}}}}
function lookupAll(){{const v=document.getElementById('anySearch').value.trim();if(!v)return;call('/db/lookup-all?value='+encodeURIComponent(v))}}
function lookupNumber(){{const v=document.getElementById('numSearch').value.trim();if(!v)return;call('/db/lookup?number='+encodeURIComponent(v))}}
function lookupAadhar(){{const v=document.getElementById('aadharSearch').value.trim();if(!v)return;call('/db/lookup-aadhar?aadhar='+encodeURIComponent(v))}}
function lookupEmail(){{const v=document.getElementById('emailSearch').value.trim();if(!v)return;call('/db/lookup-email?email='+encodeURIComponent(v))}}
function lookupId(){{const v=document.getElementById('idSearch').value.trim();if(!v)return;call('/db/lookup-id?id='+encodeURIComponent(v))}}
document.getElementById('key').value=sessionStorage.getItem('allindiadb_api_key')||'';
</script></body></html>""")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))