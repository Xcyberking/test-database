import asyncio
import csv
import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from huggingface_hub import HfFileSystem
from starlette.concurrency import run_in_threadpool

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("test-database-api")

BUCKET_URI = os.getenv(
    "HF_BUCKET_URI",
    "hf://buckets/Anandsinghsarkar/xIndaindbapi",
)
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "300"))
MAX_WORKERS = int(os.getenv("BUCKET_READ_WORKERS", "12"))

_index: dict[str, list[dict[str, str]]] = {}
_parts_loaded = 0
_records_indexed = 0
_last_refresh = 0.0
_last_refresh_iso: str | None = None
_refresh_lock = asyncio.Lock()


def _is_synthetic_record(row: dict[str, str]) -> bool:
    """Allow only the clearly-marked synthetic test rows in this public API."""
    name = (row.get("name") or "").strip()
    email = (row.get("email") or "").strip().lower()
    phone = (row.get("phone") or "").strip()
    return (
        name.startswith("Dummy User ")
        and email.endswith("@example.invalid")
        and phone.isdigit()
        and phone.startswith("000")
    )


def _load_bucket_index() -> tuple[dict[str, list[dict[str, str]]], int, int]:
    fs = HfFileSystem(token=False)
    entries = fs.ls(BUCKET_URI, detail=True)

    csv_paths: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            path = str(entry.get("name") or entry.get("path") or "")
            kind = entry.get("type", "file")
        else:
            path = str(entry)
            kind = "file"
        if kind == "file" and path.endswith(".parquet.csv"):
            csv_paths.append(path)

    if not csv_paths:
        raise RuntimeError(f"No .parquet.csv parts found in {BUCKET_URI}")

    def read_part(path: str) -> tuple[str, list[dict[str, str]]]:
        rows: list[dict[str, str]] = []
        # Buckets contain CSV sidecars (not binary Parquet files).
        with fs.open(path, "rb") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            for row in csv.DictReader(text):
                if _is_synthetic_record(row):
                    # Keep the source part so every matching part is visible.
                    row["source_part"] = path.rsplit("/", 1)[-1]
                    rows.append(row)
        return path, rows

    index: dict[str, list[dict[str, str]]] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for _path, rows in pool.map(read_part, csv_paths):
            for row in rows:
                number = row["phone"].strip()
                index.setdefault(number, []).append(row)

    record_count = sum(len(rows) for rows in index.values())
    return index, len(csv_paths), record_count


async def refresh_index(force: bool = False) -> None:
    global _index, _parts_loaded, _records_indexed, _last_refresh, _last_refresh_iso

    now = time.monotonic()
    if not force and _index and now - _last_refresh < CACHE_TTL_SECONDS:
        return

    async with _refresh_lock:
        now = time.monotonic()
        if not force and _index and now - _last_refresh < CACHE_TTL_SECONDS:
            return

        new_index, parts, records = await run_in_threadpool(_load_bucket_index)
        _index = new_index
        _parts_loaded = parts
        _records_indexed = records
        _last_refresh = time.monotonic()
        _last_refresh_iso = datetime.now(timezone.utc).isoformat()
        logger.info("Indexed %s synthetic rows from %s bucket parts", records, parts)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await refresh_index(force=True)
    yield


app = FastAPI(
    title="Test Database API",
    description=(
        "Fast number lookup over explicitly synthetic records in a public "
        "Hugging Face bucket. Only Dummy User / example.invalid rows are indexed."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def home() -> dict[str, Any]:
    return {
        "name": "Test Database API",
        "status": "online",
        "database": "public Hugging Face synthetic test bucket",
        "lookup": "/api/search?number=0000000001",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if _index else "loading",
        "parts_loaded": _parts_loaded,
        "synthetic_records_indexed": _records_indexed,
        "last_refresh": _last_refresh_iso,
    }


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    await refresh_index()
    return {
        "success": True,
        "bucket": BUCKET_URI,
        "parts_loaded": _parts_loaded,
        "synthetic_records_indexed": _records_indexed,
        "unique_numbers": len(_index),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "last_refresh": _last_refresh_iso,
    }


@app.get("/api/search")
async def search_number(
    number: str = Query(
        ...,
        min_length=10,
        max_length=10,
        pattern=r"^000[0-9]{7}$",
        description="Synthetic test phone number, e.g. 0000000001",
    )
) -> dict[str, Any]:
    # Re-check the bucket listing periodically so newly added parts are picked up.
    try:
        await refresh_index()
    except Exception:
        logger.exception("Bucket refresh failed")
        if not _index:
            raise HTTPException(
                status_code=503,
                detail="The public test bucket is temporarily unavailable.",
            )

    matches = _index.get(number, [])
    return {
        "success": True,
        "found": bool(matches),
        "number": number,
        "total_matches": len(matches),
        "parts_searched": _parts_loaded,
        "results": matches,
        "database": "synthetic-test-data-only",
    }


@app.post("/api/reload")
async def reload_bucket() -> dict[str, Any]:
    """Manually rebuild the in-memory index after bucket changes."""
    try:
        await refresh_index(force=True)
    except Exception as exc:
        logger.exception("Manual bucket reload failed")
        raise HTTPException(status_code=503, detail="Bucket reload failed.") from exc
    return {
        "success": True,
        "parts_loaded": _parts_loaded,
        "synthetic_records_indexed": _records_indexed,
        "last_refresh": _last_refresh_iso,
    }
