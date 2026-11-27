import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query
from huggingface_hub import HfFileSystem
from starlette.concurrency import run_in_threadpool

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("test-database-api")

BUCKET_URI = os.getenv("HF_BUCKET_URI", "hf://buckets/Anandsinghsarkar/Indaindb")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "300"))
BATCH_SIZE = int(os.getenv("PARQUET_BATCH_SIZE", "8192"))
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "100"))
REQUIRED_COLUMNS = [
    "id", "name", "phone", "email", "city", "state", "pincode", "record_type"
]

# Cache only queried synthetic test numbers; never load the entire bucket into RAM.
_query_cache: dict[str, tuple[float, list[dict[str, Any]], int]] = {}
_last_scan_iso: str | None = None
_last_error: str | None = None
_scan_lock = asyncio.Lock()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _is_synthetic(row: dict[str, Any]) -> bool:
    """Strict allow-list: only clearly labelled synthetic test records."""
    name = _text(row.get("name"))
    email = _text(row.get("email")).lower()
    phone = _text(row.get("phone"))
    record_type = _text(row.get("record_type")).lower()
    return (
        name.startswith("Dummy User ")
        and email.endswith("@example.invalid")
        and phone.isdigit()
        and phone.startswith("000")
        and record_type in {"dummy", "test", "synthetic"}
    )


def _list_parquet_files(fs: HfFileSystem) -> list[str]:
    entries = fs.ls(BUCKET_URI, detail=True)
    paths: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            path = str(entry.get("name") or entry.get("path") or "")
            kind = entry.get("type", "file")
        else:
            path, kind = str(entry), "file"
        if kind == "file" and path.lower().endswith(".parquet"):
            paths.append(path)
    return sorted(set(paths))


def _scan_for_number(number: str) -> tuple[list[dict[str, Any]], int]:
    fs = HfFileSystem(token=False)
    parquet_paths = _list_parquet_files(fs)
    if not parquet_paths:
        raise RuntimeError("No Parquet files found in the configured bucket.")

    matches: list[dict[str, Any]] = []
    scanned_parts = 0

    for path in parquet_paths:
        try:
            with fs.open(path, "rb") as source:
                parquet_file = pq.ParquetFile(source)
                available = set(parquet_file.schema_arrow.names)
                if not set(REQUIRED_COLUMNS).issubset(available):
                    logger.info("Skipping Parquet file with a different schema: %s", path)
                    continue

                scanned_parts += 1
                # Bounded batches: do not load a whole multi-GB part or bucket.
                for batch in parquet_file.iter_batches(
                    batch_size=BATCH_SIZE,
                    columns=REQUIRED_COLUMNS,
                    use_threads=False,
                ):
                    rows = batch.to_pylist()
                    for row in rows:
                        if _text(row.get("phone")) == number and _is_synthetic(row):
                            row["source_part"] = path.rsplit("/", 1)[-1]
                            if len(matches) < MAX_RESULTS:
                                matches.append(row)
        except Exception:
            logger.exception("Could not read Parquet part: %s", path)
            # Continue so one malformed or unrelated part does not hide others.
            continue

    return matches, scanned_parts


def _cache_is_fresh(entry: tuple[float, list[dict[str, Any]], int]) -> bool:
    return time.monotonic() - entry[0] < CACHE_TTL_SECONDS


app = FastAPI(
    title="Synthetic Parquet Test API",
    description=(
        "Searches only explicitly labelled synthetic test rows in Parquet files. "
        "Real-person records are not returned."
    ),
    version="2.0.0",
)


@app.get("/")
async def home() -> dict[str, Any]:
    return {
        "name": "Synthetic Parquet Test API",
        "status": "online",
        "bucket": BUCKET_URI,
        "search": "/api/search?number=0000000001",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "format": "parquet",
        "cached_test_numbers": len(_query_cache),
        "last_scan": _last_scan_iso,
    }


@app.get("/api/status")
async def status() -> dict[str, Any]:
    fs = HfFileSystem(token=False)
    try:
        files = _list_parquet_files(fs)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Could not list the configured bucket.") from exc
    return {
        "success": True,
        "bucket": BUCKET_URI,
        "parquet_parts_found": len(files),
        "cached_test_numbers": len(_query_cache),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "batch_size": BATCH_SIZE,
        "max_results_per_query": MAX_RESULTS,
        "last_scan": _last_scan_iso,
        "message": _last_error,
    }


@app.get("/api/search")
async def search_number(
    number: str = Query(
        ...,
        min_length=10,
        max_length=10,
        pattern=r"^000[0-9]{7}$",
        description="Synthetic test number only, e.g. 0000000001",
    )
) -> dict[str, Any]:
    global _last_scan_iso, _last_error

    cached = _query_cache.get(number)
    if cached and _cache_is_fresh(cached):
        results, parts = cached[1], cached[2]
    else:
        async with _scan_lock:
            cached = _query_cache.get(number)
            if cached and _cache_is_fresh(cached):
                results, parts = cached[1], cached[2]
            else:
                try:
                    results, parts = await run_in_threadpool(_scan_for_number, number)
                    _query_cache[number] = (time.monotonic(), results, parts)
                    _last_scan_iso = datetime.now(timezone.utc).isoformat()
                    _last_error = None
                except Exception as exc:
                    _last_error = str(exc)
                    logger.exception("Parquet search failed")
                    raise HTTPException(
                        status_code=503,
                        detail="Parquet search is temporarily unavailable. Check bucket access and file format.",
                    ) from exc

    return {
        "success": True,
        "found": bool(results),
        "number": number,
        "total_matches_returned": len(results),
        "result_limit": MAX_RESULTS,
        "parts_scanned": parts,
        "results": results,
        "database": "synthetic-test-data-only",
        "note": "Only rows matching the strict dummy/test markers are returned.",
    }


@app.post("/api/reload")
async def reload_cache() -> dict[str, Any]:
    _query_cache.clear()
    global _last_scan_iso, _last_error
    _last_scan_iso = None
    _last_error = None
    return {"success": True, "message": "Search cache cleared. Next lookup will scan the Parquet parts."}
