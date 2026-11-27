# Test Database API — Parquet edition

FastAPI service for the Hugging Face bucket:

- Bucket: https://huggingface.co/buckets/Anandsinghsarkar/Indaindb
- URI: `hf://buckets/Anandsinghsarkar/Indaindb`

## Expected Parquet schema

Each searchable Parquet file must contain these columns:

`id, name, phone, email, city, state, pincode, record_type`

## Synthetic-data-only protection

This is a test-data API, not a people-search service. A row is returned only when all of these markers match:

- `name` starts with `Dummy User `
- `email` ends with `@example.invalid`
- `phone` contains exactly 10 digits and starts with `000`
- `record_type` is `dummy`, `test`, or `synthetic`

The request parameter also accepts only a 10-digit number starting with `000`. Do not remove these restrictions or use this service for real people's records.

## Memory and performance

- Parquet is read in bounded Arrow batches; the whole bucket is not loaded into RAM.
- Only queried test numbers are cached, for `CACHE_TTL_SECONDS`.
- Each uncached lookup scans compatible Parquet parts. For very large buckets this can take a long time and consume significant bandwidth; a free Render instance may time out or run out of resources.
- Results are capped by `MAX_RESULTS` (default 100).
- Files with a different schema are skipped. SQLite and other file formats are ignored.

## Render settings

- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- `HF_BUCKET_URI=hf://buckets/Anandsinghsarkar/Indaindb`
- Public bucket: no HF token is needed. If made private, configure a read-only HF token as a secret and update the filesystem authentication before deploying.

## Endpoints

- `GET /` — service information
- `GET /health` — health check
- `GET /api/status` — Parquet file count and cache information
- `GET /api/search?number=0000000001` — synthetic test lookup
- `POST /api/reload` — clear cached test lookups
- `GET /docs` — interactive API docs

The app does not scan the bucket at startup. The first uncached search starts the scan.
