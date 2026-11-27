# Test Database API

FastAPI service that searches only clearly marked synthetic test rows in the public Hugging Face bucket:

https://huggingface.co/buckets/Anandsinghsarkar/Indaindb

Bucket URI: `hf://buckets/Anandsinghsarkar/Indaindb`

## Synthetic-data guard

A row is indexed only if:
- `name` starts with `Dummy User `
- `email` ends with `@example.invalid`
- `phone` is numeric and starts with `000`

The API accepts only 10-digit test numbers beginning with `000`. Keep these checks enabled and do not use this endpoint to search real people's personal information.

## Endpoints

- `GET /` — service information
- `GET /health` — Render health check
- `GET /api/status` — bucket URI, indexed parts and records
- `GET /api/search?number=0000000001` — all matching synthetic records across the bucket parts
- `POST /api/reload` — manually refresh the bucket index
- `GET /docs` — interactive API docs

## Performance

At startup, the app lists the bucket and reads every root-level `*.parquet.csv` file concurrently, then builds an in-memory phone-number index. Lookups use that index. The index refreshes every 300 seconds; use `POST /api/reload` after changing bucket contents.

The `.parquet.csv` files are CSV sidecars, not binary Parquet files.

## Render deployment

Connect `Xcyberking/test-database` on branch `main` as a Render Web Service.

- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- No HF token is needed while the bucket remains public.
- `render.yaml` sets `HF_BUCKET_URI` to the new `Indaindb` bucket.

After deployment, check `/health`, `/api/status`, and `/api/search?number=0000000001`. Render free services may sleep when idle, so the first request after inactivity can be slower.
