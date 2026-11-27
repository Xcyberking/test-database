# Test Database API

FastAPI service configured for the public Hugging Face bucket:

https://huggingface.co/buckets/Anandsinghsarkar/Indaindb

Bucket URI: `hf://buckets/Anandsinghsarkar/Indaindb`

## Important bucket compatibility note

The current bucket listing contains binary `.parquet` parts and a `users_data.db` database file. This API intentionally does not parse those formats or expose phone-number lookup against that data. The bucket listing did not show the synthetic `.parquet.csv` sidecar files expected by the current safe test-data importer.

The API will start on Render, but search will return HTTP 503 until the bucket contains a separate synthetic-only CSV export.

## Synthetic-data guard

A row is indexed only if:
- `name` starts with `Dummy User `
- `email` ends with `@example.invalid`
- `phone` is numeric and starts with `000`

The endpoint accepts only 10-digit test numbers beginning with `000`. Keep these restrictions enabled.

## Endpoints

- `GET /` — service information
- `GET /health` — Render health check
- `GET /api/status` — bucket URI and index status
- `GET /api/search?number=0000000001` — matching synthetic test rows
- `POST /api/reload` — manually refresh the synthetic CSV index
- `GET /docs` — interactive API docs

## Render

Connect `Xcyberking/test-database` on branch `main`.

- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- No HF token is needed while the bucket remains public.
- `render.yaml` sets `HF_BUCKET_URI` to the new `Indaindb` bucket.

After adding a synthetic-only CSV export, use `POST /api/reload` and check `/api/status`.
