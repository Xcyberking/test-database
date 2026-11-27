# Test Database API

FastAPI service that searches only clearly-marked synthetic test rows in the public Hugging Face bucket:
https://huggingface.co/buckets/Anandsinghsarkar/xIndaindbapi

## Synthetic-data guard
A row is indexed only if:
- name starts with `Dummy User `
- email ends with `@example.invalid`
- phone is numeric and starts with `000`

The API accepts only 10-digit test numbers beginning with `000`. Do not put real personal data in this bucket or disable these checks.

## Endpoints
- `GET /` — service information
- `GET /health` — Render health check
- `GET /api/status` — indexed parts and records
- `GET /api/search?number=0000000001` — returns every matching synthetic record from all bucket parts
- `POST /api/reload` — manually refresh the bucket index
- `GET /docs` — interactive API docs

## Performance
At startup, the app lists the bucket and reads every root-level `*.parquet.csv` file concurrently, building an in-memory phone-number index. Lookups are then dictionary-based. The index refreshes every 300 seconds; use `POST /api/reload` for an immediate refresh.

The bucket README identifies these files as CSV sidecars, not actual binary Parquet files.

## Render deployment
Connect `Xcyberking/test-database` as a Render Web Service on branch `main`.
- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- No HF token is needed while the bucket remains public.

After deployment, test `/health` and `/api/search?number=0000000001`. Render free services may sleep when idle, so the first request after inactivity may be slower.
