# Railway Deployment

This project retains its existing FastAPI application and Render configuration. The added Railway configuration defines the Python build, server start command, health check, and restart policy.

## Deploy

1. Create a Railway project and choose Deploy from GitHub Repo.
2. Select Xcyberking/indiandbapi.
3. Keep the service root directory at the repository root (/).
4. Deploy the main branch.
5. Add the environment variables below in the service Variables tab.
6. Generate a public domain in Settings → Networking.

## Environment variables

| Name | Value |
|---|---|
| HF_S3_ENDPOINT | https://anandsinghsarkar.s3.hf.co |
| HF_BUCKET_NAME | Indaindb |
| HF_OBJECT_KEY | users_data.db |
| AWS_ACCESS_KEY_ID | Hugging Face bucket access key |
| AWS_SECRET_ACCESS_KEY | Hugging Face bucket secret key |
| API_KEY | A long, unique secret API key |
| METADATA_CACHE_TTL | 10 (seconds; optional metadata cache) |

Never commit real credentials to GitHub. Railway provides PORT automatically; do not set it manually.

## Verify

- /health — health check
- /docs — interactive API docs
- / — API information

Protected endpoints continue to require the X-API-Key header. Existing application routes and behavior are unchanged. The app continues to access the configured Hugging Face S3-compatible bucket; no new database or volume is created.
