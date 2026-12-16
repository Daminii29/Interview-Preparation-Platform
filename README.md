# PrepVision AI — Standalone Backend

Self-contained single-file Flask backend (`prepvision_backend_standalone.py`) ready to upload to GitHub and deploy to Render.

## Files Included

- `prepvision_backend_standalone.py` — Full backend (SQLite persistence, authentication, question bank, all 6 modules, OpenCV frame analysis, CORS, Bearer tokens, and 15 REST API routes).
- `requirements.txt` — Python dependencies.
- `render.yaml` — Render Blueprint configuration (`gunicorn prepvision_backend_standalone:app`).
- `Procfile` — Process declaration for Render / Railway / Heroku.
- `Dockerfile` — Container build with OpenCV system libraries (`libglib2.0-0`, `libgl1`).
- `.gitignore` — Excludes `*.db`, `__pycache__/`, `.env`, and virtual environments.

## Run Locally

```powershell
pip install -r requirements.txt
python prepvision_backend_standalone.py
```

Runs on `http://127.0.0.1:5051` (health check at `/api/health`).

## Deploy on Render

1. Push all files in this folder to a GitHub repository.
2. Open https://dashboard.render.com → **New** → **Blueprint** (or **Web Service**) and connect that repository.
3. Render builds from `render.yaml` (or use **Docker** runtime with `Dockerfile` if needed for OpenCV system libs).
