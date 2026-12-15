import json
import logging
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .pipeline import ALL_MODELS, MODEL_LABELS, process

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("stt")

DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
JOBS_DIR = DATA_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL") or os.getenv("WHISPER_MODEL") or "qwen3-asr-1.7b"
ALLOWED_MODELS = ALL_MODELS

app = FastAPI(title="Speech-to-Text with Speaker Diarization")
jobs: dict[str, dict] = {}
lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=1)  # one job at a time (CPU/RAM heavy)


def _save(job):
    meta = {k: v for k, v in job.items() if k != "result"}
    (JOBS_DIR / job["id"] / "job.json").write_text(json.dumps(meta))


def update(job_id, **kw):
    with lock:
        jobs[job_id].update(kw)
        _save(jobs[job_id])


def _load_existing():
    for d in JOBS_DIR.iterdir():
        try:
            job = json.loads((d / "job.json").read_text())
        except Exception:
            continue
        if job["status"] in ("queued", "processing"):
            job.update(status="error", message="Interrupted by server restart")
        res = d / "result.json"
        if res.exists():
            job["result"] = json.loads(res.read_text())
        jobs[job["id"]] = job


_load_existing()


def run_job(job_id):
    job = jobs[job_id]
    update(job_id, status="processing", started=time.time())
    try:
        result = process(
            job["media_path"], str(JOBS_DIR / job_id), job["model"],
            job["language"] or None, job["num_speakers"],
            script=job.get("script", ""),
            cb=lambda p, m: update(job_id, progress=round(p, 3), message=m),
        )
        (JOBS_DIR / job_id / "result.json").write_text(json.dumps(result, ensure_ascii=False))
        with lock:
            jobs[job_id]["result"] = result
        update(job_id, status="done", progress=1.0, message="Done", finished=time.time())
    except Exception as e:  # noqa: BLE001
        log.exception("Job %s failed", job_id)
        update(job_id, status="error", message=str(e))


@app.post("/api/jobs")
def create_job(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    language: str = Form(""),
    num_speakers: str = Form(""),
    script: str = Form(""),
):
    if model not in ALLOWED_MODELS:
        raise HTTPException(400, f"model must be one of {ALLOWED_MODELS}")
    if script not in ("", "hk", "s"):
        raise HTTPException(400, "script must be '', 'hk', or 's'")
    try:
        n_spk = int(num_speakers) if num_speakers.strip() else None
    except ValueError:
        raise HTTPException(400, "num_speakers must be an integer")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    ext = Path(file.filename or "").suffix[:10]
    media_path = job_dir / f"media{ext}"
    with media_path.open("wb") as f:
        shutil.copyfileobj(file.file, f, length=1024 * 1024)

    job = {
        "id": job_id, "filename": file.filename, "content_type": file.content_type,
        "media_path": str(media_path), "model": model, "language": language.strip(),
        "num_speakers": n_spk, "script": script, "status": "queued", "progress": 0.0,
        "message": "Queued", "created": time.time(),
    }
    with lock:
        jobs[job_id] = job
        _save(job)
    executor.submit(run_job, job_id)
    return {"id": job_id}


@app.get("/api/jobs")
def list_jobs():
    with lock:
        items = [{k: j.get(k) for k in ("id", "filename", "status", "created", "model")}
                 for j in jobs.values()]
    return sorted(items, key=lambda j: j["created"] or 0, reverse=True)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        return {k: v for k, v in job.items() if k != "media_path"}


@app.get("/api/jobs/{job_id}/media")
def get_media(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return FileResponse(job["media_path"], media_type=job.get("content_type") or None)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    with lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        if job["status"] in ("queued", "processing"):
            raise HTTPException(409, "Job is still running")
        jobs.pop(job_id)
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    return {"ok": True}


@app.get("/api/config")
def config():
    return {
        "default_model": DEFAULT_MODEL,
        "models": ALLOWED_MODELS,
        "model_labels": MODEL_LABELS,
    }


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
