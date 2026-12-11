"""Stateless FastAPI server for Rag Chat. All user data & embeddings stay on the user's local system."""
from contextlib import asynccontextmanager
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import embeddings
from indexer import build_extra_bundle, build_website_bundle
from rag import answer_question, plan_question

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
JOB_TTL_SECONDS = 600

_jobs = {}
_jobs_lock = threading.Lock()


def _is_local_host(host: str | None) -> bool:
    if not host:
        return False
    h = host.strip().lower()
    if h.startswith("["):
        h = h.split("]", 1)[0].lstrip("[")
    else:
        h = h.split(":", 1)[0]
    return h in {"localhost", "127.0.0.1", "::1"}


def is_local_request(request: Request) -> bool:
    """True only when accessed directly on localhost, never when hosted or proxied."""
    xf_host = request.headers.get("x-forwarded-host", "")
    if xf_host and not _is_local_host(xf_host.split(",")[0]):
        return False
    host_hdr = request.headers.get("host", "")
    if not _is_local_host(host_hdr):
        return False
    xf_for = request.headers.get("x-forwarded-for", "")
    if xf_for:
        first_ip = xf_for.split(",")[0].strip()
        if not _is_local_host(first_ip):
            return False
    client_host = request.client.host if request.client else ""
    return _is_local_host(client_host)


def _prune_old_jobs():
    now = time.time()
    stale = [jid for jid, job in _jobs.items() if now - job.get("created_at", now) > JOB_TTL_SECONDS]
    for jid in stale:
        _jobs.pop(jid, None)


def _start_job(fn):
    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _prune_old_jobs()
        _jobs[job_id] = {
            "status": "running",
            "logs": [],
            "result": None,
            "error": None,
            "created_at": time.time(),
        }

    def run():
        def progress(msg):
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["logs"].append(str(msg))
                    if len(_jobs[job_id]["logs"]) > 200:
                        _jobs[job_id]["logs"] = _jobs[job_id]["logs"][-200:]

        try:
            res = fn(progress)
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "done"
                    _jobs[job_id]["result"] = res
        except Exception as exc:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "error"
                    _jobs[job_id]["error"] = str(exc)

    threading.Thread(target=run, daemon=True).start()
    return job_id


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=lambda: embeddings._model(config.TEXT_MODEL), daemon=True).start()
    yield


app = FastAPI(title="Rag Chat", lifespan=lifespan)

_cors_raw = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class IndexRequest(BaseModel):
    url: str
    max_pages: int = Field(default=config.MAX_PAGES, ge=1, le=200)
    use_browser: bool = False


class PlanRequest(BaseModel):
    question: str
    history: list[dict[str, Any]] = Field(default_factory=list)


class AnswerRequest(BaseModel):
    question: str
    plan: dict[str, Any]
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    image_candidates: list[dict[str, Any]] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)
    router_usage: dict[str, Any] = Field(default_factory=dict)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request):
    local = is_local_request(request)
    payload = {
        "is_local": local,
        "default_max_pages": config.MAX_PAGES,
        "top_k_text": config.TOP_K_TEXT,
        "image_candidates": config.IMAGE_CANDIDATES,
    }
    if local:
        payload["api_key_set"] = bool(os.getenv("GROQ_API_KEY"))
        payload["router_model"] = config.ROUTER_MODEL
        payload["answer_model"] = config.ANSWER_MODEL
    return payload


@app.post("/api/index")
def start_index(req: IndexRequest):
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="Website URL is required.")

    def task(progress):
        return build_website_bundle(url, req.max_pages, req.use_browser, progress=progress)

    return {"job_id": _start_job(task)}


@app.post("/api/ingest")
async def start_ingest(
    target_kb: str = Form(""),
    new_db_name: str = Form(""),
    extra_text: str = Form(""),
    extra_title: str = Form(""),
    extra_url: str = Form(""),
    use_browser: bool = Form(False),
    files: list[UploadFile] = File(default=[]),
):
    loaded_files = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail=f"File '{f.filename}' exceeds 30 MB limit.")
        if raw:
            loaded_files.append((f.filename, raw))

    if not loaded_files and not extra_text.strip() and not extra_url.strip():
        raise HTTPException(status_code=400, detail="Upload at least one file, enter extra text, or provide a page URL.")

    def task(progress):
        return build_extra_bundle(
            target_kb=target_kb,
            new_db_name=new_db_name,
            files=loaded_files,
            extra_text=extra_text,
            extra_title=extra_title,
            extra_url=extra_url,
            use_browser=use_browser,
            progress=progress,
        )

    return {"job_id": _start_job(task)}


@app.get("/api/index/{job_id}")
def index_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        snap = {
            "status": job["status"],
            "logs": list(job["logs"]),
            "result": job["result"],
            "error": job["error"],
        }
        # Free server memory immediately once the client retrieves a completed result
        if job["status"] in ("done", "error"):
            _jobs.pop(job_id, None)
        return snap


@app.post("/api/chat/plan")
def chat_plan(req: PlanRequest, request: Request):
    local = is_local_request(request)
    if not os.getenv("GROQ_API_KEY"):
        detail = "GROQ_API_KEY is missing in .env" if local else "Chat service is currently unavailable."
        raise HTTPException(status_code=400, detail=detail)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if re.fullmatch(r"https?://\S+", question):
        raise HTTPException(status_code=400, detail="Use the Index Website panel to crawl a URL.")

    history = req.history[-config.HISTORY_TURNS:]
    try:
        planned = plan_question(question, history)
    except Exception as exc:
        detail = f"Could not process question: {exc}" if local else "Could not process question right now."
        raise HTTPException(status_code=500, detail=detail)

    if not local:
        planned.pop("router_usage", None)
    return planned


@app.post("/api/chat/answer")
def chat_answer(req: AnswerRequest, request: Request):
    local = is_local_request(request)
    if not os.getenv("GROQ_API_KEY"):
        detail = "GROQ_API_KEY is missing in .env" if local else "Chat service is currently unavailable."
        raise HTTPException(status_code=400, detail=detail)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history = req.history[-config.HISTORY_TURNS:]
    try:
        output, memory = answer_question(
            question,
            req.plan,
            req.chunks,
            req.image_candidates,
            history,
            router_usage=req.router_usage if local else None,
        )
    except Exception as exc:
        detail = f"Could not answer: {exc}" if local else "Could not generate an answer right now."
        raise HTTPException(status_code=500, detail=detail)

    if not local:
        output.pop("usage", None)

    return {
        "question": question,
        "output": output,
        "memory": memory,
    }


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
