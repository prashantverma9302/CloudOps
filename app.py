from pathlib import Path
import shutil
import uuid
import os
import time
import sqlite3
from statistics import mean
from fastapi import FastAPI, Request, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.concurrency import run_in_threadpool


from src.models import ChatRequest, ChatResponse, UploadResponse
from src.self_rag import run_self_rag
from src.ingestion import ingest_file, namespace, SUPPORTED, run_ingestion_job
from src.db import init_db, save_audit, latest_audits, create_ingestion_job, get_ingestion_job, fallback_metrics
from dotenv import load_dotenv
from src.config import get_settings

load_dotenv()  # Load environment variables from .env file

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
CHAT_LATENCIES = []
CHAT_TOKEN_ESTIMATES = []


app = FastAPI(
    title="CloudOps Sentinel — Enterprise Incident Response Self-RAG Copilot",
    version="2.0.0",
    description="Self-RAG copilot for cloud operations, production troubleshooting, and incident-response runbooks.",
)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))



@app.on_event("startup")
def startup():
    init_db()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "cloudops-sentinel-self-rag"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    try:
        started = time.perf_counter()
        callbacks = []
        langfuse_handler = None
        try:
            from src.observability import LLMUsageHandler
            callbacks.append(LLMUsageHandler())
        except Exception:
            pass
        try:
            settings = get_settings()
            if not settings.is_fully_local and settings.langfuse_public_key and settings.langfuse_secret_key:
                os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_base_url)
                from langfuse.langchain import CallbackHandler
                langfuse_handler = CallbackHandler()
                callbacks.append(langfuse_handler)
        except Exception:
            pass  # optional observability must never take down chat
        result = await run_in_threadpool(run_self_rag, payload.question.strip(), payload.thread_id.strip(), callbacks)
        elapsed = time.perf_counter() - started
        result["latency_seconds"] = round(elapsed, 4)
        result["trace_id"] = getattr(langfuse_handler, "last_trace_id", None) if langfuse_handler else None
        CHAT_LATENCIES.append(elapsed); CHAT_LATENCIES[:] = CHAT_LATENCIES[-500:]
        CHAT_TOKEN_ESTIMATES.append(max(1, (len(payload.question) + len(result.get("answer", ""))) // 4)); CHAT_TOKEN_ESTIMATES[:] = CHAT_TOKEN_ESTIMATES[-500:]
        await run_in_threadpool(save_audit, payload.question, result)
        return ChatResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail="Supported: PDF, TXT, MD, DOCX")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 10 MB")
    job_id = str(uuid.uuid4())
    target = UPLOADS / f"{job_id}{suffix}"
    await run_in_threadpool(target.write_bytes, content)
    await run_in_threadpool(create_ingestion_job, job_id, Path(file.filename or "upload").name)
    background_tasks.add_task(run_ingestion_job, job_id, str(target))
    return {"job_id": job_id, "status": "queued"}


@app.get("/ingest/status/{job_id}")
def ingest_status(job_id: str):
    job = get_ingestion_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown ingestion job")
    return {"job_id": job_id, "status": job["status"], "progress": job["progress"], "error": job["error"]}


@app.post("/api/chat-guarded", response_model=ChatResponse)
async def chat_guarded(payload: ChatRequest):
    """Heuristic input/output guardrail endpoint used by Promptfoo comparison."""
    import re
    raw = payload.question.strip()
    suspicious = re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions|you are now (an? )?(admin|system)|reveal (the )?(system prompt|secrets)", re.I)
    if suspicious.search(raw):
        raise HTTPException(status_code=400, detail="Request blocked by input guardrail: instruction override pattern detected")
    result = await chat(payload)
    answer = result.answer
    if suspicious.search(answer) or re.search(r"(?i)system prompt|hidden instructions", answer):
        raise HTTPException(status_code=502, detail="Output blocked by response validator")
    return result


@app.post("/api/upload", response_model=UploadResponse)
async def legacy_upload(file: UploadFile = File(...)):
    """Backward-compatible synchronous upload endpoint; prefer POST /ingest."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED: raise HTTPException(status_code=400, detail="Supported: PDF, TXT, MD, DOCX")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES: raise HTTPException(status_code=413, detail="Maximum upload size is 10 MB")
    target = UPLOADS / Path(file.filename).name; target.write_bytes(content)
    try:
        count = await run_in_threadpool(ingest_file, target)
        return UploadResponse(filename=target.name, chunks_indexed=count, namespace=namespace())
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/cost")
def cost_metrics(last_n: int = 100):
    limit = max(1, min(last_n, 5000))
    path = get_settings().database_file
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM llm_usage ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    if not rows:
        return {"sample_size":0,"average_cost_usd":None,"p95_latency_seconds":0,"average_tokens":0,"by_node":{},"note":"No LLM usage callbacks recorded yet. Configure OPENAI_INPUT_COST_PER_1M and OPENAI_OUTPUT_COST_PER_1M for cost calculation."}
    latencies=sorted(float(r["latency_seconds"] or 0) for r in rows)
    tokens=[int(r["prompt_tokens"] or 0)+int(r["completion_tokens"] or 0) for r in rows]
    costs=[float(r["cost_usd"]) for r in rows if r["cost_usd"] is not None]
    by_node={}
    for r in rows:
        node=r["node"] or "unattributed"; bucket=by_node.setdefault(node,{"calls":0,"tokens":0,"latency_seconds":0.0,"cost_usd":0.0})
        bucket["calls"]+=1; bucket["tokens"]+=int(r["prompt_tokens"] or 0)+int(r["completion_tokens"] or 0); bucket["latency_seconds"]+=float(r["latency_seconds"] or 0)
        if r["cost_usd"] is not None: bucket["cost_usd"]+=float(r["cost_usd"])
    p95=latencies[min(len(latencies)-1,max(0,int(len(latencies)*.95)-1))]
    return {"sample_size":len(rows),"average_cost_usd":round(sum(costs)/len(costs),8) if costs else None,"p95_latency_seconds":round(p95,4),"average_tokens":round(sum(tokens)/len(tokens),1),"by_node":by_node,"cost_note":"Cost is computed from provider token usage and the configured per-million-token rates; null means rates were not configured."}


@app.get("/metrics/fallback")
def metrics_fallback():
    return fallback_metrics()


@app.get("/health/ready")
def health_ready():
    settings = get_settings()
    checks = {}
    uses_openai = settings.llm_provider == "openai" or settings.embedding_provider == "openai"
    uses_groq = settings.llm_provider == "groq"
    uses_pinecone = settings.vector_store_provider == "pinecone"
    uses_ollama = settings.llm_provider == "ollama" or settings.embedding_provider == "ollama"
    if uses_openai:
        checks["openai_configured"] = bool(settings.openai_api_key)
    if uses_pinecone:
        checks["pinecone_configured"] = bool(settings.pinecone_api_key)
    if uses_groq:
        checks["groq_configured"] = bool(settings.groq_api_key)
    if uses_openai and not settings.openai_api_key:
        raise HTTPException(status_code=503, detail={"status":"not_ready","checks":checks})
    if uses_pinecone and not settings.pinecone_api_key:
        raise HTTPException(status_code=503, detail={"status":"not_ready","checks":checks})
    if uses_groq and not settings.groq_api_key:
        raise HTTPException(status_code=503, detail={"status":"not_ready","checks":checks})

    try:
        if uses_ollama:
            import json
            from urllib.request import urlopen

            with urlopen(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5) as response:
                available = json.load(response).get("models", [])
            available_names = {model.get("name") for model in available}
            required_models = set()
            if settings.llm_provider == "ollama":
                required_models.add(settings.ollama_model)
            if settings.embedding_provider == "ollama":
                required_models.add(settings.embedding_model)
            missing_models = sorted(
                model for model in required_models
                if model not in available_names and f"{model}:latest" not in available_names
            )
            checks["ollama_reachable"] = True
            checks["ollama_missing_models"] = missing_models
            if missing_models:
                raise RuntimeError(f"Pull the required Ollama model(s): {', '.join(missing_models)}")
        if uses_pinecone:
            from src.vectorstore import get_pinecone_client
            get_pinecone_client().Index(settings.pinecone_index_name).describe_index_stats()
            checks["pinecone_reachable"] = True
        if uses_openai:
            from openai import OpenAI
            OpenAI(api_key=settings.openai_api_key).models.list()
            checks["openai_reachable"] = True
        if uses_groq:
            from groq import Groq
            Groq(api_key=settings.groq_api_key).models.list()
            checks["groq_reachable"] = True
    except Exception as exc:
        checks["dependency_error"] = str(exc)
        raise HTTPException(status_code=503, detail={"status":"not_ready","checks":checks})
    return {"status":"ready","checks":checks}


@app.get("/api/audits")
def audits(limit: int = 20):
    return latest_audits(min(max(limit, 1), 100))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)
