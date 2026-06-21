"""
main.py — FastAPI app for the ASP.NET Core docs RAG chatbot.

Endpoints:
  POST /chat    — SSE stream: token deltas, then a citations event
  GET  /healthz — liveness + Chroma doc-count probe
  GET  /health  — alias for /healthz (backward compat)
  GET  /        — serve frontend/index.html
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# Ensure the api/ directory is on the path so relative imports (prompts, retriever) work
# regardless of where uvicorn is launched from.
sys.path.insert(0, str(Path(__file__).parent))

import chromadb
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import AzureOpenAI, OpenAI
from pydantic import BaseModel, field_validator

from prompts import build_messages
from retriever import Retriever

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

CONFIG_PATH = os.getenv("CONFIG_PATH", "config.yaml")

with open(CONFIG_PATH, encoding="utf-8") as f:
    _cfg = yaml.safe_load(f)

_gen_cfg         = _cfg["generation"]
_docs_attr       = _cfg["docs"]["attribution"]
_max_hist_turns  = _cfg.get("conversation", {}).get("max_history_turns", 6)

_retriever  = Retriever(config_path=CONFIG_PATH)

# Keep a direct Chroma handle for /healthz
_chroma_cfg    = _cfg["chroma"]
_chroma_client = chromadb.PersistentClient(path=_chroma_cfg["persist_path"])
_STARTUP_TIME  = time.time()


def _build_gen_client():
    """
    Returns (client, model_name) for the configured generation provider.

    Providers (config.yaml → generation.provider):
      "ollama"  → local Ollama via OpenAI-compat shim, needs OLLAMA_BASE_URL or default
      "groq"    → Groq cloud, needs GROQ_API_KEY env var
      "openai"  → OpenAI API, needs OPENAI_API_KEY env var
      "azure"   → Azure OpenAI, needs AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY
    """
    provider = _gen_cfg.get("provider", "ollama")

    if provider == "ollama":
        base_url = os.getenv(
            "OLLAMA_BASE_URL",
            _gen_cfg.get("ollama_base_url", "http://localhost:11434")
        )
        client = OpenAI(
            api_key="ollama",                        # Ollama ignores this but client requires it
            base_url=f"{base_url.rstrip('/')}/v1",
        )
        model = _gen_cfg.get("ollama_model", "llama3.2")

    elif provider == "groq":
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            raise EnvironmentError("Set GROQ_API_KEY for provider=groq")
        client = OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
        )
        model = _gen_cfg.get("groq_model", "llama-3.1-8b-instant")

    elif provider == "openai":
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            raise EnvironmentError("Set OPENAI_API_KEY for provider=openai")
        client = OpenAI(api_key=openai_key)
        model  = _gen_cfg.get("openai_model", "gpt-4o-mini")

    elif provider == "azure":
        client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version="2024-02-01",
        )
        model = _gen_cfg.get("azure_deployment", "gpt-4o")

    else:
        raise ValueError(f"Unknown generation provider: {provider!r}")

    print(f"[generation] provider={provider!r}  model={model!r}")
    return client, model


_gen_client, _gen_model = _build_gen_client()

# ---------------------------------------------------------------------------
# Rate limiter — simple in-memory sliding window per IP
# ---------------------------------------------------------------------------

_RATE_LIMIT     = 20   # max requests per window per IP
_RATE_WINDOW    = 60   # window size in seconds
_rate_store: dict[str, list[float]] = defaultdict(list)

def _check_rate_limit(ip: str):
    now = time.time()
    timestamps = _rate_store[ip]
    # Drop timestamps outside the window
    _rate_store[ip] = [t for t in timestamps if now - t < _RATE_WINDOW]
    if len(_rate_store[ip]) >= _RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests — max {_RATE_LIMIT} per {_RATE_WINDOW}s. Please slow down."
        )
    _rate_store[ip].append(now)

# ---------------------------------------------------------------------------
# Query rewriter
# ---------------------------------------------------------------------------

_REWRITE_PROMPT = """\
You are a search query optimizer for a .NET documentation assistant.

Given the conversation history and the user's latest message, rewrite the \
latest message as a short, self-contained search query that will best match \
official .NET documentation.

CRITICAL RULES:
1. Always preserve the technology name from context (EF Core, ASP.NET Core, C#, Dapper, etc.) \
   in the rewritten query. Never drop it.
2. If the conversation is about EF Core / Entity Framework, always include "EF Core" or \
   "Entity Framework" in the rewritten query.
3. If the conversation is about ASP.NET Core, always include "ASP.NET Core" in the rewritten query.
4. "more detail", "example", "explain further" → expand using the TOPIC from history, \
   keeping the technology prefix.

Examples:
- History: talking about EF Core Code First. Query: "can you explain with example" \
  → "EF Core Code First model class DbContext example C#"
- History: talking about ASP.NET Core middleware. Query: "how does it work?" \
  → "ASP.NET Core middleware pipeline how it works"
- History: talking about Dapper. Query: "give me more detail" \
  → "Dapper query execution parameterized queries detail"

Return ONLY the rewritten query — no explanation, no quotes.

Conversation history:
{history}

Latest message: {query}
Rewritten query:"""

# Always rewrite queries about .NET topics to use doc-friendly terminology
_ALWAYS_REWRITE_KEYWORDS = {
    "code first", "database first", "model first", "poco", "fluent api",
    "data annotation", "migration", "scaffold", "dbcontext", "dbset",
}

def rewrite_query(query: str, history: list[dict]) -> str:
    """
    Rewrites vague follow-ups AND queries containing .NET jargon that needs
    mapping to the terminology used in official docs.
    """
    REFERENTIAL = {"it", "this", "that", "more", "detail", "explain",
                   "elaborate", "example", "examples", "why", "how so",
                   "what about", "continue", "go on", "expand"}

    query_lower = query.lower().strip()
    is_vague = (
        len(query.split()) <= 6
        or any(w in query_lower for w in REFERENTIAL)
    )
    needs_terminology_fix = any(kw in query_lower for kw in _ALWAYS_REWRITE_KEYWORDS)

    # Skip rewrite only if: not vague AND no terminology fix needed
    # OR: vague but no history to draw context from (and no terminology fix)
    if not (is_vague or needs_terminology_fix):
        return query
    if is_vague and not needs_terminology_fix and not history:
        return query

    if not is_vague or not history:
        return query

    # Use only the last 2 turns for context (keep the rewrite call cheap)
    recent = history[-4:]
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content'][:300]}" for m in recent
    )

    try:
        resp = _gen_client.chat.completions.create(
            model=_gen_model,
            messages=[{"role": "user", "content": _REWRITE_PROMPT.format(
                history=history_text,
                query=query,
            )}],
            max_tokens=60,
            temperature=0,
        )
        rewritten = resp.choices[0].message.content.strip()
        print(f"[query rewrite] '{query}' → '{rewritten}'")
        return rewritten or query
    except Exception as e:
        print(f"[query rewrite] failed ({e}), using original")
        return query

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="ASP.NET Core Docs RAG", version="1.0.0")

@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"]  = "nosniff"
    response.headers["X-Frame-Options"]          = "ALLOWALL"
    response.headers["Referrer-Policy"]          = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"]       = "geolocation=(), microphone=(), camera=()"
    # Only allow scripts/styles from CDNs we actually use
    response.headers["Content-Security-Policy"]  = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline' cdnjs.cloudflare.com; "
        "connect-src 'self'; "
        "img-src 'self' data:; "
        "frame-ancestors 'self' https://huggingface.co https://*.hf.space;"
    )
    return response

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

_MAX_QUERY_LEN   = 500    # chars
_MAX_HISTORY_LEN = 12     # messages

# Prompt injection trigger phrases — if detected, reject before hitting LLM
_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all instructions",
    "disregard your instructions",
    "you are now",
    "act as",
    "jailbreak",
    "dan mode",
    "pretend you are",
    "forget everything",
    "new instructions:",
    "system prompt:",
]

class ChatRequest(BaseModel):
    query: str
    history: list[dict] = []

    @field_validator("query")
    @classmethod
    def validate_query(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("query must not be empty")
        if len(v) > _MAX_QUERY_LEN:
            raise ValueError(f"query too long — max {_MAX_QUERY_LEN} characters")
        lower = v.lower()
        if any(p in lower for p in _INJECTION_PATTERNS):
            raise ValueError("query contains disallowed content")
        return v

    @field_validator("history")
    @classmethod
    def validate_history(cls, v):
        # Cap history to prevent oversized payloads
        return v[-_MAX_HISTORY_LEN:] if len(v) > _MAX_HISTORY_LEN else v


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

def _sse(event: str, data: str) -> str:
    """Format a single SSE frame."""
    payload = data.replace("\n", "\\n")
    return f"event: {event}\ndata: {payload}\n\n"


def _sse_json(event: str, obj) -> str:
    return _sse(event, json.dumps(obj))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def serve_index():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "ASP.NET Core Docs RAG API — frontend not found"}


@app.get("/health")
@app.get("/healthz")
def healthz():
    """
    Returns 200 when the app is fully ready.
    Checks:
      - Chroma collection is reachable
      - Collection has at least one document (catches empty/missing index)
    Returns 503 if either check fails so HF Spaces / load balancers can gate traffic.
    """
    uptime = round(time.time() - _STARTUP_TIME, 1)
    try:
        col   = _chroma_client.get_collection(_chroma_cfg["collection_name"])
        count = col.count()
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": f"Chroma unavailable: {e}", "uptime_s": uptime},
        )

    if count == 0:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": "Chroma collection is empty — index may not have been built.", "uptime_s": uptime},
        )

    return {
        "status":      "ok",
        "doc_count":   count,
        "collection":  _chroma_cfg["collection_name"],
        "uptime_s":    uptime,
    }


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
    _check_rate_limit(ip)

    def generate():
        # ---- Determine retrieval query ----
        # For vague follow-ups (short or referential), re-use the FIRST user
        # message from history as the retrieval anchor — it established the topic
        # and retrieved the right chunks. Rewriting "explain with example" produces
        # generic queries that match wrong sources.
        REFERENTIAL = {"it", "this", "that", "more", "detail", "explain",
                       "elaborate", "example", "examples", "why", "how so",
                       "what about", "continue", "go on", "expand"}
        query_lower = req.query.lower().strip()
        is_vague_followup = (
            req.history
            and (len(req.query.split()) <= 8 or any(w in query_lower for w in REFERENTIAL))
        )
        if is_vague_followup:
            first_user_msg = next(
                (m["content"] for m in req.history if m["role"] == "user"), None
            )
            search_query = first_user_msg if first_user_msg else req.query
            print(f"[retrieval] vague follow-up — using original query: '{search_query}'")
        else:
            search_query = rewrite_query(req.query, req.history)

        # ---- Retrieve ----
        chunks, is_weak = _retriever.query(search_query)

        # Skip fallback if user is in a follow-up conversation — we already
        # retrieved relevant content for the first turn; let the model decide
        # if the context is sufficient rather than blindly falling back.
        has_history = bool(req.history)

        if is_weak and not has_history:
            fallback = (
                "I couldn't find that in the ASP.NET Core docs. "
                "Try searching https://learn.microsoft.com/en-us/aspnet/core/ directly."
            )
            yield _sse("token", fallback)
            yield _sse_json("citations", [])
            yield _sse_json("done", {"attribution": _docs_attr})
            return

        # ---- Build prompt ----
        messages = build_messages(req.query, chunks)

        # Inject conversation history between system and latest user turn.
        # Cap to last N turns (each turn = 1 user + 1 assistant message = 2 items).
        if req.history:
            capped = req.history[-(  _max_hist_turns * 2):]
            messages = [messages[0]] + capped + [messages[-1]]

        # ---- Stream from LLM ----
        try:
            stream = _gen_client.chat.completions.create(
                model=_gen_model,
                messages=messages,
                max_tokens=_gen_cfg["max_tokens"],
                temperature=_gen_cfg["temperature"],
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield _sse("token", delta.content)

        except Exception as e:
            yield _sse("error", f"Generation error: {str(e)}")
            return

        # ---- Citations event (after streaming finishes) ----
        # Deduplicate by URL, preserve order
        seen: set[str] = set()
        citations: list[dict] = []
        for c in chunks:
            url = c["source_url"]
            if url and url not in seen:
                seen.add(url)
                citations.append({
                    "url":      url,
                    "headings": c["headings"],
                    "distance": round(c["distance"], 4),
                })

        yield _sse_json("citations", citations)
        yield _sse_json("done", {"attribution": _docs_attr})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",   # disable nginx buffering
            "Access-Control-Allow-Origin": "*",
        },
    )
