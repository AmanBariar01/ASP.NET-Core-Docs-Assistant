---
title: ASP.NET Core Docs Assistant
emoji: 🤖
colorFrom: purple
colorTo: indigo
sdk: docker
pinned: false
license: mit
short_description: RAG chatbot for ASP.NET Core official docs
---

# ASP.NET Core Docs — AI Assistant

A production-ready RAG (Retrieval-Augmented Generation) chatbot that answers questions about ASP.NET Core using the **official Microsoft documentation** as its knowledge base. Every answer includes source citations linking back to learn.microsoft.com.

**[🚀 Live Demo](https://huggingface.co/spaces/AmanBariar/aspnetcore-docs-rag)**

![ASP.NET Core Docs Assistant](https://img.shields.io/badge/ASP.NET_Core-Docs_RAG-512bd4?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![HF Spaces](https://img.shields.io/badge/Deployed_on-HuggingFace_Spaces-yellow?style=for-the-badge)

---

## What it does

- Answers ASP.NET Core questions from the official docs — not hallucinated knowledge
- Streams responses token-by-token with a clean, mobile-responsive UI
- Shows clickable source citations after every answer
- Honestly says "I couldn't find that in the docs" when retrieval is weak — no hallucination
- Supports multi-turn conversations with automatic query rewriting for follow-ups

---

## Tech Stack

| Layer | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, zero API cost) |
| Vector store | ChromaDB (baked into Docker image at build time) |
| Generation | Groq `llama-3.1-8b-instant` (free tier) / Ollama / Azure OpenAI |
| API | FastAPI with SSE streaming |
| Frontend | Vanilla HTML/JS — no framework, no Streamlit |
| Deployment | Hugging Face Spaces (Docker) |

---

## Quick Start (Local)

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.com) installed

```bash
# 1. Clone this repo
git clone https://github.com/AmanBariar/aspnetcore-docs-rag.git
cd aspnetcore-docs-rag

# 2. Clone the ASP.NET Core docs (one-time, ~500MB)
git clone --depth=1 https://github.com/dotnet/AspNetCore.Docs.git

# 3. Pull the local LLM
ollama pull llama3.2

# 4. Install deps and build the index (takes ~10 min first time)
pip install -r ingestion/requirements.txt
python ingestion/ingest.py --reset

# 5. Run the API
pip install -r api/requirements.txt
python -m uvicorn api.main:app --reload --port 7860
```

Open **http://localhost:7860** and start asking questions.

---

## Configuration

Everything is controlled by `config.yaml` — no code changes needed to swap providers or point at different docs.

```yaml
# Switch embedding provider
embedding:
  provider: "sentence-transformers"  # free, local (default)
  # provider: "ollama"               # local Ollama
  # provider: "openai"               # OpenAI/Azure API

# Switch generation provider
generation:
  provider: "ollama"     # local dev (default)
  # provider: "groq"     # free cloud, fast (recommended for deployment)
  # provider: "openai"   # OpenAI
  # provider: "azure"    # Azure OpenAI
```

### Environment Variables

Set only the vars for the provider you're using:

| Variable | Provider | Description |
|---|---|---|
| `GROQ_API_KEY` | groq | Free at [console.groq.com](https://console.groq.com) |
| `OPENAI_API_KEY` | openai | Standard OpenAI key |
| `AZURE_OPENAI_ENDPOINT` | azure | Your Azure resource endpoint |
| `AZURE_OPENAI_API_KEY` | azure | Azure API key |

---

## Deploy to Hugging Face Spaces

```bash
# 1. Create a Docker Space at huggingface.co/new-space

# 2. Clone your Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME

# 3. Copy project files
cp -r api frontend ingestion Dockerfile config.yaml YOUR_SPACE_NAME/
cd YOUR_SPACE_NAME

# 4. Push — HF builds and runs the Docker image automatically
git add . && git commit -m "Deploy" && git push
```

Set `GROQ_API_KEY` in **Settings → Variables and secrets** in your Space.

The Dockerfile clones the docs repo and runs ingestion at build time, so the Chroma index is baked into the image — no cold-start ingestion on every restart.

---

## Project Structure

```
.
├── api/
│   ├── main.py        # FastAPI app — /chat SSE endpoint, /healthz, rate limiting
│   ├── retriever.py   # Chroma query + pluggable embedding providers
│   └── prompts.py     # System prompt + context block builder
├── ingestion/
│   └── ingest.py      # Walk .md files → chunk → embed → ChromaDB
├── frontend/
│   └── index.html     # Chat UI — streaming, syntax highlighting, citations
├── chroma_db/         # Built at ingest time, not committed to git
├── config.yaml        # All configuration lives here
└── Dockerfile         # Multi-stage: ingest stage + runtime stage
```

---

## How It Works

```
User query
    │
    ▼
Query rewriting (if follow-up) ──► LLM rewrites vague queries into standalone ones
    │
    ▼
Embed query ──► sentence-transformers (local)
    │
    ▼
Chroma top-6 retrieval ──► returns chunks + source URLs
    │
    ├─ weak retrieval? ──► honest fallback, no LLM call
    │
    ▼
Build prompt (system + context chunks + history)
    │
    ▼
Stream from LLM (Groq / Ollama / Azure)
    │
    ▼
SSE to frontend ──► token events → citations event → done event
```

---

## Reusability

This codebase is designed to be **config-driven** — the same code can power a RAG chatbot over any documentation set by changing three lines in `config.yaml`:

```yaml
docs:
  local_path: "./YourDocs/content"
  url_base: "https://your-docs-site.com"
  attribution: "Documentation © Your Company"
```

---

## Security

- **Rate limiting** — 20 requests/minute per IP
- **Input validation** — queries capped at 500 chars, history capped server-side
- **Prompt injection guard** — common jailbreak patterns blocked at validation layer
- **Security headers** — CSP, X-Frame-Options, X-Content-Type-Options on all responses
- **No user data stored** — no database, no logging of queries, no cookies

---

## Data Attribution

Documentation content sourced from [dotnet/AspNetCore.Docs](https://github.com/dotnet/AspNetCore.Docs), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © Microsoft.

---

## License

MIT — use this as a base for your own RAG projects.
