"""
retriever.py — Chroma query logic with pluggable embedding providers.

Supported embedding providers (config.yaml → embedding.provider):
  "sentence-transformers"  — local, zero API cost
  "ollama"                 — local Ollama server
  "openai"                 — OpenAI / Azure OpenAI API
"""

import os
from typing import Protocol

import chromadb
import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Embedding provider protocol
# ---------------------------------------------------------------------------

class EmbedderProtocol(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


# ---------------------------------------------------------------------------
# Sentence-Transformers embedder (local, free)
# ---------------------------------------------------------------------------

class SentenceTransformersEmbedder:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed.\n"
                "Run: pip install sentence-transformers"
            )
        print(f"[embedder] Loading sentence-transformers model: {model_name}")
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, show_progress_bar=False).tolist()


# ---------------------------------------------------------------------------
# Ollama embedder
# ---------------------------------------------------------------------------

class OllamaEmbedder:
    def __init__(self, model: str, base_url: str):
        try:
            import requests
            self._requests = requests
        except ImportError:
            raise ImportError("requests not installed. Run: pip install requests")
        self._model    = model
        self._base_url = base_url.rstrip("/")
        print(f"[embedder] Using Ollama embeddings: {model} @ {self._base_url}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            resp = self._requests.post(
                f"{self._base_url}/api/embeddings",
                json={"model": self._model, "prompt": text},
                timeout=60,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        return vectors


# ---------------------------------------------------------------------------
# OpenAI / Azure embedder
# ---------------------------------------------------------------------------

class OpenAIEmbedder:
    def __init__(self, model: str, batch_size: int = 128):
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_key      = os.getenv("AZURE_OPENAI_API_KEY")
        openai_key     = os.getenv("OPENAI_API_KEY")

        from openai import AzureOpenAI, OpenAI
        if azure_endpoint and azure_key:
            self._client = AzureOpenAI(
                api_key=azure_key,
                azure_endpoint=azure_endpoint,
                api_version="2024-02-01",
            )
        elif openai_key:
            self._client = OpenAI(api_key=openai_key)
        else:
            raise EnvironmentError(
                "Set AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY or OPENAI_API_KEY"
            )
        self._model      = model
        self._batch_size = batch_size
        print(f"[embedder] Using OpenAI embeddings: {model}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            resp  = self._client.embeddings.create(input=batch, model=self._model)
            vectors.extend(item.embedding for item in resp.data)
        return vectors


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_embedder(cfg: dict):
    emb = cfg["embedding"]
    provider = emb.get("provider", "sentence-transformers")

    if provider == "sentence-transformers":
        return SentenceTransformersEmbedder(emb.get("st_model", "all-MiniLM-L6-v2"))
    elif provider == "ollama":
        return OllamaEmbedder(
            model    = emb.get("ollama_model", "nomic-embed-text"),
            base_url = emb.get("ollama_base_url", "http://localhost:11434"),
        )
    elif provider == "openai":
        return OpenAIEmbedder(
            model      = emb.get("openai_model", "text-embedding-3-small"),
            batch_size = emb.get("batch_size", 128),
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider!r}")


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class Retriever:
    def __init__(self, config_path: str = "config.yaml"):
        cfg            = load_config(config_path)
        self._top_k    = cfg["retrieval"]["top_k"]
        self._threshold = cfg["retrieval"]["weak_retrieval_threshold"]
        self._embedder = build_embedder(cfg)

        chroma_cfg    = cfg["chroma"]
        chroma_client = chromadb.PersistentClient(path=chroma_cfg["persist_path"])
        self._col     = chroma_client.get_collection(chroma_cfg["collection_name"])

    def query(self, text: str) -> tuple[list[dict], bool]:
        """
        Returns (chunks, is_weak_retrieval).

        chunks: list of {text, source_url, source_path, headings, distance}
        is_weak_retrieval: True when ALL top-k chunks exceed the distance threshold.
        """
        vector = self._embedder.embed([text])[0]

        results = self._col.query(
            query_embeddings=[vector],
            n_results=self._top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[dict] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text":        doc,
                "source_url":  meta.get("source_url", ""),
                "source_path": meta.get("source_path", ""),
                "headings":    meta.get("headings", ""),
                "distance":    dist,
            })

        # Only fallback if the single best match is still too far away.
        # Checking all() caused good queries to fall back after more sources
        # were added (denser index shifts distance distributions).
        is_weak = chunks[0]["distance"] > self._threshold if chunks else True
        return chunks, is_weak
