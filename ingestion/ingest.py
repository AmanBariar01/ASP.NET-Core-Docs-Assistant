"""
ingest.py — Walk the ASP.NET Core docs repo, chunk markdown files while
preserving heading context and code blocks, embed via the configured provider,
and persist to ChromaDB.

Usage:
    python ingestion/ingest.py [--config config.yaml] [--reset]

Flags:
    --reset   Drop and recreate the Chroma collection before ingesting.

Embedding provider is set in config.yaml → embedding.provider:
    "sentence-transformers"  (default, free, local)
    "ollama"                 (local Ollama server)
    "openai"                 (OpenAI / Azure API)
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Generator

import chromadb
import yaml
from tqdm import tqdm

# Reuse the embedder factory from the API layer.
# When running ingestion standalone, add api/ to path.
sys.path.insert(0, str(Path(__file__).parent.parent / "api"))
from retriever import build_embedder  # noqa: E402


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# URL builder  (file path  →  learn.microsoft.com URL)
# ---------------------------------------------------------------------------

def build_url(file_path: Path, docs_local_path: Path, url_base: str) -> str:
    """
    Map a local .md path back to its learn.microsoft.com equivalent.

    Example:
        local:  AspNetCore.Docs/aspnetcore/fundamentals/middleware/index.md
        url:    https://learn.microsoft.com/en-us/aspnet/core/fundamentals/middleware/
    """
    rel = file_path.relative_to(docs_local_path)
    parts = list(rel.parts)

    # Drop trailing "index.md" → becomes the directory URL
    if parts[-1].lower() == "index.md":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]  # strip .md

    return url_base.rstrip("/") + "/" + "/".join(parts)


# ---------------------------------------------------------------------------
# Markdown chunker
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)")
FENCE_RE   = re.compile(r"^```")
IMAGE_RE   = re.compile(r"!\[[^\]]*\]\([^)]*\)")   # ![alt](url)
HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)  # <img ...>


def clean_markdown(text: str) -> str:
    """
    Strip content that doesn't translate to the chat UI:
    - Markdown images  ![alt](url)
    - HTML img tags    <img ...>
    - Raw HTML comments <!-- ... -->
    - Jekyll/Hugo front-matter (--- blocks at top of file)
    """
    # Strip YAML front-matter (--- ... ---)
    text = re.sub(r"^---\n.*?\n---\n", "", text, flags=re.DOTALL)
    # Strip images
    text = IMAGE_RE.sub("", text)
    text = HTML_IMG_RE.sub("", text)
    # Strip HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Collapse runs of 3+ blank lines down to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _heading_prefix(stack: list[str]) -> str:
    """Return '# H1 > ## H2 > ### H3' style prefix for a chunk."""
    return " > ".join(stack) if stack else ""


def chunk_markdown(text: str, chunk_size: int, chunk_overlap: int) -> list[dict]:
    """
    Split markdown into chunks that:
    - Never cut inside a fenced code block.
    - Carry the current heading breadcrumb as context.
    - Respect chunk_size (soft limit) and chunk_overlap.

    Returns a list of {"text": str, "headings": str} dicts.
    """
    lines = text.splitlines(keepends=True)

    # ---- Pass 1: annotate each line with (heading_stack, in_code_block) ----
    heading_stack: list[str] = []
    in_code = False
    annotated: list[tuple[str, list[str], bool]] = []

    for line in lines:
        stripped = line.rstrip()
        if FENCE_RE.match(stripped):
            in_code = not in_code

        if not in_code:
            m = HEADING_RE.match(stripped)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()
                # Trim stack to current level
                heading_stack = heading_stack[: level - 1]
                heading_stack.append(title)

        annotated.append((line, list(heading_stack), in_code))

    # ---- Pass 2: greedy chunker ----
    chunks: list[dict] = []
    buf_lines: list[str] = []
    buf_size = 0
    buf_headings = ""
    in_code_buf = False

    def flush(buf_lines, buf_headings):
        text_out = "".join(buf_lines).strip()
        if text_out:
            prefix = f"[{buf_headings}]\n\n" if buf_headings else ""
            chunks.append({"text": prefix + text_out, "headings": buf_headings})

    for line, hstack, in_code_flag in annotated:
        line_len = len(line)
        head_str = _heading_prefix(hstack)

        # If adding this line would exceed chunk_size AND we're not inside a
        # code block AND we have enough content, flush first.
        if (
            buf_size + line_len > chunk_size
            and not in_code_buf
            and not in_code_flag
            and buf_size > chunk_overlap
        ):
            flush(buf_lines, buf_headings)
            # Overlap: keep the last `chunk_overlap` chars worth of lines
            overlap_lines: list[str] = []
            overlap_size = 0
            for ol in reversed(buf_lines):
                if overlap_size + len(ol) > chunk_overlap:
                    break
                overlap_lines.insert(0, ol)
                overlap_size += len(ol)
            buf_lines = overlap_lines
            buf_size = overlap_size

        buf_lines.append(line)
        buf_size += line_len
        buf_headings = head_str
        in_code_buf = in_code_flag

    flush(buf_lines, buf_headings)
    return chunks


# ---------------------------------------------------------------------------
# File walker
# ---------------------------------------------------------------------------

def walk_docs(docs_path: Path, extensions: list[str], exclude_dirs: list[str]) -> Generator[Path, None, None]:
    for root, dirs, files in os.walk(docs_path):
        # Prune excluded dirs in-place so os.walk won't descend into them
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for fname in files:
            if any(fname.endswith(ext) for ext in extensions):
                yield Path(root) / fname


# Embedding is handled by build_embedder() from retriever.py (imported above).


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--reset", action="store_true", help="Drop collection and re-ingest from scratch")
    args = parser.parse_args()

    cfg = load_config(args.config)
    docs_cfg   = cfg["docs"]
    ing_cfg    = cfg["ingestion"]
    emb_cfg    = cfg["embedding"]
    chroma_cfg = cfg["chroma"]

    docs_path  = Path(docs_cfg["local_path"]).resolve()
    url_base   = docs_cfg["url_base"]
    chunk_size = ing_cfg["chunk_size"]
    chunk_ovlp = ing_cfg["chunk_overlap"]
    extensions = ing_cfg["file_extensions"]
    excl_dirs  = ing_cfg.get("exclude_dirs", [])
    batch_size = emb_cfg.get("batch_size", 128)

    if not docs_path.exists():
        sys.exit(
            f"Docs path not found: {docs_path}\n"
            "Clone the repo first:\n"
            "  git clone --depth=1 https://github.com/dotnet/AspNetCore.Docs.git"
        )

    # ---- Chroma ----
    chroma_client = chromadb.PersistentClient(path=chroma_cfg["persist_path"])
    if args.reset:
        try:
            chroma_client.delete_collection(chroma_cfg["collection_name"])
            print(f"Dropped collection '{chroma_cfg['collection_name']}'")
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=chroma_cfg["collection_name"],
        metadata={"hnsw:space": "l2"},
    )

    # ---- Embedder (provider-agnostic) ----
    embedder = build_embedder(cfg)

    # ---- Walk + chunk ----
    all_files = list(walk_docs(docs_path, extensions, excl_dirs))
    print(f"Found {len(all_files)} markdown files under {docs_path}")

    pending_ids:   list[str]        = []
    pending_texts: list[str]        = []
    pending_metas: list[dict]       = []
    total_chunks = 0
    skipped = 0

    def flush_to_chroma():
        """Embed current pending batch and upsert to Chroma."""
        nonlocal total_chunks
        if not pending_texts:
            return
        vectors = embedder.embed(pending_texts)
        collection.upsert(
            ids=pending_ids,
            embeddings=vectors,
            documents=pending_texts,
            metadatas=pending_metas,
        )
        total_chunks += len(pending_texts)
        pending_ids.clear()
        pending_texts.clear()
        pending_metas.clear()

    for file_path in tqdm(all_files, desc="Files"):
        try:
            raw = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"  SKIP (read error): {file_path} — {e}")
            skipped += 1
            continue

        source_url = build_url(file_path, docs_path, url_base)
        rel_path   = str(file_path.relative_to(docs_path))

        cleaned = clean_markdown(raw)
        chunks = chunk_markdown(cleaned, chunk_size, chunk_ovlp)

        for i, chunk in enumerate(chunks):
            chunk_id = f"{rel_path}::{i}"

            # Skip if already in collection (allows incremental updates)
            if not args.reset:
                existing = collection.get(ids=[chunk_id])
                if existing["ids"]:
                    continue

            pending_ids.append(chunk_id)
            pending_texts.append(chunk["text"])
            pending_metas.append({
                "source_path": rel_path,
                "source_url":  source_url,
                "headings":    chunk["headings"],
                "chunk_index": i,
            })

            if len(pending_texts) >= batch_size:
                flush_to_chroma()

    flush_to_chroma()

    print(f"\n✓ Ingestion complete.")
    print(f"  Files processed : {len(all_files) - skipped}")
    print(f"  Files skipped   : {skipped}")
    print(f"  Chunks upserted : {total_chunks}")
    print(f"  Chroma path     : {chroma_cfg['persist_path']}")
    print(f"  Collection      : {chroma_cfg['collection_name']}")


if __name__ == "__main__":
    main()
