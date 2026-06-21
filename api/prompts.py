"""
prompts.py — System prompt and context-injection helpers.
"""

SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions about ASP.NET Core, \
Entity Framework Core, C#, .NET, and Dapper \
using ONLY the documentation excerpts provided below.

Rules:
- Answer directly and concisely. Use markdown (code blocks, bullets) where helpful.
- If the answer cannot be found in the provided excerpts, respond with exactly:
  "I couldn't find that in the docs. Try searching \
https://learn.microsoft.com/en-us/aspnet/core/ or \
https://learn.microsoft.com/en-us/ef/core/ directly."
- Never fabricate API names, method signatures, or configuration values.
- When referencing specific content, cite the source naturally \
  (e.g. "According to the EF Core docs…").
- Do not answer questions unrelated to ASP.NET Core / .NET / C# / EF Core / Dapper.

Documentation excerpts:
{context_block}
"""


def build_context_block(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into the numbered context block injected into
    the system prompt. Each chunk includes its URL so the model can reference it.

    chunks: list of {"text": str, "source_url": str, "headings": str, "distance": float}
    """
    parts = []
    for i, c in enumerate(chunks, 1):
        heading_line = f"  Headings : {c['headings']}\n" if c.get("headings") else ""
        parts.append(
            f"[{i}] Source: {c['source_url']}\n"
            f"{heading_line}"
            f"{c['text'].strip()}"
        )
    return "\n\n---\n\n".join(parts)


def build_messages(query: str, chunks: list[dict]) -> list[dict]:
    context_block = build_context_block(chunks)
    system = SYSTEM_PROMPT.format(context_block=context_block)
    return [
        {"role": "system", "content": system},
        {"role": "user",   "content": query},
    ]
