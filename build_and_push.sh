#!/usr/bin/env bash
# build_and_push.sh — Build the Docker image (with baked Chroma index) and push
# to a Hugging Face Docker Space.
#
# Prerequisites:
#   1. Docker installed and running
#   2. huggingface-cli installed: pip install huggingface_hub[cli]
#   3. Logged in: huggingface-cli login
#   4. A Hugging Face Space created as type "Docker" at:
#      https://huggingface.co/spaces/<HF_USERNAME>/<HF_SPACE_NAME>
#
# Usage:
#   chmod +x build_and_push.sh
#   HF_USERNAME=yourname HF_SPACE_NAME=aspnetcore-docs-rag ./build_and_push.sh
#
# Optional env overrides:
#   SKIP_CLONE=1    — skip re-cloning the docs repo if it already exists
#   PLATFORM=linux/amd64   — override build platform (HF Spaces needs amd64)

set -euo pipefail

# ── Config ──────────────────────────────────────────────────────────────────
HF_USERNAME="${HF_USERNAME:?Set HF_USERNAME}"
HF_SPACE_NAME="${HF_SPACE_NAME:?Set HF_SPACE_NAME}"
PLATFORM="${PLATFORM:-linux/amd64}"
DOCS_REPO="https://github.com/dotnet/AspNetCore.Docs.git"
DOCS_DIR="AspNetCore.Docs"

IMAGE="registry.hf.space/${HF_USERNAME}/${HF_SPACE_NAME}:latest"

# ── 1. Clone / update docs repo ─────────────────────────────────────────────
if [[ "${SKIP_CLONE:-0}" == "1" && -d "$DOCS_DIR" ]]; then
  echo "⏭  Skipping clone — using existing $DOCS_DIR"
else
  if [[ -d "$DOCS_DIR" ]]; then
    echo "🔄  Updating $DOCS_DIR …"
    git -C "$DOCS_DIR" pull --ff-only
  else
    echo "📥  Cloning ASP.NET Core docs (shallow) …"
    git clone --depth=1 "$DOCS_REPO" "$DOCS_DIR"
  fi
fi

# ── 2. Build ─────────────────────────────────────────────────────────────────
echo ""
echo "🐳  Building image for $PLATFORM …"
echo "    Image : $IMAGE"
echo ""

docker buildx build \
  --platform "$PLATFORM" \
  --tag "$IMAGE" \
  --load \
  .

echo ""
echo "✅  Build complete."

# ── 3. Push ──────────────────────────────────────────────────────────────────
echo "🚀  Pushing to HF Space registry …"

# docker login uses the HF token stored by huggingface-cli
HF_TOKEN="$(huggingface-cli whoami --token 2>/dev/null || true)"
if [[ -z "$HF_TOKEN" ]]; then
  echo "ℹ️  Could not auto-read HF token — attempting push anyway."
  echo "   If this fails, run: huggingface-cli login"
fi

docker push "$IMAGE"

echo ""
echo "🎉  Done! Your Space will rebuild automatically."
echo "    URL: https://huggingface.co/spaces/${HF_USERNAME}/${HF_SPACE_NAME}"
echo ""
echo "⚠️  Reminder: set these Repository Secrets in your Space settings:"
echo "    AZURE_OPENAI_ENDPOINT"
echo "    AZURE_OPENAI_API_KEY"
echo "    AZURE_OPENAI_DEPLOYMENT   (or OPENAI_API_KEY for standard OpenAI)"
