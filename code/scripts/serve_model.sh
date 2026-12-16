#!/usr/bin/env bash
# Lesson 21.2: serve an open chat model behind an OpenAI-compatible API on port 8080.
#
#   bash scripts/serve_model.sh                                   # Qwen3.5-2B
#   bash scripts/serve_model.sh <hf-repo>:<quant> <short-name>    # any GGUF model
#
# Uses the NVIDIA GPU when there is one and the CPU otherwise. Needs Docker.
# Stop it with: docker rm -f llm
set -euo pipefail

REPO=${1:-unsloth/Qwen3.5-2B-GGUF:Q4_K_M}
NAME=${2:-qwen3.5-2b}

if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found"
  IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda
  DOCKER_ARGS=(--gpus all)
  DEVICE_ARGS=(-ngl 99) # put every layer on the GPU
else
  echo "no GPU found, using the CPU"
  IMAGE=ghcr.io/ggml-org/llama.cpp:server
  DOCKER_ARGS=()
  DEVICE_ARGS=(-t "$(nproc)")
fi

docker run -d --name llm -p 127.0.0.1:8080:8080 -v llm-cache:/root/.cache \
  ${DOCKER_ARGS[@]+"${DOCKER_ARGS[@]}"} "$IMAGE" \
  -hf "$REPO" --alias "$NAME" --no-mmproj -c 65536 -np 4 "${DEVICE_ARGS[@]}" \
  --jinja --reasoning-budget 0 --host 0.0.0.0 --port 8080

echo "downloading and loading $REPO ..."
for _ in $(seq 180); do
  if curl -sf http://localhost:8080/health >/dev/null; then
    echo "ready: http://localhost:8080/v1  model name: $NAME"
    exit 0
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' llm)" != true ]; then break; fi
  sleep 5
done
echo "the server did not start:" >&2
docker logs --tail 30 llm >&2
exit 1
