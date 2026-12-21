#!/usr/bin/env bash
set -euo pipefail
# vLLM uses the context length in the checkpoint config. A 384K SFT
# checkpoint must include its trained YaRN settings.
exec python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL:-Qwen/Qwen3.5-9B}" --served-model-name "${EVAL_MODEL:-qwen9b}" \
  --dtype bfloat16 --tensor-parallel-size "${TP:-4}" \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --chat-template-content-format string \
  --default-chat-template-kwargs '{"enable_thinking":true}' "$@"
