#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:=/mnt/user/appdata/basalt/models}"
: "${IMAGE:=ghcr.io/rix1337/basalt-ada-unraid:latest}"
mkdir -p "$MODEL_DIR"
GGUF="$MODEL_DIR/Qwen4-35B-A3B-abliterated-Mix-31G.gguf"
MMPROJ="$MODEL_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf"
OUT="$MODEL_DIR/Qwen4-35B-A3B-abliterated-Mix-31G-vision.basalt"
[[ -f "$GGUF" ]] || { echo "Missing $GGUF. Download it from orcarouter/Qwen4-35B-A3B-abliterated-GGUF first." >&2; exit 1; }
[[ -f "$MMPROJ" ]] || { echo "Missing $MMPROJ. Download the pinned BF16 projector from the README first." >&2; exit 1; }
docker run --rm --entrypoint /opt/basalt/.venv/bin/python -v "$MODEL_DIR:/models" "$IMAGE" /opt/basalt/tools/convert/convert.py --gguf /models/Qwen4-35B-A3B-abliterated-Mix-31G.gguf --mmproj /models/mmproj-Qwen4-35B-A3B-BF16.gguf --compat-bf16 --out /models/Qwen4-35B-A3B-abliterated-Mix-31G-vision.basalt
