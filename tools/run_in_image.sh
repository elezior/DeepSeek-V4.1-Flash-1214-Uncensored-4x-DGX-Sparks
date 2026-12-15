#!/bin/bash
# run_in_image.sh <HF_CACHE> <WORK_DIR> <tool.py> [args...]
# Runs one of these tools in the 4-Spark recipe's engine image (Python, PyTorch with float8 types, numpy), on the CPU
# only and gently: no network, 4 CPUs, 8 GB, your own user. HF_CACHE is mounted read-only at /hf and WORK_DIR at /work,
# so give the tool paths under those two (/hf/hub/models--.../snapshots/<rev>, /work/dir.safetensors, ...).
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,5p' "$0"; exit 2; }
HF_CACHE=$1; WORK=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -m1 '^tensorfold-dsv41:native-' || true)}
[ -n "$IMAGE" ] || { echo "no tensorfold-dsv41:native-* image here: run the recipe's prepare.sh once, or set IMAGE" >&2; exit 1; }
mkdir -p "$WORK"
exec nice -n 19 docker run --rm --pull=never --network=none --cpus=4 --memory=8g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e OMP_NUM_THREADS=4 -e THREADS=4 -e PYTHONPATH=/tools \
  -v "$HF_CACHE:/hf:ro" -v "$WORK:/work" -v "$HERE:/tools:ro" --entrypoint python3 "$IMAGE" "/tools/$1" "${@:2}"
