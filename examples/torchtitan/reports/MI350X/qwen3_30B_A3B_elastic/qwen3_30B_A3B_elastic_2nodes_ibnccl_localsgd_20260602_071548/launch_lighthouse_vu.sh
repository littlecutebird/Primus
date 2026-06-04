#!/usr/bin/env bash
set -euo pipefail

cd /scratch/longnguyen37/Primus

RUN_ROOT=/scratch/longnguyen37/Primus/examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_ibnccl_localsgd_20260602_071548
CONTAINER_NAME=primus-ft-qwen3-30b-a3b-2node-ibnccl-localsgd-lighthouse-20260602-071548

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/pids"

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d --rm \
  --network=host \
  --name "$CONTAINER_NAME" \
  -v /scratch/longnguyen37/Primus:/scratch/longnguyen37/Primus \
  -w /scratch/longnguyen37/Primus \
  rocm/primus:v26.2 \
  /bin/bash -lc "pip install -r requirements-torchft.txt --quiet && torchft_lighthouse --bind '[::]:29851' --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000 > '$RUN_ROOT/logs/lighthouse.log' 2>&1" \
  > "$RUN_ROOT/pids/lighthouse.container"

echo "$CONTAINER_NAME" > "$RUN_ROOT/pids/lighthouse.name"
echo "started lighthouse container $CONTAINER_NAME"
