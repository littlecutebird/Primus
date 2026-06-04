#!/usr/bin/env bash
set -euo pipefail

cd /scratch/longnguyen37/Primus

RUN_ID=20260602-071548

docker rm -f \
  primus-ft-qwen3-30b-a3b-2node-ibnccl-localsgd-r0-vu-"$RUN_ID" \
  primus-ft-qwen3-30b-a3b-2node-ibnccl-localsgd-lighthouse-"$RUN_ID" \
  >/dev/null 2>&1 || true

ssh son-mi350x8 "docker rm -f \
  primus-ft-qwen3-30b-a3b-2node-ibnccl-localsgd-r1-son-$RUN_ID \
  primus-ft-qwen3-30b-a3b-2node-ibnccl-localsgd-r1-son-rejoin-$RUN_ID \
  >/dev/null 2>&1 || true"

echo "stopped two-node elastic run containers for $RUN_ID"
