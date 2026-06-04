#!/usr/bin/env bash
set -euo pipefail

cd /scratch/longnguyen37/Primus

RUN_ROOT=/scratch/longnguyen37/Primus/examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_ibnccl_localsgd_20260602_071548
EXP_PATH=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B-pretrain-1node.yaml

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/pids" "$RUN_ROOT/checkpoints/r1_son_rejoin"

export DOCKER_IMAGE=rocm/primus:v26.2
export CONTAINER_NAME=primus-ft-qwen3-30b-a3b-2node-ibnccl-localsgd-r1-son-rejoin-20260602-071548
export EXP="$EXP_PATH"
export DATA_PATH=/scratch/longnguyen37/Primus/data
export TORCHTITAN_PATH=/scratch/longnguyen37/Primus/third_party/torchtitan
export TRAIN_LOG="$RUN_ROOT/logs/r1_son_rejoin.train.log"
export MASTER_ADDR=10.130.0.2
export MASTER_PORT=15233
export NNODES=1
export NODE_RANK=0
export GPUS_PER_NODE=4
export HIP_VISIBLE_DEVICES=0,1,2,3
export GLOO_SOCKET_IFNAME=eth1
export NCCL_SOCKET_IFNAME=eth1
export USING_AINIC=1
export NCCL_IB_GID_INDEX=0
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET
export TORCHFT_LIGHTHOUSE=http://10.130.0.13:29851
export TORCHFT_HOSTNAME=10.130.0.2
export TORCHFT_STORE_ADDR=10.130.0.2
export TORCHFT_STORE_PORT=15233
export TORCHFT_MANAGER_PORT=15333

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d --rm \
  --env MASTER_ADDR \
  --env MASTER_PORT \
  --env NNODES \
  --env NODE_RANK \
  --env GPUS_PER_NODE \
  --env DATA_PATH \
  --env TRAIN_LOG \
  --env TORCHTITAN_PATH \
  --env HIP_VISIBLE_DEVICES \
  --env GLOO_SOCKET_IFNAME \
  --env NCCL_SOCKET_IFNAME \
  --env USING_AINIC \
  --env NCCL_IB_GID_INDEX \
  --env NCCL_DEBUG \
  --env NCCL_DEBUG_SUBSYS \
  --env TORCHFT_LIGHTHOUSE \
  --env TORCHFT_HOSTNAME \
  --env TORCHFT_STORE_ADDR \
  --env TORCHFT_STORE_PORT \
  --env TORCHFT_MANAGER_PORT \
  --env EXP \
  --ulimit core=0:0 \
  --ipc=host --network=host \
  --device=/dev/kfd --device=/dev/dri \
  --cap-add=SYS_PTRACE --cap-add=CAP_SYS_ADMIN \
  --security-opt seccomp=unconfined --group-add video \
  --privileged --device=/dev/infiniband \
  --name "$CONTAINER_NAME" \
  -v /scratch/longnguyen37/Primus:/scratch/longnguyen37/Primus \
  -v /scratch/longnguyen37/Primus/data:/scratch/longnguyen37/Primus/data \
  "$DOCKER_IMAGE" \
  /bin/bash -lc "cd /scratch/longnguyen37/Primus && bash examples/run_pretrain.sh \
    --fault_tolerance.enable \
    --fault_tolerance.replica_id 1 \
    --fault_tolerance.group_size 2 \
    --fault_tolerance.min_replica_size 1 \
    --fault_tolerance.process_group nccl \
    --fault_tolerance.semi_sync_method local_sgd \
    --fault_tolerance.sync_steps 5 \
    --fault_tolerance.process_group_timeout_ms 120000 \
    --checkpoint.folder '$RUN_ROOT/checkpoints/r1_son_rejoin' \
    --checkpoint.enable_ft_dataloader_checkpoints false \
    --training.steps 140 \
    > '$RUN_ROOT/logs/r1_son_rejoin.console.log' 2>&1" \
  > "$RUN_ROOT/pids/r1_son_rejoin.container.id"

echo "$CONTAINER_NAME" > "$RUN_ROOT/pids/r1_son_rejoin.container.name"
echo "started r1 rejoin container $CONTAINER_NAME"
