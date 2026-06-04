# Qwen3 30B-A3B TorchFT Elastic Training

This report records a TorchTitan/TorchFT elastic pretraining run for Qwen3
30B-A3B with two replicas on two nodes:

- Replica 0 on `vu`, using GPUs `0,1,2,3`
- Replica 1 on `son-mi350x8`, using GPUs `0,1,2,3`
- Each replica runs `torchrun --nproc_per_node 4`
- TorchTitan parallel overrides per replica: `dp_replicate=1`,
  `dp_shard=4`, `expert_parallel_degree=4`
- TorchFT group size: `2`
- TorchFT minimum live replicas: `1`

The YAML used for the run is:

```text
examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B-pretrain-1node.yaml
```

It is a byte-for-byte copy of:

```text
examples/torchtitan/reports/MI350X/qwen3_30B_A3B/qwen3_30B_A3B-pretrain-1node.yaml
```

The successful recorded run is:

```text
examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_20260601_185816
```

## Preconditions

Run from the Primus repo root:

```bash
cd /scratch/longnguyen37/Primus
```

Use the current worktree. The run depends on the local fixes that:

- pass `TORCHFT_*` variables through `examples/run_local_pretrain.sh`
- let TorchTitan's TorchFT manager advertise `TORCHFT_HOSTNAME`
- let `examples/torchtitan/prepare.py` reuse local tokenizer assets without a new HF download

Check that the requested GPUs are free before starting:

```bash
rocm-smi
ssh son-mi350x8 "rocm-smi"
```

Use routable IPs for TorchFT addresses. Do not use `127.0.0.1` or
`localhost` for cross-node TorchFT communication.

- `vu`: `10.130.0.13`
- `son-mi350x8`: `10.130.0.2`

## Setup

Run this once on `vu`:

```bash
cd /scratch/longnguyen37/Primus

export PRIMUS_PATH=/scratch/longnguyen37/Primus
export REPORT_ROOT_REL=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic
export REPORT_ROOT=${PRIMUS_PATH}/${REPORT_ROOT_REL}
export SOURCE_YAML=${PRIMUS_PATH}/examples/torchtitan/reports/MI350X/qwen3_30B_A3B/qwen3_30B_A3B-pretrain-1node.yaml
export EXP=${REPORT_ROOT_REL}/qwen3_30B_A3B-pretrain-1node.yaml
export RUN_ID=qwen3_30B_A3B_elastic_$(date -u +%Y%m%d_%H%M%S)
export RUN_ROOT=${REPORT_ROOT}/${RUN_ID}

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/checkpoints"
cp "${SOURCE_YAML}" "${REPORT_ROOT}/qwen3_30B_A3B-pretrain-1node.yaml"
printf "%s\n" "${RUN_ID}" > "${REPORT_ROOT}/CURRENT_RUN_ID"

export DATA_PATH=${PRIMUS_PATH}/data
export DOCKER_IMAGE=rocm/primus:v26.2
export TORCHTITAN_PATH=${PRIMUS_PATH}/third_party/torchtitan
```

Start the TorchFT lighthouse on `vu`:

```bash
docker run --rm --network=host \
  --name "primus-ft-lighthouse-${RUN_ID}" \
  -v "${PRIMUS_PATH}:${PRIMUS_PATH}" \
  -v "${RUN_ROOT}:${RUN_ROOT}" \
  "${DOCKER_IMAGE}" bash -lc \
  "cd ${PRIMUS_PATH} && pip install -r requirements-torchft.txt --quiet && torchft_lighthouse --bind '[::]:29646' --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000" \
  > "${RUN_ROOT}/logs/lighthouse.log" 2>&1 &
```

## Start Replica 0 On `vu`

Run this on `vu` after the lighthouse starts:

```bash
cd /scratch/longnguyen37/Primus

export PRIMUS_PATH=/scratch/longnguyen37/Primus
export REPORT_ROOT_REL=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic
export REPORT_ROOT=${PRIMUS_PATH}/${REPORT_ROOT_REL}
export RUN_ID=$(cat "${REPORT_ROOT}/CURRENT_RUN_ID")
export RUN_ROOT=${REPORT_ROOT}/${RUN_ID}
export EXP=${REPORT_ROOT_REL}/qwen3_30B_A3B-pretrain-1node.yaml
export DATA_PATH=/scratch/longnguyen37/Primus/data
export TORCHTITAN_PATH=/scratch/longnguyen37/Primus/third_party/torchtitan
export DOCKER_IMAGE=rocm/primus:v26.2

export MASTER_ADDR=10.130.0.13
export MASTER_PORT=12800
export NNODES=1
export NODE_RANK=0
export GPUS_PER_NODE=4
export HIP_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1
export NCCL_SOCKET_IFNAME=eth1
export GLOO_SOCKET_IFNAME=eth1

export TORCHFT_LIGHTHOUSE=http://10.130.0.13:29646
export TORCHFT_HOSTNAME=10.130.0.13
export TORCHFT_STORE_ADDR=10.130.0.13
export TORCHFT_STORE_PORT=12800
export TORCHFT_MANAGER_PORT=12900
export TORCHTITAN_FT_DEBUG_RUN_ID=${RUN_ID}_r0_vu
export TORCHTITAN_FT_DEBUG_TENSOR_ROWS=2
export TORCHTITAN_FT_DEBUG_TENSOR_COLS=4
export RUST_LOG=info
export RUST_BACKTRACE=1

CONTAINER_NAME=primus-ft-${RUN_ID}-r0_vu \
TRAIN_LOG=${RUN_ROOT}/logs/r0_vu.train.log \
bash examples/run_local_pretrain.sh \
  --fault_tolerance.enable \
  --fault_tolerance.replica_id 0 \
  --fault_tolerance.group_size 2 \
  --fault_tolerance.min_replica_size 1 \
  --fault_tolerance.process_group_timeout_ms 120000 \
  --parallelism.data_parallel_replicate_degree 1 \
  --parallelism.data_parallel_shard_degree 4 \
  --parallelism.expert_parallel_degree 4 \
  --checkpoint.folder ${RUN_ROOT}/checkpoints/r0_vu \
  --training.steps 10000 \
  > ${RUN_ROOT}/logs/r0_vu.launcher.log 2>&1 &
```

Let replica 0 advance a few steps before starting replica 1.

## Start Replica 1 On `son-mi350x8`

Open a shell on `son-mi350x8`:

```bash
ssh son-mi350x8
```

Then run:

```bash
cd /scratch/longnguyen37/Primus

export PRIMUS_PATH=/scratch/longnguyen37/Primus
export REPORT_ROOT_REL=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic
export REPORT_ROOT=${PRIMUS_PATH}/${REPORT_ROOT_REL}
export RUN_ID=$(cat "${REPORT_ROOT}/CURRENT_RUN_ID")
export RUN_ROOT=${REPORT_ROOT}/${RUN_ID}
export EXP=${REPORT_ROOT_REL}/qwen3_30B_A3B-pretrain-1node.yaml
export DATA_PATH=/scratch/longnguyen37/Primus/data
export TORCHTITAN_PATH=/scratch/longnguyen37/Primus/third_party/torchtitan
export DOCKER_IMAGE=rocm/primus:v26.2

export MASTER_ADDR=10.130.0.2
export MASTER_PORT=12801
export NNODES=1
export NODE_RANK=0
export GPUS_PER_NODE=4
export HIP_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1
export NCCL_SOCKET_IFNAME=eth1
export GLOO_SOCKET_IFNAME=eth1

export TORCHFT_LIGHTHOUSE=http://10.130.0.13:29646
export TORCHFT_HOSTNAME=10.130.0.2
export TORCHFT_STORE_ADDR=10.130.0.2
export TORCHFT_STORE_PORT=12801
export TORCHFT_MANAGER_PORT=12901
export TORCHTITAN_FT_DEBUG_RUN_ID=${RUN_ID}_r1_son
export TORCHTITAN_FT_DEBUG_TENSOR_ROWS=2
export TORCHTITAN_FT_DEBUG_TENSOR_COLS=4
export RUST_LOG=info
export RUST_BACKTRACE=1

CONTAINER_NAME=primus-ft-${RUN_ID}-r1_son \
TRAIN_LOG=${RUN_ROOT}/logs/r1_son.train.log \
bash examples/run_local_pretrain.sh \
  --fault_tolerance.enable \
  --fault_tolerance.replica_id 1 \
  --fault_tolerance.group_size 2 \
  --fault_tolerance.min_replica_size 1 \
  --fault_tolerance.process_group_timeout_ms 120000 \
  --parallelism.data_parallel_replicate_degree 1 \
  --parallelism.data_parallel_shard_degree 4 \
  --parallelism.expert_parallel_degree 4 \
  --checkpoint.folder ${RUN_ROOT}/checkpoints/r1_son \
  --training.steps 10000 \
  > ${RUN_ROOT}/logs/r1_son.launcher.log 2>&1 &
```

Expected behavior: replica 1 starts at step 0, receives the current state from
replica 0, then both replicas continue from the same step and log the same
loss values.

## Kill Replica 1

From `vu`, after both replicas have trained together for a few steps:

```bash
cd /scratch/longnguyen37/Primus
export PRIMUS_PATH=/scratch/longnguyen37/Primus
export REPORT_ROOT=${PRIMUS_PATH}/examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic
export RUN_ID=$(cat "${REPORT_ROOT}/CURRENT_RUN_ID")

ssh son-mi350x8 "docker rm -f primus-ft-${RUN_ID}-r1_son"
```

Expected behavior: the lighthouse forms a new quorum with only replica 0.
Replica 0 keeps training because `min_replica_size=1`.

## Rejoin Replica 1

On `son-mi350x8`, rejoin with a new store port, manager port, container name,
log name, and checkpoint folder:

```bash
cd /scratch/longnguyen37/Primus

export PRIMUS_PATH=/scratch/longnguyen37/Primus
export REPORT_ROOT_REL=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic
export REPORT_ROOT=${PRIMUS_PATH}/${REPORT_ROOT_REL}
export RUN_ID=$(cat "${REPORT_ROOT}/CURRENT_RUN_ID")
export RUN_ROOT=${REPORT_ROOT}/${RUN_ID}
export EXP=${REPORT_ROOT_REL}/qwen3_30B_A3B-pretrain-1node.yaml
export DATA_PATH=/scratch/longnguyen37/Primus/data
export TORCHTITAN_PATH=/scratch/longnguyen37/Primus/third_party/torchtitan
export DOCKER_IMAGE=rocm/primus:v26.2

export MASTER_ADDR=10.130.0.2
export MASTER_PORT=12802
export NNODES=1
export NODE_RANK=0
export GPUS_PER_NODE=4
export HIP_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1
export NCCL_SOCKET_IFNAME=eth1
export GLOO_SOCKET_IFNAME=eth1

export TORCHFT_LIGHTHOUSE=http://10.130.0.13:29646
export TORCHFT_HOSTNAME=10.130.0.2
export TORCHFT_STORE_ADDR=10.130.0.2
export TORCHFT_STORE_PORT=12802
export TORCHFT_MANAGER_PORT=12902
export TORCHTITAN_FT_DEBUG_RUN_ID=${RUN_ID}_r1_son_rejoin
export TORCHTITAN_FT_DEBUG_TENSOR_ROWS=2
export TORCHTITAN_FT_DEBUG_TENSOR_COLS=4
export RUST_LOG=info
export RUST_BACKTRACE=1

CONTAINER_NAME=primus-ft-${RUN_ID}-r1_son_rejoin \
TRAIN_LOG=${RUN_ROOT}/logs/r1_son_rejoin.train.log \
bash examples/run_local_pretrain.sh \
  --fault_tolerance.enable \
  --fault_tolerance.replica_id 1 \
  --fault_tolerance.group_size 2 \
  --fault_tolerance.min_replica_size 1 \
  --fault_tolerance.process_group_timeout_ms 120000 \
  --parallelism.data_parallel_replicate_degree 1 \
  --parallelism.data_parallel_shard_degree 4 \
  --parallelism.expert_parallel_degree 4 \
  --checkpoint.folder ${RUN_ROOT}/checkpoints/r1_son_rejoin \
  --training.steps 10000 \
  > ${RUN_ROOT}/logs/r1_son_rejoin.launcher.log 2>&1 &
```

Expected behavior: the rejoined replica fetches state from replica 0, loads it,
and then both replicas continue from the same step.

## Stop The Run

After the elastic behavior has been verified:

```bash
cd /scratch/longnguyen37/Primus
export PRIMUS_PATH=/scratch/longnguyen37/Primus
export REPORT_ROOT=${PRIMUS_PATH}/examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic
export RUN_ID=$(cat "${REPORT_ROOT}/CURRENT_RUN_ID")

docker rm -f primus-ft-${RUN_ID}-r0_vu primus-ft-lighthouse-${RUN_ID}
ssh son-mi350x8 "docker rm -f primus-ft-${RUN_ID}-r1_son_rejoin"
```

## Recorded Evidence

Logs for the successful run are under:

```text
examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_20260601_185816/logs
```

Important files:

- `lighthouse.log`
- `r0_vu.launcher.log`
- `r0_vu.train.log`
- `r1_son.launcher.log`
- `r1_son.train.log`
- `r1_son_rejoin.launcher.log`
- `r1_son_rejoin.train.log`

Evidence summary:

- Replica 0 first trained alone. `lighthouse.log` shows quorum 1 with only
  `10.130.0.13:12900`, advancing through step 7.
- Replica 1 joined later. `lighthouse.log` shows quorum 2 with both
  `10.130.0.13:12900` and `10.130.0.2:12901`, with replica 0 at step 8 and
  replica 1 at step 0.
- `r1_son.train.log` shows `healing is required step=0, max_step=8`, then
  `applying pending state dict`, then `Loaded state dict`.
- After the first join, both replicas logged the same synced training values:
  step 9 loss `5.2169` and step 10 loss `5.4578`.
- After killing replica 1, `lighthouse.log` shows quorum 3 with only
  `10.130.0.13:12900`. Replica 0 continued training alone from step 10 through
  step 52.
- On rejoin, `r1_son_rejoin.train.log` shows
  `healing is required step=0, max_step=52`, then it fetched
  `http://vu:33675/checkpoint/52/full`, applied the state dict, and loaded it.
- After rejoin, both replicas logged the same synced training values:
  step 54 loss `1.9748`, grad norm `2.0690`; step 55 loss `1.9673`, grad norm
  `1.6406`.

Useful verification commands:

```bash
RUN_ROOT=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_20260601_185816

rg -n "healing is required step=0, max_step=8|Loaded state dict|step: +9|step: +10" \
  ${RUN_ROOT}/logs/r1_son.train.log

rg -n "quorum_id=3|peers need recovery from us|GET /checkpoint/52/full|step: +54|step: +55" \
  ${RUN_ROOT}/logs/r0_vu.train.log

rg -n "healing is required step=0, max_step=52|fetching checkpoint from http://vu:33675/checkpoint/52/full|Loaded state dict|step: +54|step: +55" \
  ${RUN_ROOT}/logs/r1_son_rejoin.train.log

rg -n "quorum_id: 2|quorum_id: 3|quorum_id: 4|2/2 participants healthy|1/1 participants healthy" \
  ${RUN_ROOT}/logs/lighthouse.log
```
