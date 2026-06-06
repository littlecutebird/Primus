# Qwen3 30B-A3B TorchFT Two-Node Fault-Tolerant DDP Run

This directory contains the scripts and logs for a TorchTitan + TorchFT
fault-tolerant DDP pretrain run with two replica groups on two MI350X nodes.

Fault-tolerant DDP here means each replica group has a full model copy. When
both groups are healthy, TorchFT synchronizes gradients across the groups. If
one group fails, the remaining group keeps training because `min_replica_size`
is `1`. A failed group can later rejoin by fetching state from the healthy
group and resuming from that step.

## Recorded Setup

- Run root: `examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651`
- Config: `examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B-pretrain-1node.yaml`
- Docker image: `rocm/primus:v26.2`
- Lighthouse node: `vu`, IP `10.130.0.13`, port `29831`
- Replica 0: `vu`, GPUs `0,1,2,3`, `replica_id=0`
- Replica 1: `son-mi350x8`, GPUs `0,1,2,3`, `replica_id=1`
- Rejoin replica: `son-mi350x8`, GPUs `0,1,2,3`, `replica_id=1`
- TorchFT: `group_size=2`, `min_replica_size=1`, `process_group_timeout_ms=120000`

Training settings from the recorded logs:

- `local_batch_size=8`
- runtime `global_batch_size=64`
- `seq_len=4096`
- `steps=50`
- dataset config `c4`, with the Primus mock HuggingFace dataset patch enabled
- parallelism per replica: `dp_replicate=1`, `dp_shard=4`, `tp=1`, `cp=1`, `ep=4`, `etp=1`

The launch scripts are host-specific. If you rerun on different nodes, edit the
hard-coded addresses and interfaces in the scripts first:

- `10.130.0.13` for `vu`
- `10.130.0.2` for `son-mi350x8`
- `eth1` for `GLOO_SOCKET_IFNAME` and `NCCL_SOCKET_IFNAME`
- ports `29831`, `13231`, `13232`, `13233`, `13331`, `13332`, `13333`

## Rerun

Run all commands from the Primus repo root:

```bash
cd /scratch/longnguyen37/Primus
```

The scripts write logs and pids back into this directory. Move or copy the
existing `logs/` and `pids/` first if you need to preserve them exactly.

Start the TorchFT lighthouse on `vu`:

```bash
bash examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/launch_lighthouse_vu.sh
```

Start replica 0 on `vu`:

```bash
bash examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/launch_r0_vu.sh
```

Start replica 1 on `son-mi350x8`:

```bash
ssh son-mi350x8
cd /scratch/longnguyen37/Primus
bash examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/launch_r1_son.sh
```

To simulate the replica-1 failure, stop the original replica-1 container from
`vu`:

```bash
ssh son-mi350x8 "docker rm -f primus-ft-qwen3-30b-a3b-2node-perfverify-r1-son-20260602-055651"
```

Replica 0 should keep training after the replica-1 container is removed. Once
replica 0 has advanced a few more steps, rejoin replica 1 from `son-mi350x8`:

```bash
ssh son-mi350x8
cd /scratch/longnguyen37/Primus
bash examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/launch_r1_son_rejoin.sh
```

Stop all containers from `vu`:

```bash
bash examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/stop_run.sh
```

## Logs

Main logs:

- `logs/lighthouse.log`
- `logs/r0_vu.train.log`
- `logs/r1_son.train.log`
- `logs/r1_son_rejoin.train.log`
- `logs/r0_vu.console.log`
- `logs/r1_son.console.log`
- `logs/r1_son_rejoin.console.log`

Useful live checks:

```bash
tail -f examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/logs/lighthouse.log
```

```bash
tail -f examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/logs/r0_vu.train.log
```

```bash
tail -f examples/torchtitan/reports/MI350X/qwen3_30B_A3B_elastic/qwen3_30B_A3B_elastic_2nodes_perfverify_20260602_055651/logs/r1_son_rejoin.train.log
```

You can also open `localhost:29381` to see Lighthouse Dashboard, which will show the status of replicas including current steps, world size, IP

## What To Verify

The recorded run shows these fault-tolerance phases:

- Replica 0 starts first and forms one-replica quorums.
- Replica 1 joins and recovers state from replica 0. In
  `logs/r1_son.train.log`, look for `healing is required step=0, max_step=9`
  and `fetching checkpoint from http://vu:33637/checkpoint/9/full`.
- Replica 1 fails or is removed. In `logs/lighthouse.log`, quorum changes back
  to a single participant, and replica 0 continues forming one-replica quorums.
- Replica 1 rejoins. In `logs/r1_son_rejoin.train.log`, look for
  `healing is required step=0, max_step=42` and
  `fetching checkpoint from http://vu:33637/checkpoint/42/full`.
- After rejoin, both replicas participate in the same quorum again. In
  `logs/lighthouse.log`, quorum `6` contains both replica addresses at steps
  `42` through `46`.
- The two replicas log the same post-rejoin step. For example,
  `logs/r0_vu.train.log` and `logs/r1_son_rejoin.train.log` both show
  `step: 47` with `loss: 2.2115`.

