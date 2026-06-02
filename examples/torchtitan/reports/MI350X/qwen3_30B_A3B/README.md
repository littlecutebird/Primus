# Qwen3 30B-A3B Torchtitan Pretrain Report

- Primus commit: `ca20399d0f1a880ebdab7573bc9e5cb8d7afd204`
- Model: `qwen3_30b_a3b`
- Hardware: MI350X
- Metrics source: based on training logs in this directory. Check `TRAIN_LOG` variable in below commands for the name

## Run Commands

### 4 GPUs

```bash
EXP=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/qwen3_30B_A3B-pretrain-4gpus.yaml GPUS_PER_NODE=4 HIP_VISIBLE_DEVICES=0,1,2,3 MASTER_PORT=9800 TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/log_pretrain_torchtitan_qwen3_30B_A3B_4gpus_EP4.txt bash examples/run_local_pretrain.sh
```

### Single Node

```bash
EXP=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/qwen3_30B_A3B-pretrain-1node.yaml MASTER_PORT=9800 TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/log_pretrain_torchtitan_qwen3_30B_A3B_1node_EP8.txt bash examples/run_local_pretrain.sh
```

### 2 Nodes

Node vu:

```bash
MASTER_ADDR=10.130.0.13 MASTER_PORT=9800 NNODES=2 NODE_RANK=0 GPUS_PER_NODE=8 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 USING_AINIC=1 NCCL_IB_GID_INDEX=0 NCCL_SOCKET_IFNAME=eth1 GLOO_SOCKET_IFNAME=eth1 EXP=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/qwen3_30B_A3B-pretrain-2nodes.yaml TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/log_pretrain_torchtitan_qwen3_30B_A3B_2nodes_node0.txt bash examples/run_local_pretrain.sh
```

Node son:

```bash
MASTER_ADDR=10.130.0.13 MASTER_PORT=9800 NNODES=2 NODE_RANK=1 GPUS_PER_NODE=8 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 USING_AINIC=1 NCCL_IB_GID_INDEX=0 NCCL_SOCKET_IFNAME=eth1 GLOO_SOCKET_IFNAME=eth1 EXP=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/qwen3_30B_A3B-pretrain-2nodes.yaml TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_30B_A3B/log_pretrain_torchtitan_qwen3_30B_A3B_2nodes_node1.txt bash examples/run_local_pretrain.sh
```

## Run Summary

Effective batch sizes below are taken from the trainer initialization log line. Runs configured with `global_batch_size: -1` are reported with the effective global batch size resolved by the trainer.

| Run | Log | World size | local_batch_size | global_batch_size | grad_accum | seq_len | steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 GPUs | `log_pretrain_torchtitan_qwen3_30B_A3B_4gpus_EP4.txt` | 4 | 8 | 32 | 1 | 4096 | 10 |
| Single Node | `log_pretrain_torchtitan_qwen3_30B_A3B_1node_EP8.txt` | 8 | 8 | 512 | 8 | 4096 | 10 |
| 2 Nodes | `log_pretrain_torchtitan_qwen3_30B_A3B_2nodes_node0.txt` | 16 | 8 | 128 | 1 | 4096 | 10 |

## Parallel Config

| Run | DP replicate | DP shard | TP | CP | PP | EP | ETP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 GPUs | 1 | 4 | 1 | 1 | 1 | 4 | 1 |
| Single Node | 1 | 8 | 1 | 1 | 1 | 8 | 1 |
| 2 Nodes | 2 | 8 | 1 | 1 | 1 | 8 | 1 |

## Step Metrics

### 4 GPUs

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.2780 | 67.2931 | 117.21GiB (40.74%) | 537 | 12.39 | 0.54% |
| 2 | 8.3026 | 79.4275 | 163.21GiB (56.73%) | 5,330 | 123.04 | 5.35% |
| 3 | 16.1445 | 75.9788 | 163.21GiB (56.73%) | 5,306 | 122.47 | 5.32% |
| 4 | 10.3650 | 32.7087 | 163.21GiB (56.73%) | 5,062 | 116.84 | 5.08% |
| 5 | 8.2170 | 37.8560 | 163.21GiB (56.73%) | 4,964 | 114.58 | 4.98% |
| 6 | 6.1978 | 15.8860 | 163.21GiB (56.73%) | 4,947 | 114.19 | 4.96% |
| 7 | 5.4799 | 12.9764 | 163.21GiB (56.73%) | 4,965 | 114.61 | 4.98% |
| 8 | 4.9138 | 11.6546 | 163.21GiB (56.73%) | 4,896 | 113.01 | 4.91% |
| 9 | 4.4253 | 11.3571 | 163.21GiB (56.73%) | 4,858 | 112.13 | 4.88% |
| 10 | 4.0426 | 11.4516 | 163.21GiB (56.73%) | 4,949 | 114.24 | 4.97% |

### Single Node

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.0120 | 69.8448 | 82.27GiB (28.60%) | 2,549 | 58.84 | 2.56% |
| 2 | 7.4302 | 70.3172 | 109.22GiB (37.96%) | 5,361 | 123.74 | 5.38% |
| 3 | 15.1895 | 54.6076 | 109.22GiB (37.96%) | 5,107 | 117.89 | 5.13% |
| 4 | 9.5178 | 26.4486 | 109.22GiB (37.96%) | 4,738 | 109.36 | 4.75% |
| 5 | 6.9940 | 16.8028 | 109.22GiB (37.96%) | 4,856 | 112.08 | 4.87% |
| 6 | 5.6919 | 14.1660 | 109.22GiB (37.96%) | 4,743 | 109.47 | 4.76% |
| 7 | 5.0166 | 12.0780 | 109.22GiB (37.96%) | 4,788 | 110.51 | 4.80% |
| 8 | 4.4700 | 12.2407 | 109.22GiB (37.96%) | 4,749 | 109.61 | 4.77% |
| 9 | 3.8993 | 11.1908 | 109.22GiB (37.96%) | 4,799 | 110.77 | 4.82% |
| 10 | 3.4659 | 9.9058 | 109.22GiB (37.96%) | 4,791 | 110.60 | 4.81% |

### 2 Nodes

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.4303 | 68.7980 | 76.89GiB (26.73%) | 366 | 8.45 | 0.37% |
| 2 | 8.1731 | 81.1593 | 109.11GiB (37.92%) | 5,117 | 118.11 | 5.14% |
| 3 | 16.9228 | 66.1538 | 109.11GiB (37.92%) | 4,881 | 112.67 | 4.90% |
| 4 | 9.6663 | 26.8118 | 109.11GiB (37.92%) | 4,629 | 106.86 | 4.65% |
| 5 | 6.6235 | 13.1476 | 109.11GiB (37.92%) | 4,729 | 109.16 | 4.75% |
| 6 | 5.8690 | 13.6413 | 109.11GiB (37.92%) | 4,758 | 109.83 | 4.78% |
| 7 | 5.2223 | 12.8566 | 109.11GiB (37.92%) | 4,826 | 111.40 | 4.84% |
| 8 | 4.5520 | 13.9072 | 109.11GiB (37.92%) | 4,805 | 110.92 | 4.82% |
| 9 | 3.8774 | 12.5785 | 109.11GiB (37.92%) | 4,884 | 112.73 | 4.90% |
| 10 | 3.3591 | 10.2554 | 109.11GiB (37.92%) | 4,781 | 110.36 | 4.80% |


## Profile location

- 4 GPUs: `/scratch/longnguyen37/Primus/examples/torchtitan/reports/MI350X/qwen3_30B_A3B/profile_4gpus` on node `vu`
