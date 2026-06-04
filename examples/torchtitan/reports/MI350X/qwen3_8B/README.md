# Qwen3 8B Torchtitan Pretrain Report

- Primus commit: `48623b008ebfd684dc14ebbd3f0b2e4ab23de8df`
- Model: `qwen3_8b`
- Hardware: MI350X
- Metrics source: based on training logs in this directory. Check `TRAIN_LOG` variable in below commands for the name

## Run Commands

### Single Node

```bash
EXP=examples/torchtitan/reports/MI350X/qwen3_8B/qwen3_8B-pretrain.yaml MASTER_PORT=9800 TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_8B/log_pretrain_torchtitan_qwen3_8B.txt bash examples/run_local_pretrain.sh
```

## Run Summary

Effective batch sizes below are taken from the trainer initialization log line. Runs configured with `global_batch_size: -1` are reported with the effective global batch size resolved by the trainer.

| Run | Log | World size | local_batch_size | global_batch_size | grad_accum | seq_len | steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Node | `log_pretrain_torchtitan_qwen3_8B.txt` | 8 | 2 | 128 | 8 | 8192 | 10 |

## Parallel Config

Parallel degrees below are resolved from the training log.

| Run | DP replicate | DP shard | TP | CP | PP | EP | ETP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Node | 8 | 1 | 1 | 1 | 1 | 1 | 1 |

## Step Metrics

### Single Node

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 11.9699 | 56.1803 | 225.56GiB (78.41%) | 1,903 | 113.98 | 4.96% |
| 2 | 11.2311 | 57.0324 | 260.21GiB (90.45%) | 15,206 | 910.96 | 39.61% |
| 3 | 19.5552 | 25.9011 | 260.21GiB (90.45%) | 15,310 | 917.19 | 39.88% |
| 4 | 16.1970 | 54.1722 | 260.21GiB (90.45%) | 15,443 | 925.15 | 40.22% |
| 5 | 12.0744 | 52.4137 | 260.21GiB (90.45%) | 15,416 | 923.52 | 40.15% |
| 6 | 11.8032 | 27.3527 | 260.21GiB (90.45%) | 15,321 | 917.82 | 39.91% |
| 7 | 11.3474 | 24.4934 | 260.21GiB (90.45%) | 15,237 | 912.81 | 39.69% |
| 8 | 9.8439 | 24.7794 | 260.21GiB (90.45%) | 15,340 | 918.95 | 39.95% |
| 9 | 8.1056 | 21.3448 | 260.21GiB (90.45%) | 15,288 | 915.82 | 39.82% |
| 10 | 6.9132 | 18.9748 | 260.21GiB (90.45%) | 15,236 | 912.75 | 39.68% |
