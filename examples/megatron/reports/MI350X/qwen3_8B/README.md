# Qwen3 8B Megatron BF16 Pretrain Report

- Primus commit: `ca20399d0f1a880ebdab7573bc9e5cb8d7afd204`
- Model: `qwen3_8B`
- Hardware: MI350X
- Metrics source: based on training logs in this directory. Check `TRAIN_LOG` variable in below commands for the name.

## Run Commands

### Single Node

```bash
EXP=examples/megatron/reports/MI350X/qwen3_8B/qwen3_8B-BF16-pretrain.yaml MASTER_PORT=9800 TRAIN_LOG=examples/megatron/reports/MI350X/qwen3_8B/log_pretrain_megatron_qwen3_8B.txt bash examples/run_local_pretrain.sh
```

## Run Summary

Effective values below are taken from the final backend args and training metrics in the log.

| Run | Log | World size | micro_batch_size | global_batch_size | grad_accum | seq_len | train_iters |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Node | `log_pretrain_megatron_qwen3_8B.txt` | 8 | 2 | 128 | 8 | 8192 | 50 |

## Parallel Config

| Run | DP size | DP sharding | TP | PP | CP | EP | ETP | Sequence parallel |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| Single Node | 8 | `no_shard` | 1 | 1 | 1 | 1 | `None` | `False` |

## Step Metrics

Metrics are sampled from iteration 1 and then every 5 iterations. MFU is computed from the logged per-GPU TFLOP/s using the MI350X peak of 2300 TFLOP/s.

### Single Node

| Iter | Consumed samples | LM loss | Grad norm | Elapsed ms | TFLOP/s/GPU | Tokens/s/GPU | MFU | HIP memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 128 | 11.9155 | 6.492 | 36,962.7 | 184.9 | N/A | 8.04% | 144.92GB (50.37%) |
| 5 | 640 | 10.5255 | 23.704 | 7,835.8 | 872.3 | 16,727.3 | 37.93% | 152.92GB (53.16%) |
| 10 | 1,280 | 7.31485 | 54.838 | 7,885.9 | 866.7 | 16,621.1 | 37.68% | 152.92GB (53.16%) |
| 15 | 1,920 | 3.70402 | 79.693 | 7,871.6 | 868.3 | 16,651.3 | 37.75% | 152.92GB (53.16%) |
| 20 | 2,560 | 1.36816 | 37.038 | 7,873.7 | 868.1 | 16,646.8 | 37.74% | 152.92GB (53.16%) |
| 25 | 3,200 | 0.55981 | 13.937 | 7,878.3 | 867.6 | 16,637.1 | 37.72% | 152.92GB (53.16%) |
| 30 | 3,840 | 0.276875 | 6.084 | 7,880.9 | 867.3 | 16,631.6 | 37.71% | 152.92GB (53.16%) |
| 35 | 4,480 | 0.15405 | 2.778 | 7,887.4 | 866.6 | 16,617.9 | 37.68% | 152.92GB (53.16%) |
| 40 | 5,120 | 0.101782 | 1.452 | 7,886.5 | 866.7 | 16,619.8 | 37.68% | 152.92GB (53.16%) |
| 45 | 5,760 | 0.115181 | 1.768 | 7,898.0 | 865.4 | 16,595.6 | 37.63% | 152.92GB (53.16%) |
| 50 | 6,400 | 0.0982439 | 1.546 | 7,890.3 | 866.3 | 16,611.8 | 37.67% | 152.92GB (53.16%) |
