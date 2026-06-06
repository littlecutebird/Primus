# Qwen3 8B TorchTitan C4 Experiment

- Model: `qwen3_8b`
- Hardware: MI350X
- Dataset: `c4` from `allenai/c4` with `mock_data: false`
- Runtime `training.dtype`: `float32`
- Mixed precision parameter dtype: `bfloat16`
- Mixed precision reduce dtype: `float32`
- Checkpointing: disabled
- Primus Turbo: enabled
- Peak FLOPS used for MFU: `2.300e+15`
- Metrics source: `log_pretrain_torchtitan_qwen3_8B_real_data.txt`

## Run Command

```bash
EXP=examples/torchtitan/reports/MI350X/qwen3_8B_dataset_c4/qwen3_8B-pretrain-real-data.yaml GPUS_PER_NODE=8 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT=9800 TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_8B_dataset_c4/log_pretrain_torchtitan_qwen3_8B_real_data.txt bash examples/run_local_pretrain.sh
```

## Run Summary

Effective batch sizes are taken from the trainer initialization log line.

| Log | World size | local_batch_size | global_batch_size | grad_accum | seq_len | steps | Final TFLOPS | Final MFU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `log_pretrain_torchtitan_qwen3_8B_real_data.txt` | 8 | 2 | 128 | 8 | 8192 | 10 | 934.92 | 40.65% |

## Parallel Config

| DP replicate | DP shard | TP | CP | PP | EP | ETP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 1 | 1 | 1 | 1 | 1 |

## Step Metrics

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.4065 | 4.6465 | 199.75GiB (69.43%) | 1,881 | 112.66 | 4.90% |
| 2 | 17.3411 | 84.9358 | 261.19GiB (90.79%) | 15,514 | 929.39 | 40.41% |
| 3 | 14.4268 | 32.8463 | 261.19GiB (90.79%) | 15,412 | 923.27 | 40.14% |
| 4 | 11.8150 | 11.3828 | 261.19GiB (90.79%) | 15,475 | 927.03 | 40.31% |
| 5 | 24.5932 | 62.9001 | 261.19GiB (90.79%) | 15,568 | 932.63 | 40.55% |
| 6 | 12.6196 | 42.1161 | 261.19GiB (90.79%) | 15,537 | 930.79 | 40.47% |
| 7 | 11.5654 | 6.8918 | 261.19GiB (90.79%) | 15,537 | 930.78 | 40.47% |
| 8 | 11.1345 | 5.5581 | 261.19GiB (90.79%) | 15,560 | 932.15 | 40.53% |
| 9 | 10.6725 | 4.6993 | 261.19GiB (90.79%) | 15,601 | 934.58 | 40.63% |
| 10 | 10.3284 | 4.4739 | 261.19GiB (90.79%) | 15,606 | 934.92 | 40.65% |
