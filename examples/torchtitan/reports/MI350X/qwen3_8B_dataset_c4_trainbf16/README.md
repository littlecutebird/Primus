# Qwen3 8B TorchTitan C4 BF16 Experiments

- Model: `qwen3_8b`
- Hardware: MI350X
- Dataset: `c4` from `allenai/c4` with `mock_data: false`
- Runtime dtype: `bfloat16`
- Mixed precision reduce: `float32`
- Checkpointing: disabled
- Primus Turbo: enabled
- Peak FLOPS used for MFU: `2.300e+15`
- Metrics source: training logs in this directory

This directory includes several single-GPU `local_batch_size` probes on GPU 7. The current YAML corresponds to the successful `local_batch_size=4`, `global_batch_size=32`, `seq_len=8192` run.

## Run Command

The timing run can be reproduced with:

```bash
EXP=examples/torchtitan/reports/MI350X/qwen3_8B_dataset_c4_trainbf16/qwen3_8B-pretrain-real-data.yaml GPUS_PER_NODE=1 HIP_VISIBLE_DEVICES=7 MASTER_PORT=9800 PRIMUS_LOG_MICROBATCH_TIMING=1 TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_8B_dataset_c4_trainbf16/log_pretrain_torchtitan_qwen3_8B_real_data_trainbf16_gpu7_lbs4_microbatch_timing.txt bash examples/run_local_pretrain.sh
```

## Run Summary

| Run | Log | World size | local_batch_size | global_batch_size | grad_accum | seq_len | steps | Status | Final TFLOPS | Final MFU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| LBS 128 probe | `log_pretrain_torchtitan_qwen3_8B_real_data_trainbf16_gpu7_lbs128.txt` | 1 | 128 | 1024 | 8 | 8192 | 10 | OOM before step metrics | - | - |
| LBS 8 probe | `log_pretrain_torchtitan_qwen3_8B_real_data_trainbf16_gpu7_lbs8.txt` | 1 | 8 | 64 | 8 | 8192 | 10 | OOM before step metrics | - | - |
| LBS 4 | `log_pretrain_torchtitan_qwen3_8B_real_data_trainbf16_gpu7_lbs4.txt` | 1 | 4 | 32 | 8 | 8192 | 10 | Completed | 1129.64 | 49.11% |
| LBS 4 timing | `log_pretrain_torchtitan_qwen3_8B_real_data_trainbf16_gpu7_lbs4_microbatch_timing.txt` | 1 | 4 | 32 | 8 | 8192 | 10 | Completed | 1107.80 | 48.17% |
| LBS 2 | `log_pretrain_torchtitan_qwen3_8B_real_data_trainbf16_gpu7_lbs2.txt` | 1 | 2 | 128 | 64 | 8192 | 10 | Completed | 1113.51 | 48.41% |

## Parallel Config

All runs in this directory use the same single-GPU parallel config.

| DP replicate | DP shard | TP | CP | PP | EP | ETP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 | 1 | 1 | 1 |

## OOM Probes

- `local_batch_size=128`, `global_batch_size=1024`: OOM while trying to allocate `8.00GiB`; the log shows only `1.93GiB` free on a `287.69GiB` MI350X.
- `local_batch_size=8`, `global_batch_size=64`: OOM while trying to allocate `512.00MiB`; the log shows `180.00MiB` free.

## Microbatch Timing

The timing run was launched with `PRIMUS_LOG_MICROBATCH_TIMING=1`. Each microbatch has `32768` tokens (`local_batch_size * seq_len = 4 * 8192`) and there are `8` microbatches per optimizer step.

| Scope | Samples | Avg data load | Avg train |
| --- | ---: | ---: | ---: |
| All microbatches | 80 | 0.054321s | 2.387769s |
| Steps 2-10 | 72 | 0.049349s | 1.708304s |

## Step Metrics

### LBS 4 Timing

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.3520 | 4.1250 | 204.16GiB (70.97%) | 3,776 | 226.23 | 9.84% |
| 2 | 10.1847 | 4.5625 | 233.48GiB (81.16%) | 18,391 | 1101.73 | 47.90% |
| 3 | 18.1225 | 5.0938 | 233.48GiB (81.16%) | 18,677 | 1118.88 | 48.65% |
| 4 | 17.4980 | 5.1562 | 233.48GiB (81.16%) | 18,666 | 1118.21 | 48.62% |
| 5 | 15.4673 | 5.0312 | 233.48GiB (81.16%) | 18,672 | 1118.58 | 48.63% |
| 6 | 13.4439 | 11.3125 | 233.48GiB (81.16%) | 18,563 | 1112.04 | 48.35% |
| 7 | 12.7093 | 29.8750 | 233.48GiB (81.16%) | 18,575 | 1112.73 | 48.38% |
| 8 | 11.8530 | 22.3750 | 233.48GiB (81.16%) | 18,497 | 1108.10 | 48.18% |
| 9 | 11.2894 | 15.0625 | 233.48GiB (81.16%) | 18,435 | 1104.36 | 48.02% |
| 10 | 11.0628 | 14.6875 | 233.48GiB (81.16%) | 18,492 | 1107.80 | 48.17% |

### LBS 2

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.4498 | 5.0000 | 116.58GiB (40.52%) | 9,516 | 570.09 | 24.79% |
| 2 | 9.8856 | 4.9062 | 147.00GiB (51.10%) | 19,232 | 1152.08 | 50.09% |
| 3 | 20.1992 | 5.3125 | 147.00GiB (51.10%) | 18,861 | 1129.89 | 49.13% |
| 4 | 11.8045 | 38.0000 | 147.00GiB (51.10%) | 19,268 | 1154.27 | 50.19% |
| 5 | 11.2989 | 26.2500 | 147.00GiB (51.10%) | 19,285 | 1155.30 | 50.23% |
| 6 | 10.7338 | 22.2500 | 147.00GiB (51.10%) | 19,244 | 1152.85 | 50.12% |
| 7 | 9.9153 | 13.2500 | 147.00GiB (51.10%) | 19,289 | 1155.52 | 50.24% |
| 8 | 9.5328 | 7.1562 | 147.00GiB (51.10%) | 19,296 | 1155.96 | 50.26% |
| 9 | 9.3009 | 4.2812 | 147.00GiB (51.10%) | 19,302 | 1156.31 | 50.27% |
| 10 | 9.2536 | 2.8906 | 147.00GiB (51.10%) | 18,588 | 1113.51 | 48.41% |
