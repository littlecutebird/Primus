# Qwen3 30B-A3B TorchTitan C4 BF16 Experiments

- Model: `qwen3_30b_a3b`
- Hardware: MI350X
- Dataset: `c4` from `allenai/c4` with `mock_data: false`
- Checkpointing: disabled
- Primus Turbo: enabled
- Peak FLOPS used for MFU: `2.300e+15`
- Metrics source: training logs in this directory
- Training dtype: bfloat16

## Run Commands

```bash
EXP=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_dataset_c4_trainbf16/qwen3_30B_A3B-pretrain-8gpus-real-data-bf16-ep8-fsdp8-timing.yaml GPUS_PER_NODE=8 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT=9820 PRIMUS_LOG_MICROBATCH_TIMING=1 TRAIN_LOG=examples/torchtitan/reports/MI350X/qwen3_30B_A3B_dataset_c4_trainbf16/log_pretrain_torchtitan_qwen3_30B_A3B_real_data_bf16_ep8_fsdp8_lbs32_timing_8gpus.txt bash examples/run_local_pretrain.sh
```

## Run Summary


| Run | Log | World size | training.dtype | local_batch_size | global_batch_size | grad_accum | seq_len | steps | Final TFLOPS | Final MFU |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 GPUs BF16 | `log_pretrain_torchtitan_qwen3_30B_A3B_real_data_bf16_ep8_fsdp8_lbs32_timing_8gpus.txt` | 8 | `bfloat16` | 32 | 256 | 1 | 4096 | 10 | 118.95 | 5.17% |

## Parallel Config

| Run | DP replicate | DP shard | TP | CP | PP | EP | ETP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 GPUs BF16 timing | 1 | 8 | 1 | 1 | 1 | 8 | 1 |

## Microbatch Timing

The 8-GPU BF16 run was launched with `PRIMUS_LOG_MICROBATCH_TIMING=1`. Each step has one microbatch of `131072` tokens (`local_batch_size * seq_len = 32 * 4096`).

| Scope | Samples | Avg data load | Avg train |
| --- | ---: | ---: | ---: |
| All steps | 10 | 0.218064s | 31.542467s |
| Steps 2-10 | 9 | 0.187914s | 25.569852s |

| Step | Data load | Train | Tokens |
| ---: | ---: | ---: | ---: |
| 1 | 0.489410s | 85.296003s | 131072 |
| 2 | 0.186274s | 25.850948s | 131072 |
| 3 | 0.194513s | 25.381607s | 131072 |
| 4 | 0.182932s | 25.192605s | 131072 |
| 5 | 0.183745s | 25.995677s | 131072 |
| 6 | 0.184703s | 26.501002s | 131072 |
| 7 | 0.193449s | 25.334750s | 131072 |
| 8 | 0.220296s | 25.390561s | 131072 |
| 9 | 0.160349s | 25.271422s | 131072 |
| 10 | 0.184965s | 25.210098s | 131072 |

## Step Metrics

### 8 GPUs BF16 Timing

| Step | Loss | Grad norm | Memory | TPS | TFLOPS | MFU |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 12.4666 | 3.4844 | 267.95GiB (93.14%) | 1,502 | 34.68 | 1.51% |
| 2 | 11.8033 | 3.5156 | 267.95GiB (93.14%) | 5,026 | 116.01 | 5.04% |
| 3 | 10.7295 | 3.9844 | 243.52GiB (84.65%) | 5,116 | 118.09 | 5.13% |
| 4 | 9.7144 | 3.2969 | 263.39GiB (91.55%) | 5,157 | 119.04 | 5.18% |
| 5 | 9.0579 | 2.5156 | 283.34GiB (98.49%) | 4,999 | 115.38 | 5.02% |
| 6 | 8.6447 | 3.9531 | 283.34GiB (98.49%) | 4,904 | 113.19 | 4.92% |
| 7 | 8.4079 | 3.3594 | 237.25GiB (82.47%) | 5,126 | 118.32 | 5.14% |
| 8 | 8.2547 | 2.8906 | 237.25GiB (82.47%) | 5,110 | 117.94 | 5.13% |
| 9 | 8.1442 | 2.5625 | 237.25GiB (82.47%) | 5,145 | 118.77 | 5.16% |
| 10 | 8.0909 | 2.0938 | 237.25GiB (82.47%) | 5,153 | 118.95 | 5.17% |
