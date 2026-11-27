# AeroGuard AI - optimization report (FD001)

All numbers below are measured by the project's own scripts; nothing is hand-entered.

## FP32 vs INT8 (student = `baseline`, TFLite)

| Metric | FP32 | INT8 | Change |
|---|---|---|---|
| Model size (KB) | 75.9 | 26.1 | -65.6% |
| Test RMSE (true RUL) | 15.180 | 14.903 | -1.8% |
| Test MAE | 11.647 | 11.457 | -1.6% |
| Test R2 | 0.867 | 0.871 | +0.6% |
| Test NASA score | 314.707 | 298.054 | -5.3% |
| Val RMSE (capped RUL) | 13.227 | 13.250 | +0.2% |
| Latency mean (ms) | 0.017 | 0.051 | +207.3% |
| Latency median (ms) | 0.016 | 0.050 | +208.6% |
| Latency p95 (ms) | 0.017 | 0.056 | +232.8% |
| Memory: RSS delta from model (MB) | 1.1 | 1.2 | +9.1% |

INT8 vs FP32 predictions on the test set: mean |diff| = 0.55 cycles, max |diff| = 10.12, correlation = 0.9996.

Exported INT8 file: input `int8`, output `int8`, conv/dense weight tensors `{'int8': 4}`, ops `{'EXPAND_DIMS': 4, 'CONV_2D': 2, 'RESHAPE': 5, 'MAX_POOL_2D': 2, 'SHAPE': 1, 'STRIDED_SLICE': 1, 'PACK': 1, 'FULLY_CONNECTED': 2}`. All conv/dense weights INT8: **True**.

## Teacher vs student

| Model | Test RMSE | Test MAE | Test R2 | NASA | Params | Train time (s) | File (KB, Keras) |
|---|---|---|---|---|---|---|---|
| Teacher LSTM | 17.51 | 12.99 | 0.822 | 408 | 33,985 | 97.1 | 169.6 |
| Student baseline | 15.18 | 11.65 | 0.867 | 315 | 18,081 | 15.0 | 120.7 |
| Student distilled | 15.83 | 11.76 | 0.855 | 335 | 18,081 | 18.1 | 120.7 |

## Edge latency and memory

Machine: Windows-10-10.0.26300-SP0, 32 logical CPUs, 16.9 GB RAM, TensorFlow 2.16.2, 1 inference thread. Single-window inference, warm-up discarded.

| Model | Runtime | Size (KB) | Mean (ms) | Median (ms) | p95 (ms) | RSS delta (MB) |
|---|---|---|---|---|---|---|
| teacher_lstm_keras_fp32 | tensorflow-keras | 169.6 | 226.181 | 198.896 | 451.697 | 31.2 |
| student_baseline_keras_fp32 | tensorflow-keras | 120.7 | 10.148 | 9.021 | 15.186 | 28.2 |
| student_tflite_fp32 | tensorflow-lite | 75.9 | 0.017 | 0.016 | 0.017 | 1.1 |
| student_tflite_int8 | tensorflow-lite | 26.1 | 0.051 | 0.050 | 0.056 | 1.2 |
| student_pruned30_int8 | tensorflow-lite | 26.5 | 0.074 | 0.049 | 0.085 | 1.1 |
| student_pruned50_int8 | tensorflow-lite | 26.5 | 0.051 | 0.050 | 0.057 | 1.1 |
| student_pruned70_int8 | tensorflow-lite | 26.5 | 0.050 | 0.049 | 0.054 | 1.2 |

Preprocessing (timed separately): mean 2.062 ms, median 1.993, p95 2.221.
These latencies were measured on the machine above only; they are not claims about Raspberry Pi or any other device.

## Pruning (unstructured magnitude pruning + fine-tuning, then INT8)

Sparsity is not storage reduction: dense `.tflite` files store every zero, so only the gzip column can shrink.

| Sparsity | Zero weights | INT8 file (KB) | INT8 gzip (KB) | INT8 test RMSE | vs unpruned RMSE |
|---|---|---|---|---|---|
| 0% (reference) | 0 | 26.1 | 20.0 | 14.90 | - |
| 30% (actual 30.0%) | 5,327 | 26.5 | 17.6 | 14.70 | -1.3% |
| 50% (actual 50.0%) | 8,880 | 26.5 | 15.1 | 14.84 | -0.4% |
| 70% (actual 70.0%) | 12,431 | 26.5 | 11.4 | 16.04 | +7.6% |
