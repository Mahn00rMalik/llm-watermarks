# Watermark attack results

Generator `Qwen/Qwen2.5-0.5B`, attacker `Qwen/Qwen2.5-0.5B`, oracle `Qwen/Qwen3-1.7B`. 24 prompts, 200 new tokens each, temperature 0.7, gamma 0.5, delta 2.0, h 4 (Alg 3), detection threshold z > 4.0.

TPR = fraction of watermarked texts still detected. AUC = ROC-AUC vs. un-watermarked texts. eps = fraction of words edited.

| Algorithm | Attack | eps | words edited | mean z (± std) | green fraction | TPR | AUC | oracle PPL |
|---|---|---|---|---|---|---|---|---|
| Alg 1: Hard red list | none | 0.00 | 0.0 | 14.07 ± 0.17 | 1.00 | 1.00 | 1.000 | 15.84 |
| Alg 1: Hard red list | insertion | 0.10 | 16.6 | 12.16 ± 0.57 | 0.91 | 1.00 | 1.000 | 29.53 |
| Alg 1: Hard red list | insertion | 0.30 | 50.2 | 8.67 ± 0.82 | 0.77 | 1.00 | 1.000 | 60.33 |
| Alg 1: Hard red list | insertion | 0.50 | 83.7 | 6.04 ± 1.35 | 0.68 | 0.88 | 1.000 | 85.91 |
| Alg 1: Hard red list | deletion | 0.10 | 16.6 | 12.20 ± 0.53 | 0.95 | 1.00 | 1.000 | 30.64 |
| Alg 1: Hard red list | deletion | 0.30 | 50.2 | 8.88 ± 0.98 | 0.86 | 1.00 | 1.000 | 88.65 |
| Alg 1: Hard red list | deletion | 0.50 | 83.7 | 5.93 ± 1.20 | 0.78 | 1.00 | 1.000 | 231.10 |
| Alg 1: Hard red list | substitution | 0.10 | 16.6 | 11.58 ± 0.54 | 0.91 | 1.00 | 1.000 | 29.64 |
| Alg 1: Hard red list | substitution | 0.30 | 50.2 | 7.41 ± 0.82 | 0.76 | 1.00 | 1.000 | 74.78 |
| Alg 1: Hard red list | substitution | 0.50 | 83.7 | 4.10 ± 1.29 | 0.65 | 0.42 | 0.987 | 137.30 |
| Alg 2: Soft red list | none | 0.00 | 0.0 | 6.93 ± 1.02 | 0.75 | 1.00 | 1.000 | 8.29 |
| Alg 2: Soft red list | insertion | 0.10 | 16.3 | 5.88 ± 0.95 | 0.70 | 1.00 | 1.000 | 19.03 |
| Alg 2: Soft red list | insertion | 0.30 | 49.2 | 3.82 ± 1.04 | 0.62 | 0.50 | 0.988 | 47.91 |
| Alg 2: Soft red list | insertion | 0.50 | 81.8 | 2.25 ± 1.00 | 0.57 | 0.04 | 0.856 | 78.44 |
| Alg 2: Soft red list | deletion | 0.10 | 16.3 | 6.09 ± 1.01 | 0.73 | 0.92 | 1.000 | 18.21 |
| Alg 2: Soft red list | deletion | 0.30 | 49.2 | 4.17 ± 0.84 | 0.67 | 0.71 | 0.997 | 56.68 |
| Alg 2: Soft red list | deletion | 0.50 | 81.8 | 2.77 ± 0.81 | 0.63 | 0.08 | 0.936 | 156.84 |
| Alg 2: Soft red list | substitution | 0.10 | 16.3 | 5.65 ± 0.98 | 0.70 | 0.96 | 1.000 | 18.68 |
| Alg 2: Soft red list | substitution | 0.30 | 49.2 | 3.48 ± 1.10 | 0.62 | 0.21 | 0.964 | 60.88 |
| Alg 2: Soft red list | substitution | 0.50 | 81.8 | 1.87 ± 1.33 | 0.57 | 0.08 | 0.765 | 132.90 |
| Alg 3: Robust private (self-hash) | none | 0.00 | 0.0 | 6.73 ± 0.85 | 0.74 | 1.00 | 1.000 | 9.86 |
| Alg 3: Robust private (self-hash) | insertion | 0.10 | 16.6 | 5.42 ± 0.80 | 0.69 | 1.00 | 1.000 | 22.12 |
| Alg 3: Robust private (self-hash) | insertion | 0.30 | 49.5 | 3.86 ± 0.90 | 0.62 | 0.46 | 0.993 | 51.01 |
| Alg 3: Robust private (self-hash) | insertion | 0.50 | 82.4 | 2.53 ± 1.04 | 0.58 | 0.04 | 0.948 | 86.66 |
| Alg 3: Robust private (self-hash) | deletion | 0.10 | 16.6 | 5.68 ± 0.92 | 0.71 | 1.00 | 1.000 | 21.24 |
| Alg 3: Robust private (self-hash) | deletion | 0.30 | 49.5 | 3.52 ± 1.10 | 0.65 | 0.29 | 0.979 | 65.23 |
| Alg 3: Robust private (self-hash) | deletion | 0.50 | 82.4 | 2.56 ± 1.03 | 0.62 | 0.08 | 0.944 | 175.34 |
| Alg 3: Robust private (self-hash) | substitution | 0.10 | 16.6 | 5.36 ± 1.01 | 0.69 | 0.88 | 1.000 | 21.51 |
| Alg 3: Robust private (self-hash) | substitution | 0.30 | 49.5 | 3.16 ± 1.21 | 0.61 | 0.25 | 0.974 | 67.02 |
| Alg 3: Robust private (self-hash) | substitution | 0.50 | 82.4 | 1.53 ± 1.24 | 0.55 | 0.04 | 0.844 | 134.19 |

## Un-watermarked baseline

| Detector | mean z | false-positive rate | oracle PPL |
|---|---|---|---|
| Alg 1: Hard red list | 0.35 | 0.00 | 7.34 |
| Alg 2: Soft red list | 0.35 | 0.00 | 7.34 |
| Alg 3: Robust private (self-hash) | -0.25 | 0.00 | 7.34 |

## Detection rate (TPR) at a glance

| Algorithm | none | deletion 0.1 | deletion 0.3 | deletion 0.5 | insertion 0.1 | insertion 0.3 | insertion 0.5 | substitution 0.1 | substitution 0.3 | substitution 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Alg 1: Hard red list | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 1.00 | 1.00 | 0.42 |
| Alg 2: Soft red list | 1.00 | 0.92 | 0.71 | 0.08 | 1.00 | 0.50 | 0.04 | 0.96 | 0.21 | 0.08 |
| Alg 3: Robust private (self-hash) | 1.00 | 1.00 | 0.29 | 0.08 | 1.00 | 0.46 | 0.04 | 0.88 | 0.25 | 0.04 |
