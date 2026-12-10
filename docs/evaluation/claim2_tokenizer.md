## Joint error, cm (lower is better). end to end (no decoder) vs reconstruction tokenizer; difference = reconstruction tokenizer - end to end (no decoder)

| Dataset | Actions | end to end (no decoder) | reconstruction tokenizer | Difference |
|---|---|---|---|---|
| aistpp | correct | 23.5 [21.0, 26.3] | 21.6 [18.9, 24.8] | -1.9 [-2.9, -1.0] |
| aistpp | wrong | 40.9 [31.9, 51.4] | 43.0 [33.4, 53.8] | 2.1 [0.4, 3.9] |
| aistpp | none | 34.8 [27.1, 45.0] | 34.7 [27.0, 44.9] | -0.1 [-0.3, 0.1] |
| finedance | correct | 21.1 [18.7, 23.7] | 19.7 [17.8, 21.9] | -1.3 [-2.1, -0.6] |
| finedance | wrong | 33.2 [28.8, 37.9] | 34.5 [29.8, 39.4] | 1.3 [0.4, 2.3] |
| finedance | none | 30.4 [26.5, 35.3] | 29.8 [25.8, 34.6] | -0.6 [-0.8, -0.4] |
| motorica | correct | 22.9 [21.2, 24.5] | 21.8 [20.0, 23.7] | -1.0 [-1.7, -0.1] |
| motorica | wrong | 38.7 [35.1, 42.5] | 37.9 [34.4, 41.7] | -0.8 [-2.0, 0.6] |
| motorica | none | 33.5 [29.0, 38.3] | 33.1 [28.6, 38.0] | -0.4 [-0.6, -0.2] |
| lafan1 | correct | 37.4 [32.4, 42.7] | 34.1 [29.8, 39.3] | -3.2 [-7.9, 1.7] |
| lafan1 | wrong | 114.2 [103.1, 125.6] | 118.6 [107.1, 130.7] | 4.4 [2.0, 6.9] |
| lafan1 | none | 101.7 [89.7, 114.5] | 95.8 [83.4, 109.3] | -5.9 [-10.4, -0.5] |
| 100style | correct | 20.0 [18.5, 21.5] | 18.8 [17.4, 20.2] | -1.2 [-1.9, -0.5] |
| 100style | wrong | 91.9 [85.0, 98.5] | 91.9 [85.0, 98.5] | -0.0 [-0.9, 1.0] |
| 100style | none | 71.1 [64.2, 77.8] | 71.0 [64.2, 77.8] | -0.1 [-0.4, 0.3] |

## Transfer: Spearman rho, source vs output dials, mean of five (higher is better)

| Source -> body | Actions | end to end (no decoder) | reconstruction tokenizer | Difference |
|---|---|---|---|---|
| 100style -> lafan1 | correct | 0.46 [0.39, 0.51] | 0.27 [0.20, 0.33] | -0.18 [-0.25, -0.11] |
| 100style -> lafan1 | same_body | 0.36 [0.29, 0.43] | 0.50 [0.42, 0.56] | 0.13 [0.06, 0.21] |
| 100style -> lafan1 | wrong | 0.01 [-0.07, 0.08] | -0.00 [-0.07, 0.06] | -0.01 [-0.06, 0.03] |
| 100style -> lafan1 | none | -0.04 [-0.13, 0.05] | -0.04 [-0.13, 0.05] | 0.00 [-0.03, 0.04] |
| 100style -> lafan1 | naive_retarget | 0.92 [0.88, 0.95] | 0.92 [0.88, 0.95] | 0.00 [0.00, 0.00] |
| aistpp -> finedance | correct | 0.22 [0.07, 0.33] | 0.55 [0.42, 0.63] | 0.33 [0.17, 0.46] |
| aistpp -> finedance | same_body | 0.25 [0.12, 0.34] | 0.60 [0.47, 0.69] | 0.35 [0.24, 0.43] |
| aistpp -> finedance | wrong | 0.02 [-0.13, 0.16] | 0.03 [-0.10, 0.16] | 0.00 [-0.12, 0.13] |
| aistpp -> finedance | none | 0.04 [-0.12, 0.18] | 0.02 [-0.12, 0.14] | -0.02 [-0.08, 0.03] |
| aistpp -> finedance | naive_retarget | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | 0.00 [0.00, 0.00] |
| aistpp -> motorica | correct | 0.17 [0.04, 0.27] | 0.53 [0.33, 0.64] | 0.36 [0.23, 0.45] |
| aistpp -> motorica | same_body | 0.25 [0.12, 0.34] | 0.60 [0.47, 0.69] | 0.35 [0.24, 0.43] |
| aistpp -> motorica | wrong | -0.01 [-0.13, 0.11] | 0.01 [-0.09, 0.10] | 0.02 [-0.10, 0.15] |
| aistpp -> motorica | none | -0.01 [-0.13, 0.10] | -0.03 [-0.16, 0.08] | -0.02 [-0.07, 0.03] |
| aistpp -> motorica | naive_retarget | 0.98 [0.95, 0.99] | 0.98 [0.95, 0.99] | 0.00 [0.00, 0.00] |
| finedance -> aistpp | correct | 0.27 [0.14, 0.36] | 0.47 [0.32, 0.60] | 0.21 [0.07, 0.34] |
| finedance -> aistpp | same_body | 0.34 [0.21, 0.43] | 0.53 [0.35, 0.66] | 0.19 [0.08, 0.31] |
| finedance -> aistpp | wrong | -0.00 [-0.10, 0.09] | 0.02 [-0.07, 0.10] | 0.02 [-0.06, 0.10] |
| finedance -> aistpp | none | 0.00 [-0.14, 0.13] | 0.02 [-0.13, 0.16] | 0.02 [-0.04, 0.07] |
| finedance -> aistpp | naive_retarget | 1.00 [0.98, 1.00] | 1.00 [0.98, 1.00] | 0.00 [0.00, 0.00] |
| finedance -> motorica | correct | 0.25 [0.11, 0.37] | 0.44 [0.26, 0.58] | 0.19 [0.06, 0.32] |
| finedance -> motorica | same_body | 0.34 [0.21, 0.43] | 0.53 [0.35, 0.66] | 0.19 [0.08, 0.31] |
| finedance -> motorica | wrong | -0.04 [-0.13, 0.05] | -0.03 [-0.10, 0.05] | 0.01 [-0.07, 0.10] |
| finedance -> motorica | none | -0.05 [-0.16, 0.08] | -0.05 [-0.16, 0.09] | 0.00 [-0.05, 0.06] |
| finedance -> motorica | naive_retarget | 0.98 [0.94, 0.99] | 0.98 [0.94, 0.99] | 0.00 [0.00, 0.00] |
| motorica -> aistpp | correct | 0.22 [0.10, 0.33] | 0.35 [0.20, 0.47] | 0.12 [0.02, 0.22] |
| motorica -> aistpp | same_body | 0.16 [0.02, 0.30] | 0.32 [0.17, 0.45] | 0.16 [-0.01, 0.31] |
| motorica -> aistpp | wrong | 0.01 [-0.14, 0.16] | 0.01 [-0.18, 0.20] | 0.00 [-0.10, 0.10] |
| motorica -> aistpp | none | 0.06 [-0.08, 0.20] | 0.06 [-0.10, 0.21] | 0.00 [-0.05, 0.05] |
| motorica -> aistpp | naive_retarget | 0.99 [0.96, 0.99] | 0.99 [0.96, 0.99] | 0.00 [0.00, 0.00] |
| motorica -> finedance | correct | 0.34 [0.18, 0.47] | 0.44 [0.27, 0.57] | 0.10 [0.02, 0.19] |
| motorica -> finedance | same_body | 0.16 [0.02, 0.30] | 0.32 [0.17, 0.45] | 0.16 [-0.01, 0.31] |
| motorica -> finedance | wrong | 0.10 [-0.03, 0.24] | 0.08 [-0.07, 0.22] | -0.03 [-0.15, 0.08] |
| motorica -> finedance | none | 0.18 [0.03, 0.29] | 0.16 [0.00, 0.30] | -0.02 [-0.10, 0.06] |
| motorica -> finedance | naive_retarget | 0.98 [0.95, 0.99] | 0.98 [0.95, 0.99] | 0.00 [0.00, 0.00] |
| motorica -> motorica | correct | 0.20 [0.06, 0.32] | 0.33 [0.18, 0.45] | 0.13 [-0.02, 0.27] |
| motorica -> motorica | same_body | 0.16 [0.02, 0.30] | 0.32 [0.17, 0.45] | 0.16 [-0.01, 0.31] |
| motorica -> motorica | wrong | -0.07 [-0.15, 0.04] | -0.03 [-0.12, 0.06] | 0.04 [-0.05, 0.12] |
| motorica -> motorica | none | -0.02 [-0.17, 0.14] | -0.03 [-0.18, 0.10] | -0.02 [-0.09, 0.06] |
| motorica -> motorica | naive_retarget | 0.99 [0.97, 1.00] | 0.99 [0.97, 1.00] | 0.00 [0.00, 0.00] |

## Transfer with correct actions, per dial (rho): end to end (no decoder) / reconstruction tokenizer

| Source -> body | energy | travel | level | reach | updown |
|---|---|---|---|---|---|
| 100style -> lafan1 | 0.53 / 0.45 | 0.93 / 0.90 | 0.54 / -0.30 | 0.05 / -0.06 | 0.23 / 0.37 |
| aistpp -> finedance | -0.01 / 0.56 | 0.76 / 0.72 | 0.06 / 0.37 | 0.21 / 0.76 | 0.07 / 0.33 |
| aistpp -> motorica | -0.04 / 0.35 | 0.73 / 0.69 | 0.20 / 0.42 | -0.22 / 0.72 | 0.17 / 0.45 |
| finedance -> aistpp | 0.09 / 0.36 | 0.59 / 0.55 | 0.42 / 0.45 | 0.04 / 0.82 | 0.19 / 0.18 |
| finedance -> motorica | 0.05 / 0.39 | 0.67 / 0.62 | 0.50 / 0.59 | 0.17 / 0.71 | -0.13 / -0.12 |
| motorica -> aistpp | 0.22 / 0.18 | 0.73 / 0.67 | 0.25 / 0.57 | -0.21 / 0.20 | 0.12 / 0.11 |
| motorica -> finedance | 0.17 / 0.21 | 0.79 / 0.76 | 0.36 / 0.58 | 0.11 / 0.29 | 0.25 / 0.35 |
| motorica -> motorica | -0.13 / 0.09 | 0.75 / 0.68 | 0.47 / 0.63 | 0.02 / 0.40 | -0.14 / -0.17 |
