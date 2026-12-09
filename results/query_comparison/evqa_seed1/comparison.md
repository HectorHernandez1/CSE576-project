# Original versus expanded retrieval

Metric: ndcg_cut_10; scores and differences are multiplied by 100. CIs are paired query bootstrap intervals.

| Subset | Queries | Original | Expanded | Difference [95% CI] | Expanded wins | Original wins | Ties | Selection oracle | Oracle gain over best fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| knowledge | 555 | 63.6 | 67.7 | +4.2 [+2.6, +5.7] | 127 | 77 | 351 | 69.9 | 2.2 |
| theorem | 512 | 48.2 | 49.1 | +0.8 [-0.4, +2.1] | 139 | 121 | 252 | 52.6 | 3.5 |
| negation | 200 | 11.1 | 10.1 | -1.0 [-2.9, +1.0] | 16 | 21 | 163 | 13.1 | 2.0 |
| design | 88 | 71.7 | 38.6 | -33.1 [-41.0, -25.7] | 4 | 52 | 32 | 72.0 | 0.3 |
| traffic | 80 | 57.0 | 53.9 | -3.1 [-9.5, +3.3] | 17 | 29 | 34 | 64.4 | 7.5 |

The selection oracle uses gold relevance labels to choose the better method separately for each query. It is not a deployable result or an upper bound on rank fusion. Complementarity motivates a fusion test but does not predict its outcome.
