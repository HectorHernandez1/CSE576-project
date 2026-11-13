# Original versus expanded retrieval

Metric: ndcg_cut_10; scores and differences are multiplied by 100. CIs are paired query bootstrap intervals.

| Subset | Queries | Original | Expanded | Difference [95% CI] | Expanded wins | Original wins | Ties | Selection oracle | Oracle gain over best fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| knowledge | 555 | 63.6 | 66.9 | +3.4 [+1.9, +4.8] | 117 | 73 | 365 | 68.9 | 2.0 |
| theorem | 512 | 48.2 | 49.2 | +0.9 [-0.2, +2.2] | 118 | 113 | 281 | 52.0 | 2.9 |
| negation | 200 | 11.1 | 11.5 | +0.5 [-1.2, +2.2] | 16 | 16 | 168 | 13.2 | 1.6 |
| design | 88 | 71.7 | 60.1 | -11.6 [-18.5, -5.1] | 14 | 31 | 43 | 76.4 | 4.7 |
| traffic | 80 | 57.0 | 47.3 | -9.7 [-16.1, -4.0] | 14 | 33 | 33 | 61.1 | 4.2 |

The selection oracle uses gold relevance labels to choose the better method separately for each query. It is not a deployable result or an upper bound on rank fusion. Complementarity motivates a fusion test but does not predict its outcome.
