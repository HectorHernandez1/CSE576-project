# First VGPO-TRL run: training and MRMR evaluation complete

The first TRL implementation of Visually-Guided Policy Optimization (VGPO) for MM-RQR completed its full training
run on ASU Sol on Oct 31, 2026 (Slurm job 123063; run name `vgpo_trl_sol_full`). It used the full-fine-tune
Qwen2.5-VL-3B setup. The Sol listing showed completion parquet shards for this run; these contain generated
rollouts and are useful for qualitative inspection, but they are not retrieval evaluation results.

## Matched comparison

The closest controlled comparison is GRPO run 7 (`3b_full_len`). Both Sol configurations use the same model,
full-weight training, 300-step budget, data, embedding-gain reward, 0.05 length penalty beginning at 128 tokens,
learning rate 1e-6, Adafactor, KL coefficient 0.008, and decoding/training batch settings. VGPO changes the
advantage calculation by reweighting tokens and trajectories using visual focus, including gated late-tail
compensation.

| method | run | training | knowledge nDCG@10 / Recall@100 | design nDCG@10 / Recall@100 |
|---|---|---|---:|---:|
| GRPO | `3b_full_len` | complete | 65.2 / 92.0 | 44.6 / 93.2 |
| VGPO (TRL) | `vgpo_trl_sol_full` | complete (eval job 206168) | 58.4 / 87.0 | 25.0 / 73.9 |

Scores are x100 under Qwen3-Embedding-8B, rewrite-replace mode. Existing run-to-run variation is about 1 nDCG
point on knowledge and 4 on design, so smaller differences should not be described as a reliable improvement.

## Results and interpretation

The evaluation job completed successfully in 22 minutes and produced all 15 expected metrics files: five MRMR
subsets, each scored with BM25 and Qwen3-Embedding-4B/8B. The full nDCG@10 / Recall@100 (x100) tables are in
`docs/results.md`; the raw `metrics.json` files are under `results/vgpo/trl/vgpo_trl_sol_full/`.

Against the matched GRPO run under the primary 8B retriever, VGPO scores 58.4 / 87.0 on knowledge (GRPO
65.2 / 92.0), 46.4 / 82.5 on theorem (47.6 / 82.6), 7.0 / 35.5 on negation (9.6 / 43.0), 25.0 / 73.9 on
design (44.6 / 93.2), and 52.8 / 89.3 on traffic (48.7 / 87.7). VGPO is lower on four subsets and higher on
traffic. The design nDCG gap is 19.6 points, well beyond the observed 4-point noise floor. This is a negative
result for this VGPO run/configuration; with one seed it does not establish that VGPO generally hurts retrieval.

The run is the first completed TRL VGPO training and evaluation on Sol. Before attributing the result to visual-focus
weighting, inspect training diagnostics and compare rollout lengths, query-term retention, no-image fraction, and
visual-focus/multiplier summaries against GRPO. The no-image examples use neutral VGPO multipliers.
