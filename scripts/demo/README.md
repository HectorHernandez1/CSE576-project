# Live demo (M3 video, "working example" segment)

`live_demo.py` runs the full pipeline one question at a time: the GRPO-trained 7B rewriter
(`runs/grpo/7b_full_lr3e-6_s600/merged`, default rewrite prompt, temperature 0, replace mode) writes the rewrite,
Qwen3-Embedding-4B embeds it, and the dense MRMR index returns the top documents. For each question it shows the
query and its image path, the rewrite (first 15 lines, token count, seconds), the top 5 documents with the gold ones
marked, and the gold document's rank for the original query, the untrained 7B's rewrite (both from the saved eval
runs) and the live trained rewrite. The presenter presses Enter between questions.

Run it on the 5090 desktop from the repo root, after checking the GPU is free (`nvidia-smi`):

```bash
uv run python scripts/demo/live_demo.py
```

- `--set 5` (default) one question per subset; `--set 10` those five, then the second question of each subset.
- `--ids theorem:test_Physics_146 traffic:75` picks questions (any MRMR query, written `subset:query_id`).
- `--open-images` opens each query image in the system viewer; `--no-wait` runs without pauses (for tests).
- `--max-new-tokens` defaults to 2048. The report's results used 1024 and training used 500; the demo questions stop
  on their own well below either, so the cap does not change them.

vLLM, transformers and CUDA output goes to `results/demo/<timestamp>.log`, so the screen shows only the demo. Each
run is saved to `results/demo/<timestamp>.jsonl` (a header line with settings and load times, then one line per
question). At the end the script shuts the vLLM engine down with a 20 s limit and exits with `os._exit`, because a
Dec 7 test run hung in vLLM's teardown.

## Timings (RTX 5090, Dec 8 2026)

| step | time |
| --- | --- |
| load the 7B rewriter (vLLM, 62% of the GPU) | 41 s cold, 26 s with the weights in the page cache |
| load the embedder and the five indexes | 4 s |
| warm-up generation (a query outside the demo set) | 6 s |
| rewrite, per question | 2.7 s to 8.3 s (271 to 833 tokens) |
| embed and retrieve, per question | under 0.1 s |
| whole `--set 10` run with `--no-wait` | 1 min 25 s to 1 min 42 s |

Start the script before the segment: "Ready, press Enter" appears after about a minute.

## The questions are selected examples, not the average result

They were chosen where the trained policy reaches gold rank 1 in the saved eval and beats the original query and the
untrained 7B. They show what the pipeline does, not how often it helps; the averages are in the report.

The live rewrite is not always the saved one. The saved eval generated rewrites in batches of 32 and the demo
generates one at a time, so greedy decoding drifts partway through some rewrites (they start word for word the same).
vLLM's prefix cache had the same effect between demo questions: design 64 and 65 share their long text, and design 65
reached rank 1 only when it ran after 64 and reused its cached prefix. The script now empties the prefix cache before
each question, so a question gives the same rewrite whatever runs before it: on Dec 8 the ten questions in order and in
reverse order gave identical rewrites, top 5 lists and ranks. Gold rank live (original / untrained 7B / trained live):

| subset | `--set 5` question | ranks | second question (`--set 10`) | ranks |
| --- | --- | --- | --- | --- |
| knowledge | validation_Clinical_Medicine_16 | 18 / 9 / **1** | validation_Chemistry_21 | 5 / 2 / **1** |
| theorem | test_Physics_146 | 12 / 3 / **1** | test_Finance_97 | 4 / 2 / **1** |
| negation | 356612 | 2 / 5 / **1** | 216497 | 2 / 9 / 3 |
| design | 65 | 3 / 2 / 2 | 64 | 6 / 2 / 3 |
| traffic | 75 | 2 / 10 / **1** | 4 | 12 / 3 / 10 |

The first list had validation_Biology_24 (live 12 / 4 / 2) as the second knowledge question and design 64 and traffic
4 in the default five. Other questions passing the same filters, tried live: knowledge validation_Design_8
(3 / 4 / **1**); test_Art_94 and test_Diagnostics_and_Laboratory_Medicine_78 reach 1 but so does the untrained 7B;
validation_Biology_30 and test_Design_112 reach 7; traffic 13, 73 and 6 reach 3, 2 and 2. Negation and design have no
other question that passes. (Those tries ran before the prefix-cache reset; the knowledge and traffic questions share no
long text, so the reset should not change them.)
