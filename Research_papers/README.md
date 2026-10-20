# Research papers

The papers the project builds on, cited in `proposal/latex/custom.bib`. Each PDF in this folder was downloaded
from arXiv on Oct 19, 2026 (BM25 from the first author's page). The one-line notes say what each paper is to us.

## The project's own lineage

| paper | link | what it is to MM-RQR |
|---|---|---|
| MRMR (Zhang et al., ICLR 2026) | [arXiv 2510.09510](https://arxiv.org/abs/2510.09510) | Our benchmark. Section 5.2 and Appendix F.3 are the prompted-rewriting baseline we reproduce; they test rewriting on knowledge and theorem only. |
| RQR / TongSearch-QR (Qin et al., EMNLP 2025) | [arXiv 2506.11603](https://arxiv.org/abs/2506.11603) | The method we extend. A text LLM trained with GRPO to rewrite queries; our settings (16 rollouts, lr 1e-6, KL 0.008, 500 tokens) start from theirs. The EMNLP paper is titled "Reinforced Query Reasoners"; the arXiv version is TongSearch-QR. |
| BRIGHT (Su et al., ICLR 2025) | [arXiv 2407.12883](https://arxiv.org/abs/2407.12883) | The text-only reasoning-intensive retrieval benchmark. Its three-step rewriting prompt (identify the problem, reason about relevant documents, draft an answer) is our rewriter prompt. |
| MM-BRIGHT (Abdallah et al., 2026) | [arXiv 2601.09562](https://arxiv.org/abs/2601.09562) | Multimodal BRIGHT, also built from StackExchange. We remove its query posts from our training set to avoid leakage. |
| BRIDGE (Mounis et al., 2026) | [arXiv 2604.07201](https://arxiv.org/abs/2604.07201) | Closest prior work: RL-trained query rewriting for multimodal-to-text retrieval, but the rewriter reads a GPT-4o caption, never the image. Ours reads the image. Cited as FORGE in some drafts. |
| DeepSeekMath (Shao et al., 2024) | [arXiv 2402.03300](https://arxiv.org/abs/2402.03300) | Where GRPO comes from. |
| MMMU-Pro (Yue et al., ACL 2025) | [arXiv 2409.02813](https://arxiv.org/abs/2409.02813) | The source of MRMR's queries; kept out of our training data. |

## Reasoning-intensive retrieval, related approaches

| paper | link | what it is to MM-RQR |
|---|---|---|
| Survey of reasoning-intensive retrieval (Wei et al., 2026) | [arXiv 2605.00063](https://arxiv.org/abs/2605.00063) | Map of the field: query-side (ours), retriever-side and reranker-side methods. |
| ReasonEmbed (Chen et al., 2025) | [arXiv 2510.08252](https://arxiv.org/abs/2510.08252) | Retriever-side alternative: train the embedder for reasoning. We keep the retriever frozen. |
| RaDeR (Das et al., 2025) | [arXiv 2505.18405](https://arxiv.org/abs/2505.18405) | Retriever-side alternative: reasoning-aware dense retrieval. |
| Retro* (Lan et al., 2025) | [arXiv 2509.24869](https://arxiv.org/abs/2509.24869) | LLM-based document scoring for reasoning-intensive retrieval. |
| Rank-R1 (Zhuang et al., 2025) | [arXiv 2503.06034](https://arxiv.org/abs/2503.06034) | Reranker-side alternative trained with RL. |

## Models we use

| paper | link | role |
|---|---|---|
| Qwen2-VL (Wang et al., 2024) | [arXiv 2409.12191](https://arxiv.org/abs/2409.12191) | The 2B captioner, and the paper's weak rewriter. |
| Qwen2.5-VL technical report (Bai et al., 2025) | [arXiv 2502.13923](https://arxiv.org/abs/2502.13923) | The 3B rewriter we train and the 7B. |
| Qwen3 Embedding (Zhang et al., 2025) | [arXiv 2506.05176](https://arxiv.org/abs/2506.05176) | The 8B and 4B retrievers and the 0.6B reward embedder. |

## Background retrieval papers

| paper | link | role |
|---|---|---|
| BM25 (Robertson and Zaragoza, 2009) | [FnTIR 3(4)](https://doi.org/10.1561/1500000019), [PDF](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) | The lexical retriever in our tables. |
| DPR (Karpukhin et al., EMNLP 2020) | [arXiv 2004.04906](https://arxiv.org/abs/2004.04906) | Dense retrieval background. |
| Sentence-BERT (Reimers and Gurevych, EMNLP 2019) | [arXiv 1908.10084](https://arxiv.org/abs/1908.10084) | Sentence embeddings background. |
| MTEB (Muennighoff et al., EACL 2023) | [arXiv 2210.07316](https://arxiv.org/abs/2210.07316) | The embedding benchmark; our official-evaluator cross-check uses its tooling. |
| RAG (Lewis et al., NeurIPS 2020) | [arXiv 2005.11401](https://arxiv.org/abs/2005.11401) | Why retrieval quality matters downstream. |
