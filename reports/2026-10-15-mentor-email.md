To: sandipan@asu.edu (Sandipan De)
Cc: hjuvale@asu.edu, vmanda12@asu.edu, sjain330@asu.edu, ppatra1@asu.edu
Subject: MM-RQR (Team 2) status and what we need to start on Sol
Attachment: 2026-10-15-mentor-brief.pdf

Hi Sandipan,

Quick update and a request so we can move the GRPO training to Sol.

Everything runs end to end on our desktop. The training set is built (70k StackExchange questions with images), and four GRPO runs of the Qwen2.5-VL-3B rewriter are done and scored on MRMR under BM25 and the Qwen3 4B and 8B retrievers. The length-shaped run is our best rewriter so far (design 15 to 57 nDCG@10 under 8B). The longer run showed the embedding reward and MRMR disagree past a point, so the next run changes the reward. Details in the attached three-page brief.

On the desktop (32 GB) GRPO can only update a LoRA adapter. On Sol we want to run GRPO on all the weights, RQR's setup, for the 3B and then the 7B. The 3B fits on one 80 GB card and its config and job script are ready but untested on Sol. The 7B needs its optimizer state sharded across a 4-GPU node with DeepSpeed, which we still have to set up. Captioning, indexing and MRMR scoring stay on the desktop, so only the policy and the 0.6B reward embedder go to Sol.

What we need is access to 80 GB A100 or H100 cards on Sol, one for the 3B and a 4-GPU node for the 7B.

Would a short call this week work?

Thanks,
Hector
Team 2, CSE 576
