# GRPO run `3b_full_len_lr5e-6`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 5e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1213 at step 1 to -0.0781 at step 300; reward_std at the end 0.0483.
- Dev reward: -0.0377 at the first eval, best -0.0002 at step 300.
- At the end: kl 0.6194, mean completion length 61 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1213 | 0.0983 | 0.723 | 0.643 | 0.00 | 432 | 0.72 | 0.0002 | -0.0190 | 0.00 |
| 2 | -0.0910 | 0.0706 | 0.688 | 0.636 | 0.00 | 410 | 0.31 | 0.0010 | -0.1796 | 0.00 |
| 3 | -0.1413 | 0.1055 | 0.665 | 0.558 | 0.00 | 377 | 0.44 | 0.0025 | -0.0202 | 0.00 |
| 4 | -0.0870 | 0.0510 | 0.565 | 0.507 | 0.00 | 326 | 0.44 | 0.0021 | -0.1774 | 0.00 |
| 5 | -0.1098 | 0.1408 | 0.678 | 0.601 | 0.00 | 360 | 0.34 | 0.0029 | 0.0041 | 0.00 |
| 11 | -0.0817 | 0.0306 | 0.702 | 0.661 | 0.00 | 428 | 0.28 | 0.0100 | -0.0156 | 0.00 |
| 21 | -0.1038 | 0.0730 | 0.584 | 0.516 | 0.00 | 390 | 0.47 | 0.0233 | 0.0095 | 0.00 |
| 31 | -0.0813 | 0.0814 | 0.546 | 0.492 | 0.00 | 334 | 0.09 | 0.0452 | 0.0469 | 0.00 |
| 41 | -0.0702 | 0.0514 | 0.752 | 0.707 | 0.00 | 313 | 0.25 | 0.0216 | -0.0027 | 0.00 |
| 51 | -0.0621 | 0.0603 | 0.639 | 0.579 | 0.00 | 79 | 0.00 | 0.1274 | 0.0647 | 0.00 |
| 61 | -0.0931 | 0.0590 | 0.748 | 0.658 | 0.00 | 138 | 0.00 | 0.1433 | 0.1174 | 0.00 |
| 71 | -0.0434 | 0.1281 | 0.721 | 0.678 | 0.00 | 64 | 0.00 | 0.4008 | -0.1215 | 0.00 |
| 81 | -0.0683 | 0.0562 | 0.773 | 0.706 | 0.00 | 114 | 0.00 | 0.1792 | -0.0575 | 0.00 |
| 91 | -0.0597 | 0.1419 | 0.656 | 0.596 | 0.00 | 77 | 0.00 | 0.1967 | -0.1601 | 0.00 |
| 101 | 0.0546 | 0.0579 | 0.341 | 0.396 | 0.00 | 90 | 0.00 | 0.2510 | -0.0005 | 0.00 |
| 111 | -0.0574 | 0.0502 | 0.672 | 0.625 | 0.00 | 177 | 0.09 | 0.2684 | 0.0553 | 0.00 |
| 121 | 0.0314 | 0.0978 | 0.566 | 0.597 | 0.00 | 71 | 0.00 | 0.2221 | 0.0752 | 0.00 |
| 131 | 0.0180 | 0.0502 | 0.441 | 0.459 | 0.00 | 83 | 0.00 | 0.2721 | -0.1442 | 0.00 |
| 141 | 0.0184 | 0.0226 | 0.712 | 0.731 | 0.00 | 101 | 0.00 | 0.2915 | -0.0760 | 0.00 |
| 151 | -0.0039 | 0.0311 | 0.500 | 0.498 | 0.00 | 118 | 0.00 | 0.2468 | -0.0866 | 0.00 |
| 161 | -0.0804 | 0.0615 | 0.695 | 0.616 | 0.00 | 99 | 0.00 | 0.2228 | -0.3042 | 0.00 |
| 171 | -0.0378 | 0.0330 | 0.731 | 0.695 | 0.00 | 132 | 0.00 | 0.1722 | -0.2792 | 0.00 |
| 181 | -0.0454 | 0.0543 | 0.715 | 0.670 | 0.00 | 71 | 0.00 | 0.3904 | 0.0602 | 0.00 |
| 191 | 0.0160 | 0.0265 | 0.624 | 0.640 | 0.00 | 53 | 0.00 | 1.2459 | 0.0070 | 0.00 |
| 201 | 0.0027 | 0.0916 | 0.741 | 0.743 | 0.00 | 62 | 0.00 | 4.0441 | -0.0105 | 0.00 |
| 211 | -0.0186 | 0.0503 | 0.706 | 0.689 | 0.00 | 118 | 0.00 | 0.5372 | 0.0159 | 0.00 |
| 221 | -0.0450 | 0.0482 | 0.578 | 0.533 | 0.00 | 79 | 0.00 | 0.3796 | 0.2631 | 0.00 |
| 231 | 0.0165 | 0.0345 | 0.673 | 0.690 | 0.00 | 88 | 0.00 | 0.3225 | -0.0158 | 0.00 |
| 241 | -0.0338 | 0.0379 | 0.509 | 0.475 | 0.00 | 36 | 0.00 | 0.2704 | 0.0030 | 0.00 |
| 251 | -0.0290 | 0.0340 | 0.519 | 0.490 | 0.00 | 58 | 0.00 | 0.5013 | 0.0077 | 0.00 |
| 261 | -0.0492 | 0.0485 | 0.733 | 0.687 | 0.00 | 126 | 0.00 | 0.2985 | 0.0094 | 0.00 |
| 271 | -0.0493 | 0.0436 | 0.807 | 0.758 | 0.00 | 97 | 0.00 | 0.2652 | -0.0294 | 0.00 |
| 281 | 0.0146 | 0.0565 | 0.565 | 0.580 | 0.00 | 65 | 0.00 | 0.3964 | -0.0469 | 0.00 |
| 291 | 0.0003 | 0.0677 | 0.589 | 0.593 | 0.00 | 132 | 0.00 | 0.5582 | -0.0014 | 0.00 |
| 300 | -0.0781 | 0.0483 | 0.660 | 0.582 | 0.00 | 61 | 0.00 | 0.6194 | -0.0151 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0377 | 0.0766 | 0.00 | 86 | 0.01 |
| 100 | -0.0090 | 0.0561 | 0.00 | 82 | 0.00 |
| 150 | -0.0006 | 0.0493 | 0.00 | 85 | 0.00 |
| 200 | -0.0060 | 0.0547 | 0.00 | 62 | 0.00 |
| 250 | -0.0055 | 0.0581 | 0.00 | 70 | 0.00 |
| 300 | -0.0002 | 0.0520 | 0.00 | 87 | 0.00 |

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0143) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Identification The primary issue in the query is that after selecting a site in Sitecore Experience Accelerator (SXA), clicking "Move Up" or "Move Down" does not result in the expected change in the site order. Although the process appears to be executed successfully without errors, the screen does not reflect the intended changes. ### Steps to Analyze and Resolve 1. **Check for Conflicts**: The conflict message indicates that `/sitecore/website` is hidden by `/` from `New site` in the `environment`. This could be causing the issue. 2. **Reorder Conflicts**: Ensure there are no hi…

- **step 1, worst** (reward -0.3964) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0766) on _In PPO with clipped surrogate objective (see the paper here), we have the following objective:The shape of the function is shown in the image below, and depends on whether the advantage is positive o…_
  The problem is that the minimization of \( L^{CLIP}(\theta) = \widehat{\mathbb{E}}_t[\min (r_t(\theta) \hat{A}_t,\clip(r_t(\theta),1-\epsilon,1+\epsilon )\hat{A}_t)] \) makes \( L^{CLIP}(\theta) \) a lower bound to the original surrogate objective. But we don't want to clip the surrogate objective at point 1 minus epsilon since if the advantage is positive then A is > 0. So, why clip only at 1 plus epsilon?

- **step 300, worst** (reward -0.0852) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  The issue is that the disk on my Mac is running out of space, and the "About This Mac" says there are only around 20G of free space. I checked the files used by du and df command while running "First Aid" in recovery mode. The problem seems to be that the file system is invalid. The "error: btn:1: invalid key order (1) oid 440198 / oxid 114577. fsroot tree is invalid" message is in the First Aid process. So, I guess the restoring the original state should help to get回去 the disk space.
