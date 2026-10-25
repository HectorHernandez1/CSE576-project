# GRPO run `3b_full`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0796 at step 1 to -0.0797 at step 300; reward_std at the end 0.0897.
- Dev reward: -0.0555 at the first eval, best -0.0419 at step 250.
- At the end: kl 0.0222, mean completion length 325 tokens, clipped ratio 0.31.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0796 | 0.1066 | 0.723 | 0.643 | 0.00 | 432 | 0.72 | 0.0000 | 0.0048 | 0.00 |
| 2 | -0.0612 | 0.0818 | 0.688 | 0.627 | 0.00 | 415 | 0.34 | 0.0007 | 0.0018 | 0.00 |
| 3 | -0.0881 | 0.1178 | 0.665 | 0.577 | 0.00 | 328 | 0.31 | 0.0010 | 0.1438 | 0.00 |
| 4 | -0.0799 | 0.0880 | 0.565 | 0.485 | 0.00 | 314 | 0.44 | 0.0011 | -0.0879 | 0.00 |
| 5 | -0.1007 | 0.1563 | 0.678 | 0.577 | 0.00 | 296 | 0.22 | 0.0008 | 0.0604 | 0.00 |
| 11 | -0.0478 | 0.0786 | 0.702 | 0.654 | 0.00 | 374 | 0.34 | 0.0011 | 0.0242 | 0.00 |
| 21 | -0.0525 | 0.0658 | 0.584 | 0.531 | 0.00 | 413 | 0.38 | 0.0030 | -0.0032 | 0.00 |
| 31 | -0.0312 | 0.0695 | 0.546 | 0.515 | 0.00 | 452 | 0.56 | 0.0032 | 0.0780 | 0.00 |
| 41 | -0.0120 | 0.0543 | 0.752 | 0.740 | 0.00 | 453 | 0.62 | 0.0042 | 0.0127 | 0.00 |
| 51 | -0.0318 | 0.0489 | 0.639 | 0.607 | 0.00 | 381 | 0.41 | 0.0036 | -0.1178 | 0.00 |
| 61 | -0.0858 | 0.0495 | 0.748 | 0.662 | 0.00 | 461 | 0.62 | 0.0104 | -0.0015 | 0.00 |
| 71 | -0.0221 | 0.0749 | 0.721 | 0.698 | 0.00 | 444 | 0.59 | 0.0025 | -0.0118 | 0.00 |
| 81 | -0.0910 | 0.0938 | 0.773 | 0.682 | 0.00 | 495 | 0.88 | 0.0017 | 0.0221 | 0.00 |
| 91 | -0.0760 | 0.0499 | 0.656 | 0.580 | 0.00 | 463 | 0.62 | 0.0058 | -0.0578 | 0.00 |
| 101 | -0.0074 | 0.0558 | 0.341 | 0.333 | 0.00 | 483 | 0.91 | 0.0042 | 0.0176 | 0.00 |
| 111 | -0.0855 | 0.0431 | 0.672 | 0.587 | 0.00 | 498 | 0.97 | 0.0003 | 0.0053 | 0.00 |
| 121 | 0.0110 | 0.1716 | 0.566 | 0.577 | 0.00 | 391 | 0.44 | 0.1116 | 0.0965 | 0.00 |
| 131 | -0.0112 | 0.0326 | 0.441 | 0.429 | 0.00 | 480 | 0.72 | 0.0031 | -0.0921 | 0.00 |
| 141 | -0.0214 | 0.0341 | 0.712 | 0.691 | 0.00 | 489 | 0.84 | 0.0042 | -0.0001 | 0.00 |
| 151 | -0.0779 | 0.0284 | 0.500 | 0.422 | 0.00 | 460 | 0.75 | 0.0079 | -0.2797 | 0.00 |
| 161 | -0.0536 | 0.0534 | 0.695 | 0.642 | 0.00 | 480 | 0.94 | 0.0520 | 0.0992 | 0.00 |
| 171 | -0.0699 | 0.0459 | 0.731 | 0.661 | 0.00 | 485 | 0.84 | 0.0050 | -0.2421 | 0.00 |
| 181 | -0.0115 | 0.0235 | 0.715 | 0.704 | 0.00 | 466 | 0.69 | 0.0037 | -0.0064 | 0.00 |
| 191 | -0.0387 | 0.0556 | 0.624 | 0.586 | 0.00 | 419 | 0.44 | 0.0072 | 0.0108 | 0.00 |
| 201 | -0.0384 | 0.0845 | 0.741 | 0.702 | 0.00 | 428 | 0.56 | 0.0098 | 0.0139 | 0.00 |
| 211 | -0.0657 | 0.0522 | 0.706 | 0.641 | 0.00 | 499 | 0.97 | 0.0007 | 0.0001 | 0.00 |
| 221 | -0.1014 | 0.1093 | 0.578 | 0.477 | 0.00 | 328 | 0.19 | 0.0115 | 0.0291 | 0.00 |
| 231 | -0.0348 | 0.0426 | 0.673 | 0.638 | 0.00 | 481 | 0.88 | 0.0025 | -0.0050 | 0.00 |
| 241 | -0.0900 | 0.0513 | 0.509 | 0.419 | 0.00 | 351 | 0.25 | 0.0142 | -0.1668 | 0.00 |
| 251 | -0.0585 | 0.0430 | 0.519 | 0.460 | 0.00 | 350 | 0.22 | 0.0104 | -0.0031 | 0.00 |
| 261 | -0.0594 | 0.0404 | 0.733 | 0.674 | 0.00 | 485 | 0.81 | 0.0037 | -0.0510 | 0.00 |
| 271 | -0.0957 | 0.0551 | 0.807 | 0.711 | 0.00 | 442 | 0.50 | 0.0092 | 0.0128 | 0.00 |
| 281 | 0.0255 | 0.0769 | 0.565 | 0.591 | 0.00 | 389 | 0.31 | 0.0114 | 0.1352 | 0.00 |
| 291 | -0.0654 | 0.0639 | 0.589 | 0.524 | 0.00 | 375 | 0.28 | 0.0091 | 0.0359 | 0.00 |
| 300 | -0.0797 | 0.0897 | 0.660 | 0.580 | 0.00 | 325 | 0.31 | 0.0222 | 0.0443 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0555 | 0.0702 | 0.00 | 423 | 0.57 |
| 100 | -0.0494 | 0.0561 | 0.00 | 456 | 0.70 |
| 150 | -0.0496 | 0.0568 | 0.00 | 458 | 0.73 |
| 200 | -0.0463 | 0.0550 | 0.00 | 442 | 0.64 |
| 250 | -0.0419 | 0.0546 | 0.00 | 411 | 0.53 |
| 300 | -0.0438 | 0.0529 | 0.00 | 385 | 0.42 |

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0643) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Identification The primary issue in the query is that after selecting a site in Sitecore Experience Accelerator (SXA), clicking "Move Up" or "Move Down" does not result in the expected change in the site order. Although the process appears to be executed successfully without errors, the screen does not reflect the intended changes. ### Steps to Analyze and Resolve 1. **Check for Conflicts**: The conflict message indicates that `/sitecore/website` is hidden by `/` from `New site` in the `environment`. This could be causing the issue. 2. **Reorder Conflicts**: Ensure there are no hi…

- **step 1, worst** (reward -0.3964) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0796) on _In Shirobako, the studio has to deliver the tapes to broadcasters physically. I'm not surprised that this is a process, but I am surprised that there's nothing more modern in place. Early on, we lear…_
  (1) The essential problem in the query is that the process of delivering tapes to broadcasters in Shirobako is still being done despite the availability of better alternatives such as internet delivery or uploading to online platforms. (2) To answer this question, we need to look at the following: - The current state of internet connectivity in Japan - The nature of the files being transmitted - The reasons behind the tradition of physical delivery - The workarounds used by the delivery process to overcome the limitations of internet-based alternatives. (3) In Shirobako, while it may seem sur…

- **step 300, worst** (reward -0.2351) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  It seems like your file system is in a broken state after a recent recovery process. This can happen temporarily or if the process is interrupted. The file system doesn't verify everything, and it usually fails when it encounters bugs or invalid data structures. It strongly advises doing a repair-only operation next to check your drive, in case you have problems with boot. Failure to repair means that it's likely you can't recover unless you reboot when the verification process has been performed and you're not catastrophically losing what is in the low-level memory on your drive.
