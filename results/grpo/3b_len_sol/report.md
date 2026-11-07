# GRPO run `3b_len_sol`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 2e-05, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1213 at step 1 to -0.0635 at step 300; reward_std at the end 0.0791.
- Dev reward: -0.0834 at the first eval, best -0.0079 at step 300.
- At the end: kl 0.5354, mean completion length 67 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1213 | 0.0983 | 0.723 | 0.643 | 0.00 | 432 | 0.72 | 0.0003 | -0.0673 | 0.00 |
| 2 | -0.0930 | 0.0640 | 0.688 | 0.633 | 0.00 | 402 | 0.38 | 0.0010 | -0.0904 | 0.00 |
| 3 | -0.1326 | 0.1123 | 0.665 | 0.565 | 0.00 | 364 | 0.31 | 0.0010 | 0.0021 | 0.00 |
| 4 | -0.0928 | 0.0565 | 0.565 | 0.503 | 0.00 | 338 | 0.44 | 0.0011 | 0.0334 | 0.00 |
| 5 | -0.1368 | 0.1674 | 0.678 | 0.570 | 0.00 | 322 | 0.34 | 0.0010 | -0.0532 | 0.00 |
| 11 | -0.0917 | 0.0734 | 0.702 | 0.644 | 0.00 | 374 | 0.31 | 0.0012 | -0.0494 | 0.00 |
| 21 | -0.0848 | 0.0556 | 0.584 | 0.528 | 0.00 | 337 | 0.25 | 0.0012 | -0.0226 | 0.00 |
| 31 | -0.1200 | 0.0842 | 0.546 | 0.457 | 0.00 | 354 | 0.25 | 0.0014 | 0.1648 | 0.00 |
| 41 | -0.0618 | 0.0707 | 0.752 | 0.718 | 0.00 | 335 | 0.34 | 0.0017 | -0.0710 | 0.00 |
| 51 | -0.0734 | 0.1015 | 0.639 | 0.591 | 0.00 | 307 | 0.25 | 0.0023 | -0.1203 | 0.00 |
| 61 | -0.1380 | 0.0876 | 0.748 | 0.633 | 0.00 | 290 | 0.22 | 0.0022 | -0.0594 | 0.00 |
| 71 | -0.0664 | 0.0720 | 0.721 | 0.689 | 0.00 | 380 | 0.31 | 0.0036 | 0.0915 | 0.00 |
| 81 | -0.1439 | 0.0966 | 0.773 | 0.665 | 0.00 | 382 | 0.50 | 0.0029 | -0.1033 | 0.00 |
| 91 | -0.1345 | 0.1040 | 0.656 | 0.545 | 0.00 | 299 | 0.12 | 0.0063 | -0.0014 | 0.00 |
| 101 | -0.0529 | 0.0522 | 0.341 | 0.325 | 0.00 | 405 | 0.47 | 0.0076 | 0.1498 | 0.00 |
| 111 | -0.1476 | 0.1033 | 0.672 | 0.562 | 0.00 | 402 | 0.50 | 0.0087 | 0.0072 | 0.00 |
| 121 | -0.0423 | 0.1472 | 0.566 | 0.532 | 0.00 | 153 | 0.00 | 0.0442 | -0.0996 | 0.00 |
| 131 | -0.0298 | 0.0398 | 0.441 | 0.428 | 0.00 | 259 | 0.09 | 0.0204 | -0.0319 | 0.00 |
| 141 | -0.0450 | 0.0348 | 0.712 | 0.700 | 0.00 | 372 | 0.47 | 0.0456 | 0.0235 | 0.00 |
| 151 | -0.0899 | 0.0543 | 0.500 | 0.424 | 0.00 | 207 | 0.12 | 0.0405 | 0.0465 | 0.00 |
| 161 | -0.0847 | 0.0640 | 0.695 | 0.624 | 0.00 | 205 | 0.12 | 0.0486 | 0.0213 | 0.00 |
| 171 | -0.0911 | 0.0632 | 0.731 | 0.647 | 0.00 | 153 | 0.00 | 0.0777 | -0.0386 | 0.00 |
| 181 | -0.0508 | 0.0674 | 0.715 | 0.668 | 0.00 | 111 | 0.00 | 0.0812 | 0.0065 | 0.00 |
| 191 | -0.0097 | 0.0379 | 0.624 | 0.616 | 0.00 | 76 | 0.00 | 0.1180 | -0.0382 | 0.00 |
| 201 | -0.0371 | 0.0625 | 0.741 | 0.717 | 0.00 | 201 | 0.09 | 0.2000 | -0.0110 | 0.00 |
| 211 | -0.0786 | 0.0527 | 0.706 | 0.629 | 0.00 | 84 | 0.00 | 0.2010 | -0.0339 | 0.00 |
| 221 | -0.0837 | 0.1212 | 0.578 | 0.495 | 0.00 | 69 | 0.00 | 0.3411 | 0.0553 | 0.00 |
| 231 | -0.0237 | 0.0403 | 0.673 | 0.650 | 0.00 | 82 | 0.00 | 0.1736 | -0.1370 | 0.00 |
| 241 | -0.0490 | 0.0463 | 0.509 | 0.460 | 0.00 | 42 | 0.00 | 0.1590 | 0.1153 | 0.00 |
| 251 | -0.0459 | 0.0426 | 0.519 | 0.473 | 0.00 | 42 | 0.00 | 0.7048 | -0.1163 | 0.00 |
| 261 | -0.0278 | 0.0267 | 0.733 | 0.705 | 0.00 | 53 | 0.00 | 0.2157 | -0.0680 | 0.00 |
| 271 | -0.0894 | 0.0542 | 0.807 | 0.717 | 0.00 | 60 | 0.00 | 0.5934 | -0.1302 | 0.00 |
| 281 | -0.0384 | 0.0533 | 0.565 | 0.527 | 0.00 | 51 | 0.00 | 0.3793 | 0.0110 | 0.00 |
| 291 | -0.0040 | 0.0842 | 0.589 | 0.585 | 0.00 | 86 | 0.00 | 0.1996 | 0.0541 | 0.00 |
| 300 | -0.0635 | 0.0791 | 0.660 | 0.596 | 0.00 | 67 | 0.00 | 0.5354 | 0.0168 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0834 | 0.0726 | 0.00 | 342 | 0.34 |
| 100 | -0.0775 | 0.0699 | 0.00 | 289 | 0.17 |
| 150 | -0.0511 | 0.0670 | 0.00 | 167 | 0.02 |
| 200 | -0.0276 | 0.0651 | 0.00 | 83 | 0.01 |
| 250 | -0.0193 | 0.0635 | 0.00 | 46 | 0.00 |
| 300 | -0.0079 | 0.0529 | 0.00 | 75 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0396): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward +0.0106): The essential problem is that the filament stops extruding midway through a print, causing the output to be stringy and not cohesive. The printer's motor functions are proceeding fine, but the filament extrusion is inconsistent, leading to a raft that is not printing correctly.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.710

**Untrained** (reward -0.0495): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward -0.0331): The essential problem is that after replacing the old extruder with a new one, the new extruder is severely under extruding, resulting in a messy print with poor layer height and alignment, even though the extruder was calibrated to extrude exactly 50/100 mm.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1499): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward +0.0958): The essential problem is that the PLA print has a noticeable issue where the filament catches and forms a sticky residue inside the object, despite trying different extrusion temperatures (215°C and 225°C) and using a dual extruder printer with Makerware 2.2.2.89 software. The issue seems to be hit and miss and not strongly related to the extrusion temperature.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.427

**Untrained** (reward +0.0345): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward +0.0337): The essential problem is that the user is experiencing issues with the 3D printing of two different pawn pieces from Thingiverse, which resulted in a distorted and uneven print quality. The user suspects that the problem might be related to the configuration settings in Cura software, but they also noticed that a different 3D model, Baymax, printed by the same SD printer, looks awesome, suggesting that the issue might be specific to the pawn pieces.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0143) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Identification The primary issue in the query is that after selecting a site in Sitecore Experience Accelerator (SXA), clicking "Move Up" or "Move Down" does not result in the expected change in the site order. Although the process appears to be executed successfully without errors, the screen does not reflect the intended changes. ### Steps to Analyze and Resolve 1. **Check for Conflicts**: The conflict message indicates that `/sitecore/website` is hidden by `/` from `New site` in the `environment`. This could be causing the issue. 2. **Reorder Conflicts**: Ensure there are no hi…

- **step 1, worst** (reward -0.3964) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0818) on _I was watching a video in my online course where I'm learning about A.I. I am a very beginner in it. At one point in the course, the instructor says that reinforcement learning (RL) needs a deep lear…_
  The essential problem is that the user is confused about the distinction between reinforcement learning (RL) and supervised learning in the context of reinforcement learning with deep learning (RL with Deep Learning), and is unsure whether using a deep learning model is making RL a supervised learning approach or how RL can involve deep learning. They want to understand the difference between reinforcement learning with supervised learning and reinforcement learning with deep learning.

- **step 300, worst** (reward -0.1550) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  The essential problem is that the user is experiencing uncertainty about how more than 100G of disk space is being used on their 250G disk despite鮎usual disk space tools showing less space available. The problem is specifically that running First Aid on their disk discovers an "invalid key order" error, likely related to a file system corruption, which the user wants to know how to correct or at least understand.
