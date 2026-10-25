# GRPO run `3b_full_len`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1213 at step 1 to -0.0600 at step 300; reward_std at the end 0.0653.
- Dev reward: -0.0829 at the first eval, best -0.0197 at step 300.
- At the end: kl 0.1567, mean completion length 69 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1213 | 0.0983 | 0.723 | 0.643 | 0.00 | 432 | 0.72 | 0.0002 | -0.0190 | 0.00 |
| 2 | -0.0940 | 0.0596 | 0.688 | 0.632 | 0.00 | 404 | 0.31 | 0.0008 | -0.1056 | 0.00 |
| 3 | -0.1021 | 0.0983 | 0.665 | 0.591 | 0.00 | 331 | 0.28 | 0.0010 | 0.2442 | 0.00 |
| 4 | -0.1112 | 0.0714 | 0.565 | 0.478 | 0.00 | 288 | 0.34 | 0.0008 | -0.0411 | 0.00 |
| 5 | -0.1363 | 0.1878 | 0.678 | 0.564 | 0.00 | 267 | 0.28 | 0.0009 | -0.0243 | 0.00 |
| 11 | -0.0961 | 0.0707 | 0.702 | 0.642 | 0.00 | 392 | 0.34 | 0.0010 | -0.0622 | 0.00 |
| 21 | -0.0809 | 0.0662 | 0.584 | 0.525 | 0.00 | 283 | 0.19 | 0.0014 | 0.0159 | 0.00 |
| 31 | -0.0908 | 0.0678 | 0.546 | 0.486 | 0.00 | 351 | 0.25 | 0.0016 | 0.0709 | 0.00 |
| 41 | -0.0508 | 0.0529 | 0.752 | 0.731 | 0.00 | 345 | 0.34 | 0.0029 | 0.0235 | 0.00 |
| 51 | -0.0574 | 0.0418 | 0.639 | 0.612 | 0.00 | 353 | 0.28 | 0.0019 | -0.0136 | 0.00 |
| 61 | -0.1580 | 0.1071 | 0.748 | 0.620 | 0.00 | 340 | 0.41 | 0.0034 | -0.0471 | 0.00 |
| 71 | -0.0739 | 0.0703 | 0.721 | 0.683 | 0.00 | 394 | 0.38 | 0.0017 | -0.0167 | 0.00 |
| 81 | -0.1580 | 0.1187 | 0.773 | 0.655 | 0.00 | 417 | 0.66 | 0.0037 | 0.0653 | 0.00 |
| 91 | -0.1309 | 0.1125 | 0.656 | 0.543 | 0.00 | 251 | 0.00 | 0.0059 | -0.0251 | 0.00 |
| 101 | -0.0460 | 0.0418 | 0.341 | 0.334 | 0.00 | 414 | 0.56 | 0.0021 | -0.0290 | 0.00 |
| 111 | -0.1414 | 0.0528 | 0.672 | 0.575 | 0.00 | 452 | 0.72 | 0.0023 | -0.0271 | 0.00 |
| 121 | -0.0280 | 0.1834 | 0.566 | 0.554 | 0.00 | 216 | 0.06 | 0.0115 | -0.1517 | 0.00 |
| 131 | -0.0451 | 0.0440 | 0.441 | 0.428 | 0.00 | 368 | 0.44 | 0.0050 | -0.0719 | 0.00 |
| 141 | -0.0572 | 0.0415 | 0.712 | 0.686 | 0.00 | 350 | 0.41 | 0.0355 | 0.0460 | 0.00 |
| 151 | -0.0930 | 0.0559 | 0.500 | 0.429 | 0.00 | 280 | 0.28 | 0.0142 | 0.0091 | 0.00 |
| 161 | -0.1031 | 0.0534 | 0.695 | 0.619 | 0.00 | 310 | 0.22 | 0.0104 | 0.0933 | 0.00 |
| 171 | -0.0761 | 0.0501 | 0.731 | 0.675 | 0.00 | 265 | 0.06 | 0.0142 | 0.0029 | 0.00 |
| 181 | -0.0301 | 0.0442 | 0.715 | 0.693 | 0.00 | 156 | 0.00 | 0.0324 | -0.0766 | 0.00 |
| 191 | -0.0149 | 0.0542 | 0.624 | 0.613 | 0.00 | 102 | 0.03 | 0.0474 | 0.1477 | 0.00 |
| 201 | -0.0656 | 0.0809 | 0.741 | 0.695 | 0.00 | 251 | 0.16 | 0.0435 | -0.0098 | 0.00 |
| 211 | -0.0664 | 0.0535 | 0.706 | 0.642 | 0.00 | 105 | 0.00 | 0.0654 | 0.0864 | 0.00 |
| 221 | -0.0848 | 0.0895 | 0.578 | 0.495 | 0.00 | 91 | 0.00 | 0.0799 | 0.1305 | 0.00 |
| 231 | -0.0403 | 0.0450 | 0.673 | 0.633 | 0.00 | 70 | 0.00 | 0.0896 | -0.1031 | 0.00 |
| 241 | -0.0514 | 0.0479 | 0.509 | 0.458 | 0.00 | 52 | 0.00 | 0.0662 | -0.0808 | 0.00 |
| 251 | -0.0597 | 0.0405 | 0.519 | 0.460 | 0.00 | 67 | 0.00 | 0.1023 | -0.0528 | 0.00 |
| 261 | -0.0478 | 0.0447 | 0.733 | 0.685 | 0.00 | 74 | 0.00 | 0.0914 | 0.0204 | 0.00 |
| 271 | -0.0990 | 0.0628 | 0.807 | 0.708 | 0.00 | 58 | 0.00 | 0.1072 | 0.0058 | 0.00 |
| 281 | -0.0169 | 0.0414 | 0.565 | 0.549 | 0.00 | 61 | 0.00 | 0.1006 | -0.0994 | 0.00 |
| 291 | -0.0482 | 0.0812 | 0.589 | 0.541 | 0.00 | 82 | 0.00 | 0.0886 | 0.1741 | 0.00 |
| 300 | -0.0600 | 0.0653 | 0.660 | 0.600 | 0.00 | 69 | 0.00 | 0.1567 | 0.0045 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0829 | 0.0682 | 0.00 | 367 | 0.41 |
| 100 | -0.0771 | 0.0654 | 0.00 | 325 | 0.25 |
| 150 | -0.0602 | 0.0655 | 0.00 | 239 | 0.12 |
| 200 | -0.0328 | 0.0669 | 0.00 | 93 | 0.01 |
| 250 | -0.0286 | 0.0643 | 0.00 | 79 | 0.01 |
| 300 | -0.0197 | 0.0588 | 0.00 | 72 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0396): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward +0.0107): The essential problem in the query above is that the filament is not extruding properly, and the output is stringy and not cohesive. The user is thinking that there may be a clog in the extruder and is wondering the safest way to remove it.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.710

**Untrained** (reward -0.0495): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0270): The essential problem in the query is that the extruder is not extruding the filament correctly, resulting in a messy print. The filament is not being extruded at the correct speed, and the print is not being made in the correct layer height.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1499): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward +0.0393): The essential problem in the query above is that the PLA print is not looking as expected. The print has some catching and it seems hit and miss, not strongly related to extrusion temperature. The user is using a QIDI dual extruder printer with Makerware 2.2.2.89 software and these parameters: PLA, Standard, 225°C, 70% Infill, 2 Number of Shells, 0.14 mm Layer Height. The user is trying to avoid this effect.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.427

**Untrained** (reward +0.0345): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward +0.0623): The essential problem in the query is that the 3D printed pieces are not as expected. The user is using Cura to convert the files to be readable for the printer, but the pieces are not coming out as expected. The user is wondering if the problem is with the configuration from Cura or with the printer itself.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0143) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Identification The primary issue in the query is that after selecting a site in Sitecore Experience Accelerator (SXA), clicking "Move Up" or "Move Down" does not result in the expected change in the site order. Although the process appears to be executed successfully without errors, the screen does not reflect the intended changes. ### Steps to Analyze and Resolve 1. **Check for Conflicts**: The conflict message indicates that `/sitecore/website` is hidden by `/` from `New site` in the `environment`. This could be causing the issue. 2. **Reorder Conflicts**: Ensure there are no hi…

- **step 1, worst** (reward -0.3964) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.1024) on _I was watching a video in my online course where I'm learning about A.I. I am a very beginner in it. At one point in the course, the instructor says that reinforcement learning (RL) needs a deep lear…_
  The essential problem in the query is that the asker is confused about the differences between reinforcement learning (RL) and supervised learning, as well as the role of deep learning models in RL. They are uncertain whether RL involves performing supervised learning or unsupervised learning.

- **step 300, worst** (reward -0.1166) on _In Shirobako, the studio has to deliver the tapes to broadcasters physically. I'm not surprised that this is a process, but I am surprised that there's nothing more modern in place. Early on, we lear…_
  The essential problem in the query is that the query is asking about the submission process of anime and whether it's still by tape. In the anime mentioned, it shows that Musani Animation has an FTP server to store their files. The query is then asking why anime isn't submitted by tape if internet speeds are good, and file sizes aren't large. Therefore, the answer should include the submission process for the anime, why it's not by tape, and whether internet speeds are good enough.
