# GRPO run `3b_len`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 2e-05, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1167 at step 1 to -0.0804 at step 300; reward_std at the end 0.0498.
- Dev reward: -0.0843 at the first eval, best -0.0196 at step 250.
- At the end: kl 1.7062, mean completion length 89 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1167 | 0.1015 | 0.726 | 0.652 | 0.00 | 438 | 0.78 | 0.0003 | 0.0371 | 0.00 |
| 2 | -0.1017 | 0.0864 | 0.689 | 0.628 | 0.00 | 428 | 0.41 | 0.0010 | -0.0603 | 0.00 |
| 3 | -0.1076 | 0.1139 | 0.666 | 0.582 | 0.00 | 296 | 0.22 | 0.0011 | 0.0072 | 0.00 |
| 4 | -0.1193 | 0.0644 | 0.567 | 0.474 | 0.00 | 308 | 0.41 | 0.0010 | 0.1404 | 0.00 |
| 5 | -0.1183 | 0.1565 | 0.680 | 0.588 | 0.00 | 309 | 0.38 | 0.0010 | -0.0451 | 0.00 |
| 11 | -0.1037 | 0.0783 | 0.702 | 0.632 | 0.00 | 373 | 0.38 | 0.0013 | -0.0031 | 0.00 |
| 21 | -0.0874 | 0.0602 | 0.584 | 0.528 | 0.00 | 358 | 0.28 | 0.0021 | -0.0365 | 0.00 |
| 31 | -0.0863 | 0.0691 | 0.546 | 0.492 | 0.00 | 362 | 0.34 | 0.0026 | 0.0580 | 0.00 |
| 41 | -0.0692 | 0.0626 | 0.752 | 0.714 | 0.00 | 355 | 0.28 | 0.0022 | -0.0158 | 0.00 |
| 51 | -0.0842 | 0.0967 | 0.639 | 0.583 | 0.00 | 334 | 0.25 | 0.0020 | -0.0399 | 0.00 |
| 61 | -0.1539 | 0.0876 | 0.748 | 0.621 | 0.00 | 320 | 0.25 | 0.0033 | -0.0796 | 0.00 |
| 71 | -0.0753 | 0.0662 | 0.720 | 0.679 | 0.00 | 386 | 0.25 | 0.0024 | -0.0329 | 0.00 |
| 81 | -0.1421 | 0.1055 | 0.773 | 0.668 | 0.00 | 393 | 0.59 | 0.0039 | -0.0628 | 0.00 |
| 91 | -0.1498 | 0.1213 | 0.657 | 0.530 | 0.00 | 290 | 0.12 | 0.0140 | -0.0099 | 0.00 |
| 101 | -0.0653 | 0.0563 | 0.340 | 0.317 | 0.00 | 437 | 0.56 | 0.0075 | 0.0526 | 0.00 |
| 111 | -0.1246 | 0.0580 | 0.675 | 0.591 | 0.00 | 433 | 0.53 | 0.0126 | -0.0196 | 0.00 |
| 121 | -0.0395 | 0.1606 | 0.567 | 0.534 | 0.00 | 129 | 0.06 | 0.0691 | 0.1942 | 0.00 |
| 131 | -0.0275 | 0.0417 | 0.443 | 0.430 | 0.00 | 227 | 0.09 | 0.0316 | 0.0273 | 0.00 |
| 141 | -0.0388 | 0.0404 | 0.715 | 0.702 | 0.00 | 316 | 0.38 | 0.4339 | 0.0002 | 0.00 |
| 151 | -0.0807 | 0.0557 | 0.500 | 0.435 | 0.00 | 224 | 0.22 | 0.0661 | -0.0290 | 0.00 |
| 161 | -0.0744 | 0.0592 | 0.699 | 0.632 | 0.00 | 157 | 0.00 | 0.0854 | 0.0127 | 0.00 |
| 171 | -0.0765 | 0.0492 | 0.731 | 0.659 | 0.00 | 140 | 0.00 | 0.1099 | 0.1408 | 0.00 |
| 181 | -0.0337 | 0.0609 | 0.717 | 0.684 | 0.00 | 86 | 0.00 | 0.1021 | -0.0468 | 0.00 |
| 191 | -0.0027 | 0.0285 | 0.626 | 0.625 | 0.00 | 80 | 0.00 | 0.0966 | -0.0600 | 0.00 |
| 201 | -0.0155 | 0.0640 | 0.741 | 0.730 | 0.00 | 119 | 0.00 | 0.1684 | 0.0096 | 0.00 |
| 211 | -0.0808 | 0.0693 | 0.704 | 0.628 | 0.00 | 147 | 0.00 | 0.0799 | -0.1577 | 0.00 |
| 221 | -0.0641 | 0.0867 | 0.576 | 0.515 | 0.00 | 106 | 0.00 | 0.1497 | 0.0843 | 0.00 |
| 231 | -0.0074 | 0.0343 | 0.672 | 0.666 | 0.00 | 100 | 0.00 | 0.1159 | 0.0146 | 0.00 |
| 241 | -0.0654 | 0.0314 | 0.510 | 0.445 | 0.00 | 58 | 0.00 | 0.0968 | 0.1255 | 0.00 |
| 251 | -0.0452 | 0.0488 | 0.517 | 0.472 | 0.00 | 57 | 0.00 | 0.1348 | 0.1231 | 0.00 |
| 261 | -0.0416 | 0.0460 | 0.734 | 0.693 | 0.00 | 79 | 0.00 | 0.1412 | -0.1467 | 0.00 |
| 271 | -0.0804 | 0.0606 | 0.803 | 0.723 | 0.00 | 57 | 0.00 | 0.1516 | -0.0457 | 0.00 |
| 281 | -0.0237 | 0.0506 | 0.565 | 0.542 | 0.00 | 47 | 0.00 | 0.1483 | -0.1232 | 0.00 |
| 291 | -0.0009 | 0.0806 | 0.592 | 0.593 | 0.00 | 105 | 0.00 | 0.1540 | -0.0984 | 0.00 |
| 300 | -0.0804 | 0.0498 | 0.663 | 0.583 | 0.00 | 89 | 0.00 | 1.7062 | 0.0680 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0843 | 0.0766 | 0.00 | 341 | 0.36 |
| 100 | -0.0711 | 0.0650 | 0.00 | 283 | 0.17 |
| 150 | -0.0441 | 0.0628 | 0.00 | 165 | 0.04 |
| 200 | -0.0260 | 0.0555 | 0.00 | 81 | 0.00 |
| 250 | -0.0196 | 0.0564 | 0.00 | 74 | 0.00 |
| 300 | -0.0230 | 0.0506 | 0.00 | 101 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0389): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0498): The essential problem in the query is that the user is experiencing issues with filament extrusion in their M3D printer while using OctoPrint on an Ubuntu system. The user has noticed that the filament stops extruding mid-print, resulting in stringy and non-cohesive output. They suspect a clog in the extruder and are considering the safest way to remove it. Additionally, the user mentions that when using manual control and extruding at 220C, the filament comes out fine, indicating that the issue may be related to the printer's temperature settings or the filament itself.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.713

**Untrained** (reward -0.0510): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0109): The essential problem in the query is that the user is experiencing severe under-extrusion with their new extruder, despite calibrating it to extrude exactly 50/100 mm. The user has tried various settings in Slic3r and Marlin, but the issue persists. The user is also concerned about the quality of the prints, as they are messy and not as smooth as they should be.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1122): The essential problem in the query is the inconsistent quality of the PLA print, which appears to have a glossy, uneven surface, especially noticeable in the inside of the object. This issue is not strongly related to the extrusion temperature, as the print was attempted at 215°C and 225°C, both of which resulted in the same problem. The print also seems to have a "catching" effect, where the material adheres to the print bed, which is not ideal for PLA printing. To avoid this issue, the following steps can be taken: 1. **Check the Build Plate Temperature**: Ensure that the build plate temperature is set correctly. A higher temperature can help prevent the material from sticking to the bed, but it should not be too high, as this can cause warping or other issues. A common starting point is 60°C to 80°C. 2. **Use a Build Plate Adhesive**: Applying a thin layer of adhesive to the build pl…

**Trained** (reward +0.0286): The essential problem in the query is that the PLA print has a noticeable issue where the filament seems to have caught and formed a loop or a "catching" effect, despite trying different extrusion temperatures (215°C and 225°C) and using a QIDI dual extruder printer with Makerware 2.2.2.89 software. The user is unsure how to avoid this issue.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.428

**Untrained** (reward +0.0337): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. Additionally, the user may want to check their printer settings, such as nozzle size a…

**Trained** (reward +0.0110): The essential problem in the query is that the user is experiencing issues with the 3D printing of two different pawn pieces from Thingiverse using Cura to convert the files. The user is unsure whether the problem is with the configuration from Cura software or with the printer itself. The user also mentions that they have printed a Baymax character from the SD printer and it looks awesome, suggesting that the problem might be related to the configuration from Cura.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0283) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Statement: The issue you are encountering in Sitecore involves the inability to correctly reflect changes made using the order of sites in the Sitecore Experience Accelerator (SXA) site manager. Despite selecting sites and using the "Move Up" or "Move Down" functionality, the changes do not visibly update the site order on the page. ### Essential Problem: - **Issue**: The "Move Up" and "Move Down" arrows in the SXA Site Manager do not reflect changes correctly on the page. - **Prime Cause**: Potential conflict resolution is occurring in the background but is not visible through th…

- **step 1, worst** (reward -0.4022) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0484) on _I was watching a video in my online course where I'm learning about A.I. I am a very beginner in it. At one point in the course, the instructor says that reinforcement learning (RL) needs a deep lear…_
  The essential problem in the query is that the learner, who is a beginner in reinforcement learning (RL) and has recently learned about it, is confused about whether reinforcement learning requires supervised learning or deep learning. Specifically, the learner is unsure if RL needs a deep learning model (such as a neural network) to perform an action and learn Q-values, or if RL is an unsupervised approach that learns by itself. The learner is also questioning whether RL with deep learning should be considered a supervised learning approach.

- **step 300, worst** (reward -0.2165) on _I have a new tablet that I installed CM12.1 and Pico GApps on. Here is a picture of the app screen:I'd like to understand where each app comes from (either AOSP, CM or GApps). Is this something I can…_
  The essential problem in the query is to understand where apps such as AudioFX, Browser, Calendar, Camera, Clock, Contacts, Downloads, Email, File Manager, GSong, Musict, Play Store, Themes, Settings, and Sound Recorder originated from – whether they are from Android Open Source Project (AOSP), the Google Android Software Project (CM), or Google Apps for Google Services (GApps). The user aims to deduce this information from either the contents of the filesystem on the tablet or the apps themselves. To answer this question, we need to identify the origins of each app. While it might not be str…
