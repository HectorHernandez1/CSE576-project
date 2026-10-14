# GRPO run `3b_len600`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 2e-05, KL beta 0.02, 500 completion tokens, 600 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1167 at step 1 to -0.0640 at step 600; reward_std at the end 0.0549.
- Dev reward: -0.0848 at the first eval, best -0.0095 at step 550.
- At the end: kl 0.0878, mean completion length 116 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1167 | 0.1015 | 0.726 | 0.652 | 0.00 | 438 | 0.78 | 0.0003 | 0.0371 | 0.00 |
| 2 | -0.1083 | 0.0850 | 0.689 | 0.619 | 0.00 | 414 | 0.38 | 0.0009 | -0.0813 | 0.00 |
| 3 | -0.1172 | 0.1333 | 0.666 | 0.582 | 0.00 | 370 | 0.44 | 0.0010 | 0.0191 | 0.00 |
| 4 | -0.0822 | 0.0730 | 0.567 | 0.512 | 0.00 | 312 | 0.41 | 0.0009 | 0.0205 | 0.00 |
| 5 | -0.1236 | 0.1490 | 0.680 | 0.582 | 0.00 | 304 | 0.34 | 0.0010 | -0.0907 | 0.00 |
| 11 | -0.0888 | 0.0765 | 0.702 | 0.649 | 0.00 | 396 | 0.41 | 0.0012 | -0.0294 | 0.00 |
| 21 | -0.0693 | 0.0572 | 0.584 | 0.545 | 0.00 | 346 | 0.47 | 0.0014 | -0.0299 | 0.00 |
| 31 | -0.0868 | 0.0742 | 0.546 | 0.485 | 0.00 | 307 | 0.19 | 0.0019 | 0.0461 | 0.00 |
| 41 | -0.0616 | 0.0685 | 0.752 | 0.717 | 0.00 | 325 | 0.22 | 0.0019 | 0.0934 | 0.00 |
| 51 | -0.0649 | 0.1078 | 0.639 | 0.600 | 0.00 | 307 | 0.28 | 0.0019 | -0.0847 | 0.00 |
| 61 | -0.1455 | 0.1034 | 0.748 | 0.624 | 0.00 | 266 | 0.12 | 0.0039 | 0.0180 | 0.00 |
| 71 | -0.0773 | 0.0807 | 0.720 | 0.678 | 0.00 | 390 | 0.41 | 0.0027 | -0.0119 | 0.00 |
| 81 | -0.1369 | 0.0979 | 0.773 | 0.672 | 0.00 | 381 | 0.56 | 0.0041 | 0.0149 | 0.00 |
| 91 | -0.1611 | 0.1098 | 0.657 | 0.516 | 0.00 | 268 | 0.00 | 0.0089 | -0.0060 | 0.00 |
| 101 | -0.0361 | 0.0522 | 0.340 | 0.339 | 0.00 | 380 | 0.47 | 0.0084 | 0.0111 | 0.00 |
| 111 | -0.1269 | 0.0424 | 0.675 | 0.591 | 0.00 | 449 | 0.66 | 0.0048 | 0.0853 | 0.00 |
| 121 | 0.0191 | 0.1621 | 0.567 | 0.602 | 0.00 | 228 | 0.06 | 0.0146 | 0.0022 | 0.00 |
| 131 | -0.0461 | 0.0381 | 0.443 | 0.427 | 0.00 | 346 | 0.31 | 0.0056 | 0.1244 | 0.00 |
| 141 | -0.0772 | 0.0452 | 0.715 | 0.676 | 0.00 | 415 | 0.50 | 0.0106 | 0.0255 | 0.00 |
| 151 | -0.1172 | 0.0375 | 0.500 | 0.415 | 0.00 | 362 | 0.47 | 0.0112 | 0.0324 | 0.00 |
| 161 | -0.0860 | 0.0450 | 0.699 | 0.644 | 0.00 | 362 | 0.41 | 0.0065 | -0.0348 | 0.00 |
| 171 | -0.1088 | 0.0919 | 0.731 | 0.649 | 0.00 | 321 | 0.19 | 0.0089 | -0.0433 | 0.00 |
| 181 | -0.0774 | 0.0720 | 0.717 | 0.659 | 0.00 | 246 | 0.19 | 0.0119 | -0.0242 | 0.00 |
| 191 | -0.0510 | 0.0577 | 0.626 | 0.586 | 0.00 | 182 | 0.03 | 0.0153 | 0.1700 | 0.00 |
| 201 | -0.0903 | 0.1323 | 0.741 | 0.676 | 0.00 | 301 | 0.25 | 0.0070 | 0.1596 | 0.00 |
| 211 | -0.1082 | 0.0515 | 0.704 | 0.615 | 0.00 | 262 | 0.12 | 0.0180 | -0.0239 | 0.00 |
| 221 | -0.0923 | 0.1263 | 0.576 | 0.491 | 0.00 | 148 | 0.00 | 0.1227 | -0.0329 | 0.00 |
| 231 | -0.0506 | 0.0522 | 0.672 | 0.629 | 0.00 | 139 | 0.00 | 0.0412 | -0.0134 | 0.00 |
| 241 | -0.0909 | 0.0555 | 0.510 | 0.421 | 0.00 | 97 | 0.00 | 0.0562 | 0.0213 | 0.00 |
| 251 | -0.0778 | 0.0497 | 0.517 | 0.449 | 0.00 | 180 | 0.03 | 0.0452 | -0.0147 | 0.00 |
| 261 | -0.1007 | 0.1003 | 0.734 | 0.652 | 0.00 | 246 | 0.09 | 0.0187 | 0.0008 | 0.00 |
| 271 | -0.1069 | 0.0869 | 0.803 | 0.707 | 0.00 | 187 | 0.06 | 0.0268 | 0.0025 | 0.00 |
| 281 | 0.0019 | 0.0937 | 0.565 | 0.580 | 0.00 | 201 | 0.16 | 0.0201 | -0.0200 | 0.00 |
| 291 | -0.0798 | 0.0728 | 0.592 | 0.526 | 0.00 | 223 | 0.12 | 0.0220 | 0.0054 | 0.00 |
| 301 | -0.0857 | 0.0575 | 0.681 | 0.602 | 0.00 | 155 | 0.00 | 0.0494 | 0.0608 | 0.00 |
| 311 | -0.0516 | 0.1023 | 0.743 | 0.703 | 0.00 | 181 | 0.00 | 0.0323 | 0.0186 | 0.00 |
| 321 | -0.0570 | 0.0644 | 0.591 | 0.545 | 0.00 | 187 | 0.03 | 0.0189 | -0.0170 | 0.00 |
| 331 | -0.0596 | 0.0554 | 0.691 | 0.646 | 0.00 | 216 | 0.06 | 0.0337 | -0.0256 | 0.00 |
| 341 | -0.0782 | 0.0504 | 0.471 | 0.409 | 0.00 | 226 | 0.16 | 0.0301 | 0.2026 | 0.00 |
| 351 | -0.0764 | 0.0622 | 0.676 | 0.602 | 0.00 | 73 | 0.00 | 0.1020 | -0.0888 | 0.00 |
| 361 | -0.0406 | 0.0577 | 0.613 | 0.577 | 0.00 | 114 | 0.06 | 0.0852 | -0.0243 | 0.00 |
| 371 | -0.0138 | 0.0451 | 0.598 | 0.586 | 0.00 | 96 | 0.00 | 0.0953 | 0.1367 | 0.00 |
| 381 | -0.0775 | 0.0924 | 0.721 | 0.645 | 0.00 | 84 | 0.03 | 0.0731 | -0.0888 | 0.00 |
| 391 | -0.0567 | 0.0560 | 0.703 | 0.654 | 0.00 | 161 | 0.03 | 0.0932 | 0.0580 | 0.00 |
| 401 | -0.0316 | 0.0271 | 0.440 | 0.408 | 0.00 | 91 | 0.00 | 0.1002 | -0.0142 | 0.00 |
| 411 | -0.0343 | 0.0452 | 0.641 | 0.610 | 0.00 | 133 | 0.00 | 0.1645 | -0.1019 | 0.00 |
| 421 | -0.0172 | 0.0828 | 0.574 | 0.564 | 0.00 | 154 | 0.06 | 0.0815 | -0.0649 | 0.00 |
| 431 | 0.0031 | 0.0397 | 0.525 | 0.530 | 0.00 | 92 | 0.00 | 0.1495 | -0.0249 | 0.00 |
| 441 | -0.0782 | 0.0518 | 0.737 | 0.659 | 0.00 | 108 | 0.00 | 0.1176 | 0.0931 | 0.00 |
| 451 | -0.0341 | 0.0525 | 0.723 | 0.690 | 0.00 | 96 | 0.00 | 0.0957 | -0.2283 | 0.00 |
| 461 | -0.0080 | 0.0348 | 0.543 | 0.536 | 0.00 | 97 | 0.00 | 0.1819 | 0.0246 | 0.00 |
| 471 | -0.0217 | 0.0835 | 0.720 | 0.698 | 0.00 | 68 | 0.00 | 0.1290 | -0.1267 | 0.00 |
| 481 | -0.0469 | 0.0588 | 0.740 | 0.698 | 0.00 | 151 | 0.03 | 0.1239 | -0.2180 | 0.00 |
| 491 | -0.0186 | 0.0240 | 0.796 | 0.778 | 0.00 | 100 | 0.00 | 0.1350 | 0.1283 | 0.00 |
| 501 | -0.0362 | 0.0616 | 0.673 | 0.641 | 0.00 | 141 | 0.03 | 0.1280 | 0.0153 | 0.00 |
| 511 | -0.0309 | 0.0411 | 0.521 | 0.493 | 0.00 | 134 | 0.00 | 0.1128 | 0.0015 | 0.00 |
| 521 | 0.0000 | 0.0610 | 0.618 | 0.619 | 0.00 | 92 | 0.00 | 0.1150 | -0.1699 | 0.00 |
| 531 | -0.0589 | 0.0495 | 0.656 | 0.598 | 0.00 | 112 | 0.00 | 0.3415 | -0.0506 | 0.00 |
| 541 | -0.0085 | 0.0286 | 0.611 | 0.603 | 0.00 | 74 | 0.00 | 0.1573 | -0.0022 | 0.00 |
| 551 | -0.0430 | 0.0378 | 0.812 | 0.772 | 0.00 | 131 | 0.00 | 0.0871 | -0.1518 | 0.00 |
| 561 | -0.0412 | 0.0973 | 0.658 | 0.618 | 0.00 | 106 | 0.00 | 0.1582 | 0.0626 | 0.00 |
| 571 | -0.0111 | 0.0440 | 0.588 | 0.580 | 0.00 | 123 | 0.00 | 0.1079 | -0.0606 | 0.00 |
| 581 | -0.0168 | 0.0620 | 0.645 | 0.632 | 0.00 | 114 | 0.03 | 0.1114 | -0.0651 | 0.00 |
| 591 | -0.1449 | 0.0889 | 0.727 | 0.586 | 0.00 | 120 | 0.03 | 0.0821 | 0.0527 | 0.00 |
| 600 | -0.0640 | 0.0549 | 0.588 | 0.527 | 0.00 | 116 | 0.03 | 0.0878 | -0.0548 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0848 | 0.0836 | 0.00 | 316 | 0.30 |
| 100 | -0.0700 | 0.0672 | 0.00 | 263 | 0.16 |
| 150 | -0.0723 | 0.0639 | 0.00 | 305 | 0.22 |
| 200 | -0.0591 | 0.0712 | 0.00 | 209 | 0.07 |
| 250 | -0.0538 | 0.0679 | 0.00 | 188 | 0.07 |
| 300 | -0.0551 | 0.0684 | 0.00 | 202 | 0.08 |
| 350 | -0.0358 | 0.0655 | 0.00 | 99 | 0.02 |
| 400 | -0.0171 | 0.0561 | 0.00 | 103 | 0.01 |
| 450 | -0.0123 | 0.0539 | 0.00 | 89 | 0.00 |
| 500 | -0.0135 | 0.0504 | 0.00 | 106 | 0.00 |
| 550 | -0.0095 | 0.0498 | 0.00 | 99 | 0.00 |
| 600 | -0.0109 | 0.0541 | 0.00 | 96 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0389): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward +0.0045): The essential problem in the query is that the filament stops extruding midway through a print, resulting in stringy and not cohesive output. The printer's motor functions are proceeding fine, but the filament extrusion is inconsistent. The user is thinking there may be a clog in the extruder and is wondering the safest way to remove it. When using manual control and extruding at 220C, the filament comes out fine.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.713

**Untrained** (reward -0.0510): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0053): The essential problem in the query is that the extruder is not extruding the filament correctly, even though it was calibrated to extrude exactly 50/100 mm. The issue is that the extrusion is severely under extruded, and the nozzle is a 0.4 mm. The filament diameter is 2.94, and the extrusion multiplier is 1. The layer height is 0.16, and the first layer height is also 0.16. The filament diameter is 2.94, and the extrusion multiplier is 1. The fill density is 15%. The steps per unit is 1450, and the default acceleration is 3000. The default retract acceleration is 3000, and the default extrusion acceleration is 5. The extruder is not extruding the filament correctly, even though it was calibrated to extrude exactly 50/100 mm.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1122): The essential problem in the query is the inconsistent quality of the PLA print, which appears to have a glossy, uneven surface, especially noticeable in the inside of the object. This issue is not strongly related to the extrusion temperature, as the print was attempted at 215°C and 225°C, both of which resulted in the same problem. The print also seems to have a "catching" effect, where the material adheres to the print bed, which is not ideal for PLA printing. To avoid this issue, the following steps can be taken: 1. **Check the Build Plate Temperature**: Ensure that the build plate temperature is set correctly. A higher temperature can help prevent the material from sticking to the bed, but it should not be too high, as this can cause warping or other issues. A common starting point is 60°C to 80°C. 2. **Use a Build Plate Adhesive**: Applying a thin layer of adhesive to the build pl…

**Trained** (reward +0.0470): The essential problem in the query above is that the PLA print is not looking as expected. The print has some catching and it seems hit and miss, not strongly related to extrusion temperature. The print is using a QIDI dual extruder printer with Makerware 2.2.2.89 software and the parameters are 225°C for the extruder and 40°C for the build plate. The print is also using a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.428

**Untrained** (reward +0.0337): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. Additionally, the user may want to check their printer settings, such as nozzle size a…

**Trained** (reward +0.0664): The essential problem in the query is that the user is new to 3D printing and has printed two different pawn pieces from Thingiverse using Cura to convert the files. The user is unsure if the problem is with the configuration from Cura software or with the printer itself. The user has also printed a Baymax character from the SD printer and it looks awesome, suggesting that the problem might be with the configuration from Cura.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0283) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Statement: The issue you are encountering in Sitecore involves the inability to correctly reflect changes made using the order of sites in the Sitecore Experience Accelerator (SXA) site manager. Despite selecting sites and using the "Move Up" or "Move Down" functionality, the changes do not visibly update the site order on the page. ### Essential Problem: - **Issue**: The "Move Up" and "Move Down" arrows in the SXA Site Manager do not reflect changes correctly on the page. - **Prime Cause**: Potential conflict resolution is occurring in the background but is not visible through th…

- **step 1, worst** (reward -0.4022) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 600, best** (reward +0.0848) on _In Shirobako, the studio has to deliver the tapes to broadcasters physically. I'm not surprised that this is a process, but I am surprised that there's nothing more modern in place. Early on, we lear…_
  The essential problem in the query is that it expresses surprise that in an anime such as Shirobako, the studio has to deliver tapes to broadcasters physically. The speaker implies that with Japan's good internet speeds and the ability to compile files digitally, tape delivery is unnecessary, and asks if anime is still submitted by tape and why this might still be the case.

- **step 600, worst** (reward -0.0952) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  The problem is that the disk space on the user's Mac is low, even though the total disk capacity is 250GB and the system reports only 20GB of free space. The user has tried many solutions to solve the problem, but none have worked. The owner of the disk reported that the system has had the same issue since upgrading to High Sierra. The message from Disk Utility shows an “invalid key order” error which may be the root cause of the disk space consumption problem.
