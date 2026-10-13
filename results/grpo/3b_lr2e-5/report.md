# GRPO run `3b_lr2e-5`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 2e-05, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0742 at step 1 to -0.0572 at step 300; reward_std at the end 0.0537.
- Dev reward: -0.0508 at the first eval, best -0.0445 at step 300.
- At the end: kl 0.0234, mean completion length 226 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0742 | 0.1085 | 0.726 | 0.652 | 0.00 | 438 | 0.78 | 0.0000 | 0.0151 | 0.00 |
| 2 | -0.0581 | 0.0693 | 0.689 | 0.631 | 0.00 | 415 | 0.31 | 0.0009 | -0.0193 | 0.00 |
| 3 | -0.0664 | 0.1004 | 0.666 | 0.599 | 0.00 | 352 | 0.28 | 0.0011 | 0.0043 | 0.00 |
| 4 | -0.0684 | 0.0706 | 0.567 | 0.499 | 0.00 | 312 | 0.38 | 0.0014 | -0.1364 | 0.00 |
| 5 | -0.1031 | 0.1524 | 0.680 | 0.577 | 0.00 | 297 | 0.31 | 0.0011 | 0.0048 | 0.00 |
| 11 | -0.0582 | 0.0771 | 0.702 | 0.643 | 0.00 | 398 | 0.41 | 0.0012 | -0.0354 | 0.00 |
| 21 | -0.0703 | 0.0714 | 0.584 | 0.514 | 0.00 | 413 | 0.47 | 0.0061 | -0.1543 | 0.00 |
| 31 | -0.0457 | 0.0663 | 0.546 | 0.501 | 0.00 | 411 | 0.47 | 0.0038 | -0.0101 | 0.00 |
| 41 | -0.0357 | 0.0715 | 0.752 | 0.716 | 0.00 | 379 | 0.50 | 0.0078 | -0.0083 | 0.00 |
| 51 | -0.0298 | 0.0404 | 0.639 | 0.609 | 0.00 | 388 | 0.41 | 0.0029 | 0.2465 | 0.00 |
| 61 | -0.0913 | 0.0425 | 0.748 | 0.657 | 0.00 | 436 | 0.53 | 0.0035 | -0.3845 | 0.00 |
| 71 | -0.0242 | 0.0647 | 0.720 | 0.695 | 0.00 | 444 | 0.62 | 0.0028 | -0.0695 | 0.00 |
| 81 | -0.0995 | 0.0876 | 0.773 | 0.674 | 0.00 | 453 | 0.75 | 0.0022 | 0.0221 | 0.00 |
| 91 | -0.1039 | 0.0925 | 0.657 | 0.554 | 0.00 | 426 | 0.38 | 0.0025 | -0.0697 | 0.00 |
| 101 | -0.0255 | 0.0425 | 0.340 | 0.315 | 0.00 | 419 | 0.69 | 0.0063 | -0.0558 | 0.00 |
| 111 | -0.0939 | 0.0530 | 0.675 | 0.581 | 0.00 | 492 | 0.91 | 0.0008 | -0.0095 | 0.00 |
| 121 | -0.0154 | 0.1690 | 0.567 | 0.552 | 0.00 | 270 | 0.22 | 0.0118 | 0.3947 | 0.00 |
| 131 | -0.0063 | 0.0376 | 0.443 | 0.437 | 0.00 | 361 | 0.31 | 0.0088 | 0.0642 | 0.00 |
| 141 | -0.0267 | 0.0389 | 0.715 | 0.688 | 0.00 | 435 | 0.59 | 0.0219 | 0.0032 | 0.00 |
| 151 | -0.0786 | 0.0493 | 0.500 | 0.421 | 0.00 | 352 | 0.41 | 0.0163 | 0.0004 | 0.00 |
| 161 | -0.0568 | 0.0462 | 0.699 | 0.642 | 0.00 | 456 | 0.69 | 0.0229 | 0.0457 | 0.00 |
| 171 | -0.0547 | 0.0354 | 0.731 | 0.676 | 0.00 | 408 | 0.34 | 0.0084 | 0.0091 | 0.00 |
| 181 | -0.0075 | 0.0445 | 0.717 | 0.710 | 0.00 | 406 | 0.44 | 0.2598 | 0.0015 | 0.00 |
| 191 | -0.0400 | 0.0706 | 0.626 | 0.586 | 0.00 | 341 | 0.31 | 0.0117 | -0.0669 | 0.00 |
| 201 | -0.0365 | 0.0754 | 0.741 | 0.705 | 0.00 | 416 | 0.38 | 0.0127 | 0.0422 | 0.00 |
| 211 | -0.0649 | 0.0378 | 0.704 | 0.639 | 0.00 | 454 | 0.72 | 0.0091 | -0.0050 | 0.00 |
| 221 | -0.1208 | 0.1321 | 0.576 | 0.456 | 0.00 | 261 | 0.12 | 0.0283 | -0.0163 | 0.00 |
| 231 | -0.0396 | 0.0468 | 0.672 | 0.633 | 0.00 | 441 | 0.59 | 0.0103 | 0.0958 | 0.00 |
| 241 | -0.0945 | 0.0487 | 0.510 | 0.416 | 0.00 | 278 | 0.12 | 0.0229 | 0.0623 | 0.00 |
| 251 | -0.0623 | 0.0294 | 0.517 | 0.455 | 0.00 | 236 | 0.09 | 0.1569 | 0.0952 | 0.00 |
| 261 | -0.0849 | 0.0540 | 0.734 | 0.650 | 0.00 | 312 | 0.19 | 0.0219 | -0.1818 | 0.00 |
| 271 | -0.0774 | 0.0705 | 0.803 | 0.726 | 0.00 | 177 | 0.09 | 0.0264 | 0.0462 | 0.00 |
| 281 | 0.0362 | 0.0890 | 0.565 | 0.601 | 0.00 | 251 | 0.06 | 0.0441 | 0.0180 | 0.00 |
| 291 | -0.0607 | 0.0706 | 0.592 | 0.531 | 0.00 | 207 | 0.03 | 0.0254 | -0.2237 | 0.00 |
| 300 | -0.0572 | 0.0537 | 0.663 | 0.605 | 0.00 | 226 | 0.03 | 0.0234 | -0.0183 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0508 | 0.0632 | 0.00 | 410 | 0.53 |
| 100 | -0.0529 | 0.0612 | 0.00 | 379 | 0.42 |
| 150 | -0.0500 | 0.0614 | 0.00 | 352 | 0.33 |
| 200 | -0.0487 | 0.0548 | 0.00 | 392 | 0.43 |
| 250 | -0.0505 | 0.0656 | 0.00 | 297 | 0.20 |
| 300 | -0.0445 | 0.0586 | 0.00 | 308 | 0.20 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0389): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0056): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following steps should be included in the relevant documents: 1. Check the extruder for any clogs or blockages. 2. Clean the extruder and ensure that the filament is not clogged. 3. Check the filament for any issues, such as being too thin or too thick. 4. Check the printer's firmware and settings to ensure that they are set correctly for the filament being used. 5. If the issue persists, consider replacing the extruder or the filament. Answer: The safest way to remove a clog in the extruder is to clean it thoroughly and ensure that the filament is not clogged. If the issue persist…

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.713

**Untrained** (reward -0.0510): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0565): The problem is that the extruder is not extruding the filament correctly. The extruder is calibrated to extrude exactly 50/100 mm, but when printing, the extrusion is a mess. The nozzle is a 0.4 mm, and the filament diameter is 2.94. The layer height is 0.16, and the extrusion multiplier is 1. The extruder temperature is 184°C. The steps per unit is 1450, and the default acceleration is 3000. The extruder is not extruding the filament correctly, and the extrusion is a mess. The extruder is not extruding the filament correctly, and the extrusion is a mess. The extruder is not extruding the filament correctly, and the extrusion is a mess. The extruder is not extruding the filament correctly, and the extrusion is a mess. The extruder is not extruding the filament correctly, and the extrusion is a mess. The extruder is not extruding the filament correctly, and the extrusion is a mess. The e…

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1122): The essential problem in the query is the inconsistent quality of the PLA print, which appears to have a glossy, uneven surface, especially noticeable in the inside of the object. This issue is not strongly related to the extrusion temperature, as the print was attempted at 215°C and 225°C, both of which resulted in the same problem. The print also seems to have a "catching" effect, where the material adheres to the print bed, which is not ideal for PLA printing. To avoid this issue, the following steps can be taken: 1. **Check the Build Plate Temperature**: Ensure that the build plate temperature is set correctly. A higher temperature can help prevent the material from sticking to the bed, but it should not be too high, as this can cause warping or other issues. A common starting point is 60°C to 80°C. 2. **Use a Build Plate Adhesive**: Applying a thin layer of adhesive to the build pl…

**Trained** (reward +0.0086): The essential problem in the query is that the PLA print is not looking as expected, and the extrusion temperature is not strongly related to the quality of the print. The print has some catching and the surface is not smooth. The extrusion temperature is set to 225°C, and the build plate temperature is set to 40°C. The print is made using a QIDI dual extruder printer with Makerware 2.2.2.89 software. To avoid this issue, you can try the following steps: 1. Check the filament: Make sure the filament is not damaged or clogged. If the filament is damaged, it can cause the print to have catching or uneven surfaces. 2. Check the extrusion settings: Make sure the extrusion temperature is set correctly. The extrusion temperature should be around 220°C for PLA. If the temperature is too high or too low, it can cause the print to have catching or uneven surfaces. 3. Check the build plate temper…

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.428

**Untrained** (reward +0.0337): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. Additionally, the user may want to check their printer settings, such as nozzle size a…

**Trained** (reward -0.0080): The essential problem in the query is that the 3D printed pieces are not as expected. The user is using Cura to convert the files for the 3D printer, but the printed pieces are not as expected. The user is trying to print two different pawn pieces from Thingiverse, but the pieces are not as expected. The user is also trying to print a Baymax character, but the character is not as expected. The user is trying to figure out if the problem is with the configuration from Cura or with the printer itself. The user is trying to find the relevant documents to help answer the question. The relevant documents are the Thingiverse files and the Cura software. The answer is that the problem is with the configuration from Cura. The user should check the settings in Cura to make sure they are correct for the printer.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0783) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Statement: The issue you are encountering in Sitecore involves the inability to correctly reflect changes made using the order of sites in the Sitecore Experience Accelerator (SXA) site manager. Despite selecting sites and using the "Move Up" or "Move Down" functionality, the changes do not visibly update the site order on the page. ### Essential Problem: - **Issue**: The "Move Up" and "Move Down" arrows in the SXA Site Manager do not reflect changes correctly on the page. - **Prime Cause**: Potential conflict resolution is occurring in the background but is not visible through th…

- **step 1, worst** (reward -0.4022) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0717) on _In PPO with clipped surrogate objective (see the paper here), we have the following objective:The shape of the function is shown in the image below, and depends on whether the advantage is positive o…_
  The key point in the query is that clipping the surrogate objective function losesLess useful information due to bounded advantage compared to the non-clip version. This is particularly problematic when A is positive since it cancels the desired profit effect.

- **step 300, worst** (reward -0.2306) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  The error message "error: btn:1: invalid key order (1) oid 440198 / oxid 114577 fsroot tree is invalid" indicates that there is an issue with the file system. The system cannot read the disk based on the information given. To fix this issue, you should check if the disk is properly formatted and could potentially need a reformatulation. One way to do this is to use the "Previous Version of Bootable DMG" to use a previous version of macOS to check or fix the disk's file system. If the issue persists, reinstalling the operating system might be necessary.
