# GRPO run `3b_first`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0742 at step 1 to -0.0955 at step 300; reward_std at the end 0.1403.
- Dev reward: -0.0623 at the first eval, best -0.0608 at step 150.
- At the end: kl 0.0011, mean completion length 237 tokens, clipped ratio 0.12.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0742 | 0.1085 | 0.726 | 0.652 | 0.00 | 438 | 0.78 | 0.0006 | 0.0159 | 0.00 |
| 2 | -0.0576 | 0.0926 | 0.689 | 0.631 | 0.00 | 420 | 0.47 | 0.0009 | -0.0256 | 0.00 |
| 3 | -0.0970 | 0.1320 | 0.666 | 0.569 | 0.00 | 350 | 0.41 | 0.0009 | 0.0223 | 0.00 |
| 4 | -0.0670 | 0.0763 | 0.567 | 0.500 | 0.00 | 315 | 0.41 | 0.0010 | -0.1287 | 0.00 |
| 5 | -0.1013 | 0.1533 | 0.680 | 0.578 | 0.00 | 313 | 0.34 | 0.0010 | -0.0725 | 0.00 |
| 11 | -0.0548 | 0.0768 | 0.702 | 0.647 | 0.00 | 397 | 0.34 | 0.0010 | -0.0297 | 0.00 |
| 21 | -0.0617 | 0.0776 | 0.584 | 0.523 | 0.00 | 335 | 0.28 | 0.0011 | -0.0092 | 0.00 |
| 31 | -0.0879 | 0.0897 | 0.546 | 0.458 | 0.00 | 325 | 0.25 | 0.0011 | -0.0672 | 0.00 |
| 41 | -0.0425 | 0.0918 | 0.752 | 0.709 | 0.00 | 346 | 0.28 | 0.0010 | 0.0105 | 0.00 |
| 51 | -0.0396 | 0.0959 | 0.639 | 0.599 | 0.00 | 312 | 0.28 | 0.0008 | -0.0359 | 0.00 |
| 61 | -0.1169 | 0.0939 | 0.748 | 0.632 | 0.00 | 318 | 0.31 | 0.0009 | -0.1067 | 0.00 |
| 71 | -0.0332 | 0.0512 | 0.720 | 0.686 | 0.00 | 451 | 0.50 | 0.0009 | -0.1348 | 0.00 |
| 81 | -0.1101 | 0.1050 | 0.773 | 0.663 | 0.00 | 397 | 0.66 | 0.0006 | 0.1903 | 0.00 |
| 91 | -0.1259 | 0.1218 | 0.657 | 0.532 | 0.00 | 359 | 0.31 | 0.0008 | 0.0085 | 0.00 |
| 101 | -0.0075 | 0.0472 | 0.340 | 0.333 | 0.00 | 420 | 0.59 | 0.0006 | 0.0092 | 0.00 |
| 111 | -0.1009 | 0.0506 | 0.675 | 0.574 | 0.00 | 454 | 0.75 | 0.0005 | -0.0098 | 0.00 |
| 121 | -0.0672 | 0.1818 | 0.567 | 0.500 | 0.00 | 219 | 0.12 | 0.0010 | -0.0288 | 0.00 |
| 131 | 0.0019 | 0.0445 | 0.443 | 0.445 | 0.00 | 376 | 0.41 | 0.0010 | -0.1398 | 0.00 |
| 141 | -0.0257 | 0.0437 | 0.715 | 0.689 | 0.00 | 456 | 0.75 | 0.0004 | -0.0020 | 0.00 |
| 151 | -0.0859 | 0.0456 | 0.500 | 0.414 | 0.00 | 336 | 0.44 | 0.0008 | -0.1020 | 0.00 |
| 161 | -0.0897 | 0.1298 | 0.699 | 0.609 | 0.00 | 388 | 0.59 | 0.0012 | 0.3281 | 0.00 |
| 171 | -0.1301 | 0.1286 | 0.731 | 0.601 | 0.00 | 353 | 0.25 | 0.0011 | -0.0223 | 0.00 |
| 181 | -0.0356 | 0.0470 | 0.717 | 0.682 | 0.00 | 377 | 0.38 | 0.0011 | -0.0235 | 0.00 |
| 191 | -0.0460 | 0.0787 | 0.626 | 0.580 | 0.00 | 301 | 0.25 | 0.0009 | -0.1092 | 0.00 |
| 201 | -0.0901 | 0.1793 | 0.741 | 0.651 | 0.00 | 343 | 0.34 | 0.0009 | -0.1158 | 0.00 |
| 211 | -0.0803 | 0.0399 | 0.704 | 0.623 | 0.00 | 433 | 0.66 | 0.0007 | 0.0003 | 0.00 |
| 221 | -0.1352 | 0.1717 | 0.576 | 0.441 | 0.00 | 216 | 0.06 | 0.0011 | -0.2119 | 0.00 |
| 231 | -0.0442 | 0.0637 | 0.672 | 0.628 | 0.00 | 451 | 0.62 | 0.0007 | -0.1257 | 0.00 |
| 241 | -0.1038 | 0.0974 | 0.510 | 0.406 | 0.00 | 218 | 0.16 | 0.0016 | -0.0841 | 0.00 |
| 251 | -0.0833 | 0.0334 | 0.517 | 0.434 | 0.00 | 275 | 0.09 | 0.0013 | -0.0720 | 0.00 |
| 261 | -0.0741 | 0.0470 | 0.734 | 0.660 | 0.00 | 435 | 0.66 | 0.0007 | -0.2229 | 0.00 |
| 271 | -0.1314 | 0.1317 | 0.803 | 0.672 | 0.00 | 305 | 0.31 | 0.0011 | -0.0379 | 0.00 |
| 281 | -0.0250 | 0.1437 | 0.565 | 0.540 | 0.00 | 308 | 0.19 | 0.0010 | -0.0066 | 0.00 |
| 291 | -0.0912 | 0.1211 | 0.592 | 0.501 | 0.00 | 251 | 0.09 | 0.0010 | -0.1304 | 0.00 |
| 300 | -0.0955 | 0.1403 | 0.663 | 0.567 | 0.00 | 237 | 0.12 | 0.0011 | 0.0015 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0623 | 0.0897 | 0.00 | 330 | 0.31 |
| 100 | -0.0647 | 0.0796 | 0.00 | 333 | 0.33 |
| 150 | -0.0608 | 0.0823 | 0.00 | 336 | 0.37 |
| 200 | -0.0657 | 0.0905 | 0.00 | 336 | 0.36 |
| 250 | -0.0614 | 0.0865 | 0.00 | 341 | 0.38 |
| 300 | -0.0617 | 0.0825 | 0.00 | 338 | 0.35 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0389): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0967): ### Essential Problem: The printer is experiencing issues with filament extrusion, resulting in inconsistent and stringy output. The problem seems to be related to a clog in the extruder, but the printer functions properly when manually controlled at a lower temperature. ### Relevant Documents: 1. **Filament Clog Removal Guide**: Information on safely and effectively removing a filament clog from the extruder. 2. **Extruder Temperature Settings**: Guidelines on optimal temperature settings for filament extrusion. 3. **Filament Quality and Consistency**: Tips on maintaining filament quality and ensuring consistent extrusion. 4. **Printer Maintenance and Troubleshooting**: Steps for cleaning and maintaining the printer to prevent clogs and ensure proper operation. ### Step-by-Step Reasoning: 1. **Identify the Issue**: The printer is not extruding filament properly, resulting in stringy ou…

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.713

**Untrained** (reward -0.0510): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward -0.0510): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1122): The essential problem in the query is the inconsistent quality of the PLA print, which appears to have a glossy, uneven surface, especially noticeable in the inside of the object. This issue is not strongly related to the extrusion temperature, as the print was attempted at 215°C and 225°C, both of which resulted in the same problem. The print also seems to have a "catching" effect, where the material adheres to the print bed, which is not ideal for PLA printing. To avoid this issue, the following steps can be taken: 1. **Check the Build Plate Temperature**: Ensure that the build plate temperature is set correctly. A higher temperature can help prevent the material from sticking to the bed, but it should not be too high, as this can cause warping or other issues. A common starting point is 60°C to 80°C. 2. **Use a Build Plate Adhesive**: Applying a thin layer of adhesive to the build pl…

**Trained** (reward -0.1246): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as expected. This issue seems to occur regardless of the extrusion temperature used (215°C and 225°C) and is not strongly related to the extrusion temperature. The problem is also not consistently reproducible, as an earlier similar print at 220°C was not as bad but still had some issues. To address this problem, the following steps can be taken: 1. **Check the Filament Quality**: Ensure that the PLA filament used is of high quality and free from contaminants. Sometimes, the filament can contain small particles or impurities that can cause such issues. 2. **Inspect the Build Plate**: Verify that the build plate is clean and free from any debris or residue. A dirty or contaminated build plate can cause the filament to stick to it, leading to the white substance inside…

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.428

**Untrained** (reward +0.0337): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. Additionally, the user may want to check their printer settings, such as nozzle size a…

**Trained** (reward +0.0322): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0783) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Statement: The issue you are encountering in Sitecore involves the inability to correctly reflect changes made using the order of sites in the Sitecore Experience Accelerator (SXA) site manager. Despite selecting sites and using the "Move Up" or "Move Down" functionality, the changes do not visibly update the site order on the page. ### Essential Problem: - **Issue**: The "Move Up" and "Move Down" arrows in the SXA Site Manager do not reflect changes correctly on the page. - **Prime Cause**: Potential conflict resolution is occurring in the background but is not visible through th…

- **step 1, worst** (reward -0.4022) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0225) on _I was watching a video in my online course where I'm learning about A.I. I am a very beginner in it. At one point in the course, the instructor says that reinforcement learning (RL) needs a deep lear…_
  The user has asked a question regarding the difference between reinforcement learning (RL) and supervised learning, particularly focusing on the role of deep learning in reinforcement learning. The user is seeking clarity on the distinction between RL being an unsupervised learning approach and RL using deep learning making it appear more like a supervised learning approach. This confusion arises when the user associates RL with deep learning, which they think would make RL resemble a supervised learning method. To provide an answer, we should reference documents that explain the fundamental …

- **step 300, worst** (reward -0.2482) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  The problem in the query is storage space not being displayed correctly.
