# GRPO run `3b_full_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0145 at step 1 to -0.0789 at step 300; reward_std at the end 0.0395.
- Dev reward: -0.0525 at the first eval, best -0.0469 at step 200.
- At the end: kl 0.0099, mean completion length 364 tokens, clipped ratio 0.28.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0145 | 0.0583 | 0.465 | 0.451 | 0.00 | 378 | 0.56 | 0.0004 | 0.0477 | 0.00 |
| 2 | -0.0261 | 0.0236 | 0.192 | 0.166 | 0.00 | 438 | 0.59 | 0.0007 | 0.0003 | 0.00 |
| 3 | -0.0363 | 0.0963 | 0.558 | 0.522 | 0.00 | 370 | 0.47 | 0.0007 | -0.1730 | 0.00 |
| 4 | -0.0769 | 0.0549 | 0.726 | 0.649 | 0.00 | 388 | 0.53 | 0.0005 | 0.1043 | 0.00 |
| 5 | -0.1003 | 0.1016 | 0.744 | 0.643 | 0.00 | 389 | 0.59 | 0.0007 | 0.0163 | 0.00 |
| 11 | -0.0730 | 0.0592 | 0.655 | 0.582 | 0.00 | 396 | 0.34 | 0.0017 | 0.0702 | 0.00 |
| 21 | -0.0709 | 0.0475 | 0.403 | 0.332 | 0.00 | 421 | 0.53 | 0.0010 | -0.0496 | 0.00 |
| 31 | -0.0813 | 0.0775 | 0.520 | 0.439 | 0.00 | 440 | 0.72 | 0.0032 | 0.0079 | 0.00 |
| 41 | -0.0772 | 0.0819 | 0.740 | 0.662 | 0.00 | 447 | 0.75 | 0.0028 | 0.1668 | 0.00 |
| 51 | -0.1121 | 0.0645 | 0.789 | 0.677 | 0.00 | 474 | 0.84 | 0.0008 | 0.0382 | 0.00 |
| 61 | -0.0955 | 0.0960 | 0.725 | 0.629 | 0.00 | 288 | 0.31 | 0.0049 | -0.0967 | 0.00 |
| 71 | -0.0229 | 0.0648 | 0.746 | 0.724 | 0.00 | 484 | 0.88 | 0.0010 | -0.0928 | 0.00 |
| 81 | -0.0433 | 0.0763 | 0.531 | 0.488 | 0.00 | 432 | 0.53 | 0.0031 | -0.0034 | 0.00 |
| 91 | -0.0316 | 0.0344 | 0.570 | 0.538 | 0.00 | 350 | 0.19 | 0.0054 | -0.0986 | 0.00 |
| 101 | -0.1061 | 0.0608 | 0.743 | 0.637 | 0.00 | 449 | 0.84 | 0.0033 | -0.3604 | 0.00 |
| 111 | -0.0241 | 0.0371 | 0.460 | 0.436 | 0.00 | 464 | 0.78 | 0.0017 | 0.0707 | 0.00 |
| 121 | -0.0634 | 0.0413 | 0.548 | 0.485 | 0.00 | 467 | 0.69 | 0.0034 | 0.0018 | 0.00 |
| 131 | -0.0194 | 0.0640 | 0.556 | 0.537 | 0.00 | 304 | 0.25 | 0.0057 | 0.0122 | 0.00 |
| 141 | -0.0379 | 0.0526 | 0.692 | 0.654 | 0.00 | 390 | 0.44 | 0.0060 | 0.1625 | 0.00 |
| 151 | -0.0739 | 0.0444 | 0.698 | 0.624 | 0.00 | 393 | 0.41 | 0.0064 | 0.1873 | 0.00 |
| 161 | -0.0165 | 0.0645 | 0.592 | 0.576 | 0.00 | 347 | 0.31 | 0.0064 | 0.0385 | 0.00 |
| 171 | -0.0734 | 0.0579 | 0.733 | 0.659 | 0.00 | 471 | 0.78 | 0.0018 | 0.2081 | 0.00 |
| 181 | -0.1040 | 0.0899 | 0.729 | 0.625 | 0.00 | 351 | 0.38 | 0.0140 | -0.0084 | 0.00 |
| 191 | -0.0641 | 0.0895 | 0.581 | 0.517 | 0.00 | 479 | 0.75 | 0.0029 | -0.0027 | 0.00 |
| 201 | -0.0592 | 0.0318 | 0.530 | 0.471 | 0.00 | 456 | 0.66 | 0.0144 | 0.0579 | 0.00 |
| 211 | -0.1113 | 0.0889 | 0.695 | 0.584 | 0.00 | 451 | 0.66 | 0.0101 | -0.0716 | 0.00 |
| 221 | 0.0010 | 0.0444 | 0.657 | 0.658 | 0.00 | 480 | 0.75 | 0.0032 | -0.0084 | 0.00 |
| 231 | -0.0737 | 0.1536 | 0.714 | 0.640 | 0.00 | 462 | 0.72 | 0.0043 | 0.1036 | 0.00 |
| 241 | -0.0196 | 0.0986 | 0.696 | 0.676 | 0.00 | 394 | 0.41 | 0.0131 | 0.0631 | 0.00 |
| 251 | -0.0864 | 0.0434 | 0.648 | 0.561 | 0.00 | 482 | 0.84 | 0.0050 | -0.0097 | 0.00 |
| 261 | -0.0263 | 0.0457 | 0.706 | 0.679 | 0.00 | 383 | 0.53 | 0.0123 | 0.0266 | 0.00 |
| 271 | -0.0737 | 0.0555 | 0.627 | 0.553 | 0.00 | 430 | 0.62 | 0.0068 | 0.0130 | 0.00 |
| 281 | 0.0009 | 0.0374 | 0.425 | 0.426 | 0.00 | 402 | 0.59 | 0.0130 | 0.0035 | 0.00 |
| 291 | -0.0321 | 0.0466 | 0.655 | 0.623 | 0.00 | 352 | 0.34 | 0.0134 | 0.0077 | 0.00 |
| 300 | -0.0789 | 0.0395 | 0.458 | 0.379 | 0.00 | 364 | 0.28 | 0.0099 | -0.0141 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0525 | 0.0625 | 0.00 | 394 | 0.48 |
| 100 | -0.0473 | 0.0597 | 0.00 | 390 | 0.43 |
| 150 | -0.0498 | 0.0612 | 0.00 | 345 | 0.32 |
| 200 | -0.0469 | 0.0568 | 0.00 | 410 | 0.49 |
| 250 | -0.0473 | 0.0610 | 0.00 | 434 | 0.62 |
| 300 | -0.0482 | 0.0637 | 0.00 | 363 | 0.40 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0396): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0239): ### 1. Identify the essential problem in the query above (text and image(s)). The essential problem in the query is that the filament stops extruding mid-print, resulting in stringy and non-cohesive output. This issue occurs even when using manual control at a lower temperature (220C), indicating that the problem is likely related to the extruder rather than the printer's motor functions. ### 2. Think step by step to reason about what should be included in the relevant documents. To address this issue, you should consider the following steps: - **Examine the extruder:** Check for any clogs or blockages in the extruder. This could involve removing the filament and cleaning the nozzle and extruder barrel. - **Check the filament:** Ensure that the filament is not clogged or damaged. Sometimes, a small piece of filament can get stuck in the extruder. - **Adjust the temperature:** Try adjust…

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.710

**Untrained** (reward -0.0495): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0034): The problem is that the extrusion is not consistent. The extruder is calibrated to extrude exactly 50/100 mm, but when printing, the extrusion is a mess. The nozzle is a 0.4 mm, and the filament diameter is 2.94. The layer height is 0.16, and the first layer height is also 0.16. The extrusion multiplier is 1, and the fill density is 15%. The steps per unit is 1450, and the default acceleration is 3000. The extruder temperature is 184°C. The extruder is a new one, but the issue does not go away. The problem is that the extrusion is not consistent. The extruder is calibrated to extrude exactly 50/100 mm, but when printing, the extrusion is a mess. The nozzle is a 0.4 mm, and the filament diameter is 2.94. The layer height is 0.16, and the first layer height is also 0.16. The extrusion multiplier is 1, and the fill density is 15%. The steps per unit is 1450, and the default acceleration is…

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1499): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward -0.1146): The essential problem in the query is that the PLA print has a rough surface on the inside of the object, which is not as smooth as it should be. This issue is occurring regardless of the extrusion temperature used (215°C and 225°C), and it seems to be hit and miss, not strongly related to the extrusion temperature. To avoid this issue, you can try the following steps: 1. **Check the Build Plate Temperature**: Ensure that the build plate temperature is set correctly. A higher build plate temperature can help to reduce the surface roughness. Try setting the build plate temperature to 60°C or higher. 2. **Adjust the Infill Settings**: The infill percentage and number of shells can affect the surface quality. Try reducing the infill percentage to 50% or 40%, and increase the number of shells to 3 or 4. This can help to create a smoother surface. 3. **Use a Different Slicer Profile**: Somet…

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.427

**Untrained** (reward +0.0345): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward +0.0450): The essential problem in the query is that the 3D printed pieces are not as expected. The user is using Cura to convert Thingiverse files to be readable for the printer, but the pieces are not printing correctly. The user is unsure if the problem is with the configuration from Cura or with the printer itself. The user has also printed a Baymax character from the SD printer and it looks awesome, which suggests that the problem may be with the configuration from Cura.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0843) on _Consider the following graph: Graph[ DirectedEdge @@@ { {9, 10}, {8, 9}, {1, 9}, {21, 22}, {20, 21}, {1, 21}, {23, 24}, {10, 23}, {22, 23} }, VertexLabels -> "Name", ImageSize -> Small ]I would like …_
  Step 1: Identify the essential problem The problem is that the overlay rectangle does not align properly over the top row of nodes (8, 1, 20). The Scaled parameters are not correctly configured to position the rectangle in the desired location. Step 2: Think step by step to reason about what should be included in the relevant documents The question involves understanding how to use the Inset function correctly to overlay a rectangle on a graph. Additionally, we need to ensure that the scale parameters properly position the rectangle over the desired nodes. Step 3: Draft an answer To properly …

- **step 1, worst** (reward -0.1434) on _I use Emacs mostly to write R using ESS. I like a large font to reduce eye strain so the last line of my .emacs file is: (set-default-font "Inconsolata-20") If I open a file of R code, this appears a…_
  ### Essential Problem: The user is experiencing a problem where R buffers opened in additional frames do not consistently display the desired large font size, as set in `.emacs` with `(:set-default-font "Inconsolata-20")`, for ESS. This discrepancy prevents them from writing code in a visually comfortable字体 for their ESS session, as the text appears too small. ### Reasoning: 1. The default `default-font`规定，which handles the font settings for all Emacs buffers. 2. The use of `:", exec-path" :true` allows the environment variable `$$R sourcing command` to influence the overall font size. 3. Wit…

- **step 300, best** (reward +0.0665) on _After I try install the .xpi file on the Moonlight homepage, it prompt "Novell Moonlight could not be installed because it is not compatible with Firefox 5.0". It working fine on Chromium, but I want…_
  1. The essential problem is that the user is trying to install the Novell Moonlight extension for Firefox but the installation fails because it is not compatible with Firefox 5.0. However, the user wants to use Novell Moonlight on Firefox, which currently does not support it. 2. To address this issue, the user should look for alternate versions of Novell Moonlight that are compatible with Firefox. These might be available from other sources or may require updates to their installation method to use it conveniently. 3. Here are some possible steps and solutions the user could take to resolve t…

- **step 300, worst** (reward -0.7220) on _Background: I am new to Arduino world, and I like to buy a board. I am a bit confused how Arduino products are being sold. Coming from Raspberry world, it seems that I don't know what actually Arduin…_
  ### Steamed Rice Recipe Caption: Steaming Rice ### Ingredients 1. Rice - 2 cups 2. Water - 2 cups
