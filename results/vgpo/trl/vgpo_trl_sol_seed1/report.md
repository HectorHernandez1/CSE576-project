# GRPO run `vgpo_trl_sol_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0503 at step 1 to -0.0240 at step 300; reward_std at the end 0.0420.
- Dev reward: -0.0799 at the first eval, best -0.0178 at step 300.
- At the end: kl 0.1847, mean completion length 44 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0503 | 0.0660 | 0.465 | 0.451 | 0.00 | 378 | 0.56 | 0.0004 | -0.0272 | 0.00 |
| 2 | -0.0682 | 0.0318 | 0.192 | 0.169 | 0.00 | 461 | 0.75 | 0.0008 | -0.0645 | 0.00 |
| 3 | -0.0507 | 0.0895 | 0.558 | 0.537 | 0.00 | 343 | 0.41 | 0.0009 | 0.2302 | 0.00 |
| 4 | -0.1149 | 0.0567 | 0.726 | 0.653 | 0.00 | 444 | 0.62 | 0.0007 | -0.0165 | 0.00 |
| 5 | -0.1225 | 0.0883 | 0.744 | 0.655 | 0.00 | 371 | 0.53 | 0.0008 | 0.0066 | 0.00 |
| 11 | -0.1093 | 0.0680 | 0.655 | 0.576 | 0.00 | 342 | 0.25 | 0.0011 | 0.0121 | 0.00 |
| 21 | -0.0793 | 0.0588 | 0.403 | 0.351 | 0.00 | 317 | 0.19 | 0.0026 | 0.0908 | 0.00 |
| 31 | -0.0994 | 0.0794 | 0.520 | 0.444 | 0.00 | 286 | 0.28 | 0.0036 | -0.0185 | 0.00 |
| 41 | -0.1159 | 0.1369 | 0.740 | 0.642 | 0.00 | 254 | 0.12 | 0.0028 | 0.0848 | 0.00 |
| 51 | -0.1764 | 0.1192 | 0.789 | 0.638 | 0.00 | 296 | 0.28 | 0.0037 | -0.0573 | 0.00 |
| 61 | -0.1744 | 0.1464 | 0.725 | 0.558 | 0.00 | 150 | 0.06 | 0.0052 | -0.3070 | 0.00 |
| 71 | -0.0834 | 0.0673 | 0.746 | 0.699 | 0.00 | 391 | 0.53 | 0.0037 | -0.0517 | 0.00 |
| 81 | -0.0619 | 0.0752 | 0.531 | 0.488 | 0.00 | 260 | 0.09 | 0.0080 | 0.0252 | 0.00 |
| 91 | -0.0461 | 0.0400 | 0.570 | 0.543 | 0.00 | 256 | 0.09 | 0.0092 | 0.0140 | 0.00 |
| 101 | -0.1121 | 0.0651 | 0.743 | 0.655 | 0.00 | 306 | 0.12 | 0.0104 | -0.0037 | 0.00 |
| 111 | -0.0080 | 0.0554 | 0.460 | 0.467 | 0.00 | 225 | 0.06 | 0.0210 | 0.0783 | 0.00 |
| 121 | -0.0552 | 0.0627 | 0.548 | 0.502 | 0.00 | 162 | 0.00 | 0.0310 | 0.0317 | 0.00 |
| 131 | -0.0268 | 0.1142 | 0.556 | 0.532 | 0.00 | 86 | 0.00 | 0.0391 | 0.0626 | 0.00 |
| 141 | -0.0905 | 0.1300 | 0.692 | 0.605 | 0.00 | 101 | 0.00 | 0.0754 | -0.2495 | 0.00 |
| 151 | -0.0721 | 0.0291 | 0.698 | 0.631 | 0.00 | 121 | 0.00 | 0.0360 | -0.0841 | 0.00 |
| 161 | -0.0256 | 0.0916 | 0.592 | 0.575 | 0.00 | 170 | 0.06 | 0.0228 | 0.1344 | 0.00 |
| 171 | -0.1585 | 0.0890 | 0.733 | 0.585 | 0.00 | 165 | 0.03 | 0.0291 | -0.4085 | 0.00 |
| 181 | -0.0756 | 0.0559 | 0.729 | 0.660 | 0.00 | 136 | 0.06 | 0.0406 | 0.3992 | 0.00 |
| 191 | -0.0916 | 0.0690 | 0.581 | 0.515 | 0.00 | 308 | 0.16 | 0.0231 | 0.1203 | 0.00 |
| 201 | -0.0338 | 0.0424 | 0.530 | 0.503 | 0.00 | 128 | 0.09 | 0.0496 | 0.1551 | 0.00 |
| 211 | -0.0632 | 0.0952 | 0.695 | 0.633 | 0.00 | 80 | 0.00 | 0.0763 | 1.1901 | 0.00 |
| 221 | -0.0127 | 0.0497 | 0.657 | 0.652 | 0.00 | 160 | 0.09 | 0.0476 | 0.1835 | 0.00 |
| 231 | -0.0378 | 0.0559 | 0.714 | 0.677 | 0.00 | 67 | 0.00 | 0.1300 | 0.1406 | 0.00 |
| 241 | -0.0327 | 0.1251 | 0.696 | 0.663 | 0.00 | 67 | 0.00 | 0.0841 | -0.1326 | 0.00 |
| 251 | -0.0593 | 0.0507 | 0.648 | 0.589 | 0.00 | 76 | 0.00 | 0.0574 | 0.1470 | 0.00 |
| 261 | -0.0014 | 0.0316 | 0.706 | 0.704 | 0.00 | 68 | 0.00 | 0.0887 | -0.0815 | 0.00 |
| 271 | -0.0294 | 0.0521 | 0.627 | 0.597 | 0.00 | 67 | 0.00 | 0.0774 | -0.1325 | 0.00 |
| 281 | 0.0401 | 0.0329 | 0.425 | 0.465 | 0.00 | 91 | 0.00 | 0.2782 | 0.1537 | 0.00 |
| 291 | -0.0593 | 0.0697 | 0.655 | 0.598 | 0.00 | 87 | 0.00 | 0.2132 | -0.2059 | 0.00 |
| 300 | -0.0240 | 0.0420 | 0.458 | 0.434 | 0.00 | 44 | 0.00 | 0.1847 | -0.0933 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0799 | 0.0922 | 0.00 | 230 | 0.13 |
| 100 | -0.0658 | 0.0739 | 0.00 | 229 | 0.10 |
| 150 | -0.0414 | 0.0718 | 0.00 | 115 | 0.02 |
| 200 | -0.0285 | 0.0618 | 0.00 | 105 | 0.02 |
| 250 | -0.0240 | 0.0621 | 0.00 | 69 | 0.00 |
| 300 | -0.0178 | 0.0572 | 0.00 | 67 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0396): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward +0.0273): The essential problem in the query is that the filament stops extruding midway through a print, resulting in stringy and non-cohesive output. The user suspects a clog in the extruder and is looking for the safest way to remove it.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.710

**Untrained** (reward -0.0495): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0426): The essential problem in the query is that the new extruder is not extruding the filament correctly, resulting in under-extruded and messy prints.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1499): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward -0.0437): The essential problem in the query is that the PLA print has a rough and uneven surface, especially around the inside of the object, despite trying different extrusion temperatures (215°C and 225°C). The print also seems to have some catching, which is not strongly related to the extrusion temperature.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.427

**Untrained** (reward +0.0345): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward +0.0251): The essential problem in the query is that the user is experiencing issues with the 3D printing of two different pawn pieces from Thingiverse, and they are unsure if the problem is with the configuration from Cura software or with the printer itself.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0502) on _Consider the following graph: Graph[ DirectedEdge @@@ { {9, 10}, {8, 9}, {1, 9}, {21, 22}, {20, 21}, {1, 21}, {23, 24}, {10, 23}, {22, 23} }, VertexLabels -> "Name", ImageSize -> Small ]I would like …_
  The essential problem is highlighting the nodes 8, 1, and 20 in the bottom left corner of a graph, with the label "A" to pinpoint these nodes.

- **step 1, worst** (reward -0.1934) on _I use Emacs mostly to write R using ESS. I like a large font to reduce eye strain so the last line of my .emacs file is: (set-default-font "Inconsolata-20") If I open a file of R code, this appears a…_
  ### Essential Problem: The user is experiencing a problem where R buffers opened in additional frames do not consistently display the desired large font size, as set in `.emacs` with `(:set-default-font "Inconsolata-20")`, for ESS. This discrepancy prevents them from writing code in a visually comfortable字体 for their ESS session, as the text appears too small. ### Reasoning: 1. The default `default-font`规定，which handles the font settings for all Emacs buffers. 2. The use of `:", exec-path" :true` allows the environment variable `$$R sourcing command` to influence the overall font size. 3. Wit…

- **step 300, best** (reward +0.0658) on _As can be seen there is no leftnav in the Photos app anymore.I'm not sure what I did to cause it to disappear (after years of no issues). How can I get it back? There's no obvious way in the Menu:_
  The essential problem in the query is that the left navigation menu has disappeared in the Photos app, and the user does not know how to retrieve it.

- **step 300, worst** (reward -0.2211) on _I recently upgraded from an Iphone 4 to a 5s. I have 4 different docks that worked with all my previous Iphones and Ipods - I just swapped out a cheap plastic holder around the connector that could h…_
  The essential problem in the query is the lack of availability of an appropriate adapter for the new iPhone 5s that can support both audio and hold the phone upright, without the need for both a prop and a cable/dongle.
