# GRPO run `3b_len_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 2e-05, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0426 at step 1 to -0.0258 at step 300; reward_std at the end 0.0463.
- Dev reward: -0.0900 at the first eval, best -0.0081 at step 300.
- At the end: kl 0.3219, mean completion length 61 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0426 | 0.0624 | 0.465 | 0.458 | 0.00 | 376 | 0.59 | 0.0005 | -0.0097 | 0.00 |
| 2 | -0.0656 | 0.0281 | 0.192 | 0.170 | 0.00 | 447 | 0.75 | 0.0008 | -0.0513 | 0.00 |
| 3 | -0.0514 | 0.0920 | 0.559 | 0.537 | 0.00 | 341 | 0.47 | 0.0009 | 0.0021 | 0.00 |
| 4 | -0.1234 | 0.0652 | 0.726 | 0.640 | 0.00 | 406 | 0.56 | 0.0010 | -0.0421 | 0.00 |
| 5 | -0.1353 | 0.0861 | 0.745 | 0.650 | 0.00 | 419 | 0.72 | 0.0009 | -0.0255 | 0.00 |
| 11 | -0.1164 | 0.0575 | 0.656 | 0.568 | 0.00 | 322 | 0.28 | 0.0011 | 0.1363 | 0.00 |
| 21 | -0.0906 | 0.0460 | 0.403 | 0.345 | 0.00 | 366 | 0.38 | 0.0017 | 0.1497 | 0.00 |
| 31 | -0.1096 | 0.0878 | 0.522 | 0.437 | 0.00 | 301 | 0.34 | 0.0030 | 0.0836 | 0.00 |
| 41 | -0.1379 | 0.1302 | 0.739 | 0.622 | 0.00 | 273 | 0.16 | 0.0052 | 0.0291 | 0.00 |
| 51 | -0.2079 | 0.1330 | 0.787 | 0.605 | 0.00 | 307 | 0.22 | 0.0061 | -0.0355 | 0.00 |
| 61 | -0.1614 | 0.1200 | 0.725 | 0.576 | 0.00 | 196 | 0.06 | 0.0054 | -0.0685 | 0.00 |
| 71 | -0.1007 | 0.1184 | 0.747 | 0.682 | 0.00 | 390 | 0.50 | 0.0028 | -0.1377 | 0.00 |
| 81 | -0.0593 | 0.0733 | 0.528 | 0.496 | 0.00 | 323 | 0.28 | 0.0057 | -0.0432 | 0.00 |
| 91 | -0.0434 | 0.0404 | 0.571 | 0.538 | 0.00 | 179 | 0.03 | 0.0189 | -0.0447 | 0.00 |
| 101 | -0.1090 | 0.0576 | 0.742 | 0.654 | 0.00 | 275 | 0.12 | 0.0110 | -0.0284 | 0.00 |
| 111 | -0.0347 | 0.0567 | 0.460 | 0.448 | 0.00 | 286 | 0.12 | 0.0135 | 0.0828 | 0.00 |
| 121 | -0.0624 | 0.0536 | 0.550 | 0.501 | 0.00 | 215 | 0.00 | 0.0267 | -0.0064 | 0.00 |
| 131 | -0.0324 | 0.1239 | 0.556 | 0.525 | 0.00 | 86 | 0.00 | 0.0617 | -0.1023 | 0.00 |
| 141 | -0.0756 | 0.0773 | 0.694 | 0.636 | 0.00 | 249 | 0.25 | 0.0381 | 0.2054 | 0.00 |
| 151 | -0.0670 | 0.0352 | 0.697 | 0.637 | 0.00 | 165 | 0.03 | 0.0586 | 0.0450 | 0.00 |
| 161 | -0.0622 | 0.0946 | 0.590 | 0.531 | 0.00 | 101 | 0.00 | 0.1108 | -0.0323 | 0.00 |
| 171 | -0.1134 | 0.1093 | 0.732 | 0.622 | 0.00 | 120 | 0.00 | 0.0911 | -0.0415 | 0.00 |
| 181 | -0.0896 | 0.0524 | 0.730 | 0.646 | 0.00 | 140 | 0.03 | 0.1064 | 0.0304 | 0.00 |
| 191 | -0.0678 | 0.0756 | 0.583 | 0.526 | 0.00 | 194 | 0.06 | 0.2997 | 0.0346 | 0.00 |
| 201 | -0.0324 | 0.0333 | 0.532 | 0.502 | 0.00 | 119 | 0.00 | 0.1174 | -0.0034 | 0.00 |
| 211 | -0.1002 | 0.1059 | 0.696 | 0.599 | 0.00 | 116 | 0.00 | 0.0942 | -0.0440 | 0.00 |
| 221 | -0.0072 | 0.0480 | 0.656 | 0.654 | 0.00 | 143 | 0.00 | 0.1008 | 0.0276 | 0.00 |
| 231 | -0.0429 | 0.0417 | 0.712 | 0.677 | 0.00 | 164 | 0.00 | 0.0822 | 0.0936 | 0.00 |
| 241 | -0.0030 | 0.0853 | 0.697 | 0.700 | 0.00 | 151 | 0.00 | 0.1055 | -0.1553 | 0.00 |
| 251 | -0.0742 | 0.0479 | 0.648 | 0.579 | 0.00 | 136 | 0.00 | 0.1127 | -0.0848 | 0.00 |
| 261 | 0.0042 | 0.0263 | 0.706 | 0.710 | 0.00 | 83 | 0.00 | 0.1355 | -0.0351 | 0.00 |
| 271 | -0.0272 | 0.0480 | 0.628 | 0.602 | 0.00 | 76 | 0.00 | 0.1443 | -0.1326 | 0.00 |
| 281 | 0.0154 | 0.0301 | 0.426 | 0.443 | 0.00 | 111 | 0.00 | 0.2703 | 0.0257 | 0.00 |
| 291 | -0.0286 | 0.0526 | 0.654 | 0.625 | 0.00 | 77 | 0.00 | 0.2746 | -0.0971 | 0.00 |
| 300 | -0.0258 | 0.0463 | 0.454 | 0.429 | 0.00 | 61 | 0.00 | 0.3219 | -0.0397 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0900 | 0.1016 | 0.00 | 229 | 0.16 |
| 100 | -0.0701 | 0.0794 | 0.00 | 232 | 0.12 |
| 150 | -0.0404 | 0.0684 | 0.00 | 115 | 0.01 |
| 200 | -0.0280 | 0.0601 | 0.00 | 103 | 0.00 |
| 250 | -0.0207 | 0.0542 | 0.00 | 100 | 0.00 |
| 300 | -0.0081 | 0.0557 | 0.00 | 79 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0389): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0087): The essential problem is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is functioning fine, but the filament is not coming out in the correct amount. The user is thinking that there may be a clog in the extruder.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.713

**Untrained** (reward -0.0510): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0266): The essential problem is that the new extruder is not extruding the filament correctly, even though it was calibrated to extrude exactly 50/100 mm. The extrusion is clean when extruding manually, but it is a mess when printing. The settings in Slic3 and Marlin do not seem to be the cause of the problem.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1122): The essential problem in the query is the inconsistent quality of the PLA print, which appears to have a glossy, uneven surface, especially noticeable in the inside of the object. This issue is not strongly related to the extrusion temperature, as the print was attempted at 215°C and 225°C, both of which resulted in the same problem. The print also seems to have a "catching" effect, where the material adheres to the print bed, which is not ideal for PLA printing. To avoid this issue, the following steps can be taken: 1. **Check the Build Plate Temperature**: Ensure that the build plate temperature is set correctly. A higher temperature can help prevent the material from sticking to the bed, but it should not be too high, as this can cause warping or other issues. A common starting point is 60°C to 80°C. 2. **Use a Build Plate Adhesive**: Applying a thin layer of adhesive to the build pl…

**Trained** (reward -0.0994): The essential problem is that the PLA print has a white spot inside the orange object, which is not as bad as it was at 220°C but still has some catching. The extrusion temperature seems to be the cause of this issue, but it is not strongly related to the temperature. The problem can be avoided by adjusting the extrusion temperature or using a different material.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.428

**Untrained** (reward +0.0337): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. Additionally, the user may want to check their printer settings, such as nozzle size a…

**Trained** (reward +0.0588): The essential problem is that the 3D printed pieces are not as expected. The user is using Cura to convert the files to be readable for the printer, but the pieces are not as expected. The user is thinking that the problem is with the configuration from Cura.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0604) on _Consider the following graph: Graph[ DirectedEdge @@@ { {9, 10}, {8, 9}, {1, 9}, {21, 22}, {20, 21}, {1, 21}, {23, 24}, {10, 23}, {22, 23} }, VertexLabels -> "Name", ImageSize -> Small ]I would like …_
  The problem with the given code is how to position the `Inset` object within the graph. Using `Scaled` values for positioning the `Inset` to cover the top row of nodes accurately requires attention to the position coordinates and the layout of the nodes inside the `Graph`. Here is the correct code that handles rectification of the alignment issues: ```mathematica (* Define edge table *) edges = Flatten /@ Cases[ReplaceAll[DirectedEdge @@@ { {9, 10}, {8, 9}, {1, 9}, {21, 22}, {20, 21}, {1, 21}, {23, 24}, {10, 23}, {22, 23} }, DirectedEdge[_, i_] :> Rule[i, i]], DirectedEdge[_, _]] (* Define pa…

- **step 1, worst** (reward -0.1620) on _I use Emacs mostly to write R using ESS. I like a large font to reduce eye strain so the last line of my .emacs file is: (set-default-font "Inconsolata-20") If I open a file of R code, this appears a…_
  The essential problem in the given query is that when multiple frames are opened with C-x 5 2 in Emacs while using the R package ESS, the text is displayed in a font size that is much smaller than desired, despite using the default font "Inconsolata" in the .emacs file. Here's a step-by-step reasoning to include relevant documents: ### Step 1: Locate the .emacs File Before starting to look for the document, ensure that the .emacs file is present in the workspace where the user is working with Emacs and the R package. ### Step 2: Check .emacs File for Default Font Definition Once the .emacs fi…

- **step 300, best** (reward +0.0981) on _Everything seems ok in smplayer except that. Youtube also works in internet browsers.Changing smtube settings doesn't help_
  The essential problem is that SMPlayer is not working properly to play YouTube videos.

- **step 300, worst** (reward -0.1137) on _I recently upgraded from an Iphone 4 to a 5s. I have 4 different docks that worked with all my previous Iphones and Ipods - I just swapped out a cheap plastic holder around the connector that could h…_
  The essential problem is that the user needs an adapter for an old Apple dock that holds the base of the phone so it stays upright. There is no suitable adapter available that fulfills all these requirements, and the costs of the adapters are too high.
