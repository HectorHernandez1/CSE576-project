# GRPO run `3b_full_retr`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = rank-score (mrr) gain over the caption query under Qwen/Qwen3-Embedding-0.6B (retrieval mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1231 at step 1 to -0.1003 at step 300; reward_std at the end 0.2351.
- Dev reward: -0.0773 at the first eval, best -0.0579 at step 200.
- At the end: kl 0.0710, mean completion length 151 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_rank | rewrite_rank | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1231 | 0.2547 | 1.000 | 0.917 | 0.00 | 432 | 0.72 | 0.0002 | 0.0051 | 0.00 |
| 2 | 0.0757 | 0.2644 | 0.550 | 0.664 | 0.00 | 423 | 0.50 | 0.0008 | -0.0016 | 0.00 |
| 3 | -0.2058 | 0.5050 | 0.750 | 0.569 | 0.00 | 316 | 0.19 | 0.0010 | 0.0414 | 0.00 |
| 4 | -0.2396 | 0.2654 | 1.000 | 0.786 | 0.00 | 327 | 0.44 | 0.0009 | -0.0239 | 0.00 |
| 5 | -0.0830 | 0.2619 | 0.510 | 0.450 | 0.00 | 288 | 0.28 | 0.0009 | -0.0420 | 0.00 |
| 11 | -0.0796 | 0.1820 | 0.625 | 0.578 | 0.00 | 383 | 0.28 | 0.0009 | -0.0049 | 0.00 |
| 21 | 0.0754 | 0.2014 | 0.092 | 0.195 | 0.00 | 347 | 0.34 | 0.0011 | 0.0617 | 0.00 |
| 31 | -0.0887 | 0.1502 | 0.556 | 0.500 | 0.00 | 397 | 0.34 | 0.0016 | 0.0074 | 0.00 |
| 41 | -0.0980 | 0.2280 | 1.000 | 0.928 | 0.00 | 328 | 0.31 | 0.0015 | 0.1176 | 0.00 |
| 51 | 0.0222 | 0.2792 | 0.350 | 0.398 | 0.00 | 336 | 0.31 | 0.0015 | -0.0732 | 0.00 |
| 61 | -0.0511 | 0.0930 | 1.000 | 0.984 | 0.00 | 409 | 0.59 | 0.0023 | -0.0886 | 0.00 |
| 71 | -0.1172 | 0.2494 | 1.000 | 0.922 | 0.00 | 426 | 0.53 | 0.0013 | -0.0315 | 0.00 |
| 81 | -0.1323 | 0.2648 | 1.000 | 0.905 | 0.00 | 411 | 0.69 | 0.0017 | 0.0240 | 0.00 |
| 91 | -0.1992 | 0.3664 | 0.518 | 0.341 | 0.00 | 315 | 0.19 | 0.0035 | 0.0051 | 0.00 |
| 101 | -0.0371 | 0.0254 | 0.022 | 0.021 | 0.00 | 407 | 0.62 | 0.0016 | 0.0194 | 0.00 |
| 111 | -0.0225 | 0.2517 | 0.522 | 0.541 | 0.00 | 444 | 0.59 | 0.0023 | 0.0398 | 0.00 |
| 121 | -0.2101 | 0.5423 | 0.750 | 0.555 | 0.00 | 221 | 0.16 | 0.0049 | -0.0499 | 0.00 |
| 131 | -0.0973 | 0.2225 | 0.500 | 0.420 | 0.00 | 277 | 0.12 | 0.0054 | 0.0922 | 0.00 |
| 141 | -0.0300 | 0.0214 | 1.000 | 1.000 | 0.00 | 366 | 0.47 | 0.0033 | 0.0210 | 0.00 |
| 151 | 0.0522 | 0.2806 | 0.167 | 0.238 | 0.00 | 277 | 0.28 | 0.0054 | -0.1344 | 0.00 |
| 161 | 0.0369 | 0.3660 | 0.750 | 0.809 | 0.00 | 310 | 0.28 | 0.0078 | 0.0079 | 0.00 |
| 171 | -0.0115 | 0.0147 | 1.000 | 1.000 | 0.00 | 243 | 0.03 | 0.0105 | 0.2069 | 0.00 |
| 181 | -0.0985 | 0.2568 | 1.000 | 0.909 | 0.00 | 173 | 0.03 | 0.0148 | -0.0164 | 0.00 |
| 191 | -0.0587 | 0.0655 | 0.583 | 0.529 | 0.00 | 157 | 0.00 | 0.0179 | 0.1887 | 0.00 |
| 201 | -0.0144 | 0.0191 | 1.000 | 1.000 | 0.00 | 259 | 0.12 | 0.0132 | 0.0253 | 0.00 |
| 211 | -0.1026 | 0.2114 | 1.000 | 0.911 | 0.00 | 263 | 0.06 | 0.0195 | -0.0470 | 0.00 |
| 221 | -0.1171 | 0.3096 | 0.501 | 0.386 | 0.00 | 164 | 0.00 | 0.0408 | 0.1093 | 0.00 |
| 231 | 0.2833 | 0.4214 | 0.545 | 0.841 | 0.00 | 239 | 0.06 | 0.0268 | -0.0058 | 0.00 |
| 241 | -0.0572 | 0.1688 | 0.506 | 0.454 | 0.00 | 168 | 0.00 | 0.0268 | -0.1287 | 0.00 |
| 251 | -0.1163 | 0.1484 | 0.171 | 0.057 | 0.00 | 140 | 0.00 | 0.0534 | -0.0260 | 0.00 |
| 261 | 0.0893 | 0.3665 | 0.750 | 0.842 | 0.00 | 153 | 0.00 | 0.0382 | -0.0914 | 0.00 |
| 271 | -0.0026 | 0.0065 | 1.000 | 1.000 | 0.00 | 169 | 0.00 | 0.0333 | 0.0066 | 0.00 |
| 281 | 0.2403 | 0.4170 | 0.502 | 0.746 | 0.00 | 175 | 0.03 | 0.0389 | -0.0429 | 0.00 |
| 291 | -0.1277 | 0.2398 | 0.556 | 0.434 | 0.00 | 184 | 0.03 | 0.0261 | 0.0490 | 0.00 |
| 300 | -0.1003 | 0.2351 | 1.000 | 0.902 | 0.00 | 151 | 0.00 | 0.0710 | 0.0331 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0773 | 0.2324 | 0.00 | 390 | 0.46 |
| 100 | -0.0836 | 0.2654 | 0.00 | 313 | 0.24 |
| 150 | -0.0814 | 0.2445 | 0.00 | 259 | 0.14 |
| 200 | -0.0579 | 0.2165 | 0.00 | 211 | 0.04 |
| 250 | -0.0658 | 0.2276 | 0.00 | 168 | 0.01 |
| 300 | -0.0652 | 0.2369 | 0.00 | 152 | 0.01 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.004

**Untrained** (reward -0.0004): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward +0.0002): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The relevant documents to include would be information on filament extrusion issues, such as clogs, and troubleshooting steps for 3D printers. The answer should include steps to safely remove a clog in the extruder, such as using a filament cutter or a syringe to remove the clog.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.333

**Untrained** (reward -0.3095): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.6667): The essential problem in the query is the under-extrusion of the filament, which results in a messy print. The relevant documents to include are the settings in Slic3 and Marlin, as well as the filament diameter and temperature. The answer should include adjusting the extrusion multiplier and filament diameter, as well as ensuring the filament is not too hot.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.004

**Untrained** (reward -0.0008): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward -0.0008): The essential problem in the query is the presence of a white residue on the inside of the PLA print. This residue is not related to the extrusion temperature and appears to be a consistent issue regardless of the temperature used. The relevant documents would include information on the proper use of PLA filament, the importance of a clean print bed, and the potential causes of such residue. The answer should include suggestions for cleaning the print bed and ensuring a clean surface before printing.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.005

**Untrained** (reward +0.0014): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward -0.0004): The essential problem in the query is the quality of the 3D printed pieces. The user is trying to print two different pawn pieces from Thingiverse and is concerned about the quality of the prints. The user has already used Cura to convert the files to be readable for the printer, but the prints are not as expected. The user is also considering the possibility that the problem is with the configuration from Cura.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0000) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  (1) The essential problem in the query is: There is no clear stance on whether to show a login page or not. (2) In order to answer this question, there are three documents that should be considered. (3) A. This screen shot shows how the user is to be logged out with a message displayed stating that the user has been logged out and that he must re-login following a logout occurs. There is also a note that if the user does not want to login, there is an option to do so as well. B. This article mentions that most web engines have similar methods for handling ephemeral sessions, although some sit…

- **step 1, worst** (reward -0.9924) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.4865) on _Since updating to Mavericks, I can no longer select my iPhoto library (9.4.3) as source for the desktop background. In the left hand list, the iPhoto entry is present, but no folders and if I select …_
  (1) The essential problem in the query above is that after updating to Mavericks, the user cannot select their iPhoto library as a source for the desktop background, even though the library is visible in the left-hand list (Skrivbordsbilder). The default wallpaper still shows when they select the root iPhoto entry. (2) To address this issue, we should include relevant information about how to troubleshoot and resolve this problem, including possible solutions or steps to take. Additionally, we should provide guidance on how to properly configure Mavericks to recognize and display the iPhoto l…

- **step 300, worst** (reward -0.6667) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  After running disks first aid, the user got this error message: error: btn:1: invalid key order (1) oid 440198 / oxid 114577. fsroot tree is invalid. This error message indicates that there is a file system error that needs to be fixed. The error message suggests that the file system needs to be reindexed, and that this can be done using disk first aid. Therefore, the user should use disk first aid to try and fix the file system error and increase the available disk space.
