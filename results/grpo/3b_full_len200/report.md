# GRPO run `3b_full_len200`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.1201 at step 1 to -0.0837 at step 300; reward_std at the end 0.0805.
- Dev reward: -0.0785 at the first eval, best -0.0284 at step 300.
- At the end: kl 0.3432, mean completion length 83 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.1201 | 0.0983 | 0.723 | 0.643 | 0.00 | 432 | 0.72 | 0.0002 | -0.0185 | 0.00 |
| 2 | -0.0918 | 0.0639 | 0.688 | 0.633 | 0.00 | 407 | 0.44 | 0.0007 | -0.0305 | 0.00 |
| 3 | -0.0994 | 0.0983 | 0.665 | 0.593 | 0.00 | 331 | 0.28 | 0.0011 | -0.0057 | 0.00 |
| 4 | -0.1138 | 0.0777 | 0.565 | 0.476 | 0.00 | 327 | 0.41 | 0.0008 | -0.1133 | 0.00 |
| 5 | -0.1158 | 0.1561 | 0.678 | 0.586 | 0.00 | 301 | 0.22 | 0.0009 | -0.0857 | 0.00 |
| 11 | -0.0823 | 0.0717 | 0.702 | 0.657 | 0.00 | 415 | 0.41 | 0.0009 | 0.0055 | 0.00 |
| 21 | -0.0981 | 0.0649 | 0.584 | 0.517 | 0.00 | 374 | 0.41 | 0.0019 | 0.0294 | 0.00 |
| 31 | -0.0861 | 0.0751 | 0.546 | 0.496 | 0.00 | 398 | 0.44 | 0.0023 | -0.0345 | 0.00 |
| 41 | -0.0570 | 0.0726 | 0.752 | 0.722 | 0.00 | 353 | 0.25 | 0.0014 | -0.0046 | 0.00 |
| 51 | -0.0572 | 0.1044 | 0.639 | 0.604 | 0.00 | 314 | 0.19 | 0.0017 | -0.0583 | 0.00 |
| 61 | -0.1337 | 0.0610 | 0.748 | 0.638 | 0.00 | 317 | 0.25 | 0.0024 | -0.0014 | 0.00 |
| 71 | -0.0708 | 0.0705 | 0.721 | 0.686 | 0.00 | 407 | 0.47 | 0.0018 | 0.0288 | 0.00 |
| 81 | -0.1366 | 0.1020 | 0.773 | 0.676 | 0.00 | 426 | 0.66 | 0.0036 | -0.0081 | 0.00 |
| 91 | -0.1190 | 0.1053 | 0.656 | 0.546 | 0.00 | 219 | 0.03 | 0.0055 | 0.0164 | 0.00 |
| 101 | -0.0391 | 0.0560 | 0.341 | 0.335 | 0.00 | 384 | 0.50 | 0.0037 | 0.0463 | 0.00 |
| 111 | -0.1265 | 0.0525 | 0.672 | 0.587 | 0.00 | 444 | 0.62 | 0.0038 | 0.0623 | 0.00 |
| 121 | -0.0175 | 0.1825 | 0.566 | 0.560 | 0.00 | 209 | 0.03 | 0.0110 | 0.0320 | 0.00 |
| 131 | -0.0376 | 0.0448 | 0.441 | 0.429 | 0.00 | 351 | 0.22 | 0.0062 | -0.0367 | 0.00 |
| 141 | -0.0547 | 0.0334 | 0.712 | 0.690 | 0.00 | 387 | 0.53 | 0.0096 | -0.0689 | 0.00 |
| 151 | -0.0916 | 0.0279 | 0.500 | 0.434 | 0.00 | 345 | 0.22 | 0.0124 | 0.0080 | 0.00 |
| 161 | -0.0935 | 0.0528 | 0.695 | 0.628 | 0.00 | 349 | 0.34 | 0.0092 | 0.1074 | 0.00 |
| 171 | -0.0898 | 0.0493 | 0.731 | 0.655 | 0.00 | 273 | 0.00 | 0.0153 | -0.0394 | 0.00 |
| 181 | -0.0360 | 0.0311 | 0.715 | 0.689 | 0.00 | 223 | 0.06 | 0.0209 | 0.0723 | 0.00 |
| 191 | -0.0528 | 0.0605 | 0.624 | 0.578 | 0.00 | 205 | 0.03 | 0.0171 | 0.0575 | 0.00 |
| 201 | -0.0410 | 0.0497 | 0.741 | 0.716 | 0.00 | 272 | 0.12 | 0.0127 | 0.0179 | 0.00 |
| 211 | -0.0660 | 0.0488 | 0.706 | 0.650 | 0.00 | 231 | 0.03 | 0.0189 | -0.0754 | 0.00 |
| 221 | -0.1175 | 0.1279 | 0.578 | 0.466 | 0.00 | 155 | 0.00 | 0.0386 | 0.1545 | 0.00 |
| 231 | -0.0287 | 0.0393 | 0.673 | 0.648 | 0.00 | 145 | 0.00 | 0.0386 | 0.0033 | 0.00 |
| 241 | -0.0588 | 0.0572 | 0.509 | 0.451 | 0.00 | 86 | 0.00 | 0.0420 | -0.0192 | 0.00 |
| 251 | -0.0664 | 0.0449 | 0.519 | 0.454 | 0.00 | 121 | 0.00 | 0.2192 | -0.0124 | 0.00 |
| 261 | -0.0780 | 0.1015 | 0.733 | 0.656 | 0.00 | 118 | 0.00 | 0.0518 | 0.0063 | 0.00 |
| 271 | -0.0754 | 0.0719 | 0.807 | 0.733 | 0.00 | 95 | 0.00 | 0.0591 | 0.1329 | 0.00 |
| 281 | 0.0296 | 0.0728 | 0.565 | 0.595 | 0.00 | 119 | 0.00 | 0.0718 | 0.1448 | 0.00 |
| 291 | -0.0337 | 0.0794 | 0.589 | 0.555 | 0.00 | 99 | 0.00 | 0.0865 | 0.1739 | 0.00 |
| 300 | -0.0837 | 0.0805 | 0.660 | 0.576 | 0.00 | 83 | 0.00 | 0.3432 | 0.0890 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0785 | 0.0672 | 0.00 | 343 | 0.33 |
| 100 | -0.0706 | 0.0673 | 0.00 | 297 | 0.18 |
| 150 | -0.0631 | 0.0572 | 0.00 | 304 | 0.16 |
| 200 | -0.0519 | 0.0615 | 0.00 | 208 | 0.03 |
| 250 | -0.0410 | 0.0639 | 0.00 | 149 | 0.02 |
| 300 | -0.0284 | 0.0604 | 0.00 | 104 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0396): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0418): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The user is thinking that there may be a clog in the extruder. The relevant documents to include are the information about the filament extrusion issue and the manual control of the printer. The answer should be that the user should try to manually remove the clog in the extruder, but it is important to be careful not to damage the printer.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.710

**Untrained** (reward -0.0495): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0477): The problem seems to be related to the extrusion of the filament. The extruder is calibrated to extrude exactly 50/100 mm, but when printing, the extrusion is a mess. The filament diameter is 2.94, and the extrusion multiplier is 1. The layer height is 0.16, and the first layer height is also 0.16. The filament is being extruded at 184°C. The steps per unit is 1450, and the default acceleration is 3000. The extruder is not under extruded, but the extrusion is not smooth. The problem might be related to the filament diameter or the extrusion multiplier.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.415

**Untrained** (reward -0.1499): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward -0.0763): The essential problem in the query is the presence of a white residue on the inside of the PLA print. This residue is not related to the extrusion temperature and seems to be a hit and miss issue. To avoid this problem, you can try adjusting the temperature settings, such as the build plate temperature, to ensure that the print bed is at the correct temperature. Additionally, you can try using a different slicing software or adjusting the slicing settings to see if that helps.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.427

**Untrained** (reward +0.0345): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward +0.0708): The essential problem in the query is that the 3D printed pieces are not as expected. The user is using Cura to convert the files to be readable for the printer, but the pieces are not looking as expected. The user is thinking that the problem is with the configuration from Cura, but it could also be a problem with the printer itself.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0143) on _Getting issue in the order to publish sites, all conflicts have to be resolved but the arrows are not working in SXA Site Manager. I select site and click move up or down and it appears to process bu…_
  ### Problem Identification The primary issue in the query is that after selecting a site in Sitecore Experience Accelerator (SXA), clicking "Move Up" or "Move Down" does not result in the expected change in the site order. Although the process appears to be executed successfully without errors, the screen does not reflect the intended changes. ### Steps to Analyze and Resolve 1. **Check for Conflicts**: The conflict message indicates that `/sitecore/website` is hidden by `/` from `New site` in the `environment`. This could be causing the issue. 2. **Reorder Conflicts**: Ensure there are no hi…

- **step 1, worst** (reward -0.3964) on _Currently I am designing a security product for which the session timer is 15 mins after you will be logged out. Should I a) Show the user a small modal which says they have been logged out b) Show t…_
  Understood. Please feel free to elaborate on your understanding and needs, and I'll assist you accordingly.

- **step 300, best** (reward +0.0941) on _In PPO with clipped surrogate objective (see the paper here), we have the following objective:The shape of the function is shown in the image below, and depends on whether the advantage is positive o…_
  The cut-off point to 1+epsilon is critical. We don't change anything under the threshold. If there is performance difference between the two policies, while r_t(θ) < 1-epsilon, we want the new policy not to influence the old policy that precedence. The lock is very strong that there is performance difference between the two policies. It means the environment is changing the policy. On the other hand, if r_t(θ) > 1+epsilon, it is ESSENTIAL that there is not performance difference between the parameters under r_t(θ). If this not true, the problem is that the clipping is too strong. The cut-off …

- **step 300, worst** (reward -0.2151) on _I have a 250G disk on my Mac with around 100G in use. But the system reports only around 20G of free space. I'm using macOS 10.13.2. I have the problem at least since the upgrade to High Sierra, but …_
  The error message "invalid key order (1) oid 440198 / oxid 114577" indicates a file system error on the disk. To resolve the issue, you may need to reinstall macOS.
