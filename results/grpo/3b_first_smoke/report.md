# GRPO run `3b_first_smoke`

Policy Qwen/Qwen2.5-VL-3B-Instruct with LoRA r=16 on the language layers; reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0719 at step 1 to -0.3191 at step 3; reward_std at the end 0.0113.
- At the end: kl 0.0000, mean completion length 64 tokens, clipped ratio 1.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0719 | 0.0105 | 0.701 | 0.629 | 0.00 | 62 | 0.75 | 0.0000 | -0.0970 | 0.00 |
| 2 | -0.0348 | 0.0711 | 0.710 | 0.675 | 0.00 | 58 | 0.75 | 0.0008 | -0.0041 | 0.00 |
| 3 | -0.3191 | 0.0113 | 0.768 | 0.449 | 0.00 | 64 | 1.00 | 0.0000 | 0.0000 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.395

**Untrained** (reward -0.0277): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0240): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.731

**Untrained** (reward -0.0766): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0187): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but it is not when printing. The filament diameter is 2.94, and the extruder temperature is 184°C. The extrusion multiplier is 1, and the fill density is 15%. The steps per unit is 1450, and the default acceleration is 3000. The extruder is a 0.4 mm nozzle.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.434

**Untrained** (reward -0.1542): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as expected. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and appears to be hit and miss, not strongly related to extrusion temperature. To address this issue, the following steps can be taken: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and free from contaminants. Sometimes, impurities or moisture in the filament can cause such issues. 2. **Extrusion Temperature**: Although the temperatures used (215°C and 225°C) did not resolve the issue, it's worth checking if there are any specific temperature ranges that work best for your printer and filament. Some filaments may require slightly different temperatures to achieve optimal results. 3. **Extruder and Nozzle**: Ensure that the extruder an…

**Trained** (reward -0.1456): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as expected. This issue seems to occur regardless of the extrusion temperature used (215°C and 225°C) and is not strongly related to the extrusion temperature. The problem is also not consistently reproducible, as an earlier similar print at 220°C was not as bad but still had some issues. To address this problem, the following steps can be taken: 1. **Check the Filament Quality**: Ensure that the PLA filament used is of high quality and free from contaminants. Sometimes, the filament can contain small particles or impurities that can cause such issues. 2. **Inspect the Print Bed**: Verify that the print bed is clean and free from any debris or residue. A dirty or contaminated print bed can cause the filament to stick to the bed, leading to the white substance inside …

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward -0.0625) on _I've just tried to make some small labels with embossed lettering. Base is 1.5 mm, with letters and a perimeter protruding by another 1 mm. After printing, I realised that Cura is not giving me a top…_
  The essential problem in the query is that, after 4 Cura layers of the inner perimeter of the 1 mm high wall, Curá does not end하였습니다 I do not get the top layer. Eiter the layer gives an overlapping with the previous one.

- **step 1, worst** (reward -0.0828) on _I've just tried to make some small labels with embossed lettering. Base is 1.5 mm, with letters and a perimeter protruding by another 1 mm. After printing, I realised that Cura is not giving me a top…_
  ### Step 1: Identify the Essential Problem The essential problem in the query is that the slicing settings in Cura are not resulting in a top layer with the intended lettering details. Here’s what the issue looks like in the image: - **Issue with Top Layer**: The topmost layer has an insufficient amount

- **step 3, best** (reward -0.3055) on _I found a nice model for a ship from the game "Eve". It doesn't have a flat bottom, so it needs support material. But Slic3r generates several dozen tiny support pillars, and one by one they break lo…_
  (1) The essential problem in the query is the generation of tiny support pillars that break loose from the build plate during the printing process of a complex model, potentially leading to the entire model separating from the printed base. (2) To address this issue, the following relevant documents should be included: - Fused

- **step 3, worst** (reward -0.3329) on _I found a nice model for a ship from the game "Eve". It doesn't have a flat bottom, so it needs support material. But Slic3r generates several dozen tiny support pillars, and one by one they break lo…_
  ### Problem Identification #### Text Information: - The user encountered issues where coconut support material broke loose simply by turning, and eventually the model broke free, appearing as a pile of broken pieces. - The model is a ship from the game "EVE". - PLA filament was used for 3D printing. - The
