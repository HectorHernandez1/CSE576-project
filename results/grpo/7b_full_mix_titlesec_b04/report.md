# GRPO run `7b_full_mix_titlesec_b04`

Policy Qwen/Qwen2.5-VL-7B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0163 at step 1 to -0.0108 at step 300; reward_std at the end 0.0435.
- Dev reward: -0.0145 at the first eval, best -0.0122 at step 250.
- At the end: kl 0.0072, mean completion length 280 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0163 | 0.0289 | 0.523 | 0.506 | 0.00 | 308 | 0.00 | 0.0003 | 0.0917 | 0.00 |
| 2 | 0.0098 | 0.0589 | 0.607 | 0.617 | 0.00 | 403 | 0.28 | 0.0011 | 0.0000 | 0.00 |
| 3 | -0.0381 | 0.0703 | 0.473 | 0.435 | 0.00 | 379 | 0.47 | 0.0007 | 0.0001 | 0.00 |
| 4 | 0.0571 | 0.0978 | 0.528 | 0.585 | 0.00 | 293 | 0.00 | 0.0008 | -0.0089 | 0.00 |
| 5 | -0.0088 | 0.0435 | 0.612 | 0.603 | 0.00 | 323 | 0.25 | 0.0010 | 0.0000 | 0.00 |
| 11 | -0.0172 | 0.0260 | 0.563 | 0.546 | 0.00 | 409 | 0.50 | 0.0013 | -0.0003 | 0.00 |
| 21 | -0.0353 | 0.0238 | 0.331 | 0.295 | 0.00 | 322 | 0.03 | 0.0015 | -0.0410 | 0.00 |
| 31 | -0.0542 | 0.0218 | 0.539 | 0.485 | 0.00 | 268 | 0.00 | 0.0019 | -0.0679 | 0.00 |
| 41 | -0.0451 | 0.0356 | 0.627 | 0.582 | 0.00 | 339 | 0.06 | 0.0013 | -0.0102 | 0.00 |
| 51 | -0.0413 | 0.0712 | 0.669 | 0.628 | 0.00 | 413 | 0.38 | 0.0013 | 0.0118 | 0.00 |
| 61 | -0.0081 | 0.0354 | 0.328 | 0.320 | 0.00 | 354 | 0.28 | 0.0015 | 0.0048 | 0.00 |
| 71 | -0.0292 | 0.0314 | 0.631 | 0.602 | 0.00 | 499 | 0.97 | 0.0001 | 0.0001 | 0.00 |
| 81 | 0.0009 | 0.0453 | 0.435 | 0.436 | 0.00 | 312 | 0.00 | 0.0019 | 0.0226 | 0.00 |
| 91 | 0.0013 | 0.0414 | 0.660 | 0.661 | 0.00 | 298 | 0.12 | 0.0026 | -0.0039 | 0.00 |
| 101 | -0.0265 | 0.0513 | 0.473 | 0.446 | 0.00 | 312 | 0.06 | 0.0063 | 0.0406 | 0.00 |
| 111 | 0.0248 | 0.0749 | 0.404 | 0.429 | 0.00 | 301 | 0.00 | 0.0021 | -0.0025 | 0.00 |
| 121 | -0.0111 | 0.0275 | 0.619 | 0.608 | 0.00 | 436 | 0.53 | 0.0029 | -0.0073 | 0.00 |
| 131 | 0.0213 | 0.0650 | 0.580 | 0.601 | 0.00 | 358 | 0.06 | 0.0023 | -0.0322 | 0.00 |
| 141 | -0.0477 | 0.0415 | 0.583 | 0.535 | 0.00 | 427 | 0.47 | 0.0018 | 0.0298 | 0.00 |
| 151 | -0.0210 | 0.0448 | 0.614 | 0.593 | 0.00 | 335 | 0.50 | 0.0031 | -0.1506 | 0.00 |
| 161 | -0.0597 | 0.0331 | 0.537 | 0.478 | 0.00 | 393 | 0.50 | 0.0034 | 0.0097 | 0.00 |
| 171 | -0.0112 | 0.0605 | 0.508 | 0.497 | 0.00 | 284 | 0.00 | 0.0032 | 0.1489 | 0.00 |
| 181 | 0.0139 | 0.0543 | 0.388 | 0.402 | 0.00 | 365 | 0.09 | 0.0037 | -0.0044 | 0.00 |
| 191 | -0.0095 | 0.0510 | 0.533 | 0.523 | 0.00 | 451 | 0.53 | 0.0025 | 0.0033 | 0.00 |
| 201 | -0.0440 | 0.0262 | 0.601 | 0.557 | 0.00 | 500 | 1.00 | 0.0000 | 0.0000 | 0.00 |
| 211 | -0.0422 | 0.0354 | 0.565 | 0.523 | 0.00 | 424 | 0.50 | 0.0027 | 0.0038 | 0.00 |
| 221 | -0.0230 | 0.0337 | 0.431 | 0.408 | 0.00 | 419 | 0.56 | 0.0062 | 0.0003 | 0.00 |
| 231 | 0.0169 | 0.0341 | 0.339 | 0.356 | 0.00 | 402 | 0.50 | 0.0052 | -0.0212 | 0.00 |
| 241 | -0.0385 | 0.0241 | 0.393 | 0.355 | 0.00 | 500 | 0.97 | 0.0001 | 0.0005 | 0.00 |
| 251 | -0.0293 | 0.0336 | 0.500 | 0.471 | 0.00 | 314 | 0.03 | 0.0045 | -0.0642 | 0.00 |
| 261 | 0.0177 | 0.0489 | 0.585 | 0.603 | 0.00 | 500 | 0.97 | 0.0002 | 0.0001 | 0.00 |
| 271 | 0.0181 | 0.0235 | 0.675 | 0.693 | 0.00 | 487 | 0.91 | 0.0004 | 0.0001 | 0.00 |
| 281 | -0.0212 | 0.0272 | 0.468 | 0.446 | 0.00 | 384 | 0.47 | 0.0039 | -0.0159 | 0.00 |
| 291 | -0.0098 | 0.0406 | 0.571 | 0.561 | 0.00 | 339 | 0.03 | 0.0035 | 0.0099 | 0.00 |
| 300 | -0.0108 | 0.0435 | 0.392 | 0.381 | 0.00 | 280 | 0.03 | 0.0072 | 0.0009 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0145 | 0.0541 | 0.00 | 378 | 0.36 |
| 100 | -0.0140 | 0.0576 | 0.00 | 375 | 0.35 |
| 150 | -0.0131 | 0.0575 | 0.00 | 378 | 0.37 |
| 200 | -0.0171 | 0.0566 | 0.00 | 384 | 0.39 |
| 250 | -0.0122 | 0.0549 | 0.00 | 379 | 0.36 |
| 300 | -0.0151 | 0.0570 | 0.00 | 373 | 0.35 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0862): ### Step 1: Identify the Essential Problem The essential problem described in the query is that the filament is not extruding properly during automatic printing, resulting in insufficient filament output and stringy, non-cohesive prints. However, manual extrusion at a specific temperature (220°C) works fine, indicating a potential issue with the printer's automatic extrusion mechanism or the filament itself. ### Step 2: Reason About Relevant Documents To address this issue, the following documents would be relevant: 1. **Printer Configuration and Settings**: Check the OctoPrint settings, particularly the extrusion parameters (e.g., extrusion multiplier, flow rate, temperature settings). Ensure that the settings are appropriate for the filament being used and the printer's capabilities. 2. **Printer Logs and Error Messages**: Review the OctoPrint logs for any error messages or warnings t…

**Trained** (reward -0.0720): ### Step 1: Identify the Essential Problem The essential problem in the query is that the filament is not extruding properly during automatic printing, despite the motor functions working fine. The filament comes out in stringy and non-cohesive strands, and the raft is not printing correctly, indicating insufficient filament extrusion. However, manual extrusion at a specific temperature (220°C) works fine, suggesting a potential issue with the extruder or filament feed. ### Step 2: Reason About Relevant Documents To address this issue, the following documents would be relevant: 1. **Extruder Maintenance Guide**: This would provide instructions on how to clean and maintain the extruder, including steps for removing a clog. 2. **Filament Specifications**: Understanding the filament type and its recommended settings (e.g., temperature, speed) can help identify if the issue is with the fila…

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.709

**Untrained** (reward +0.0514): ### Step 1: Identify the Essential Problem The essential problem in the query is that the extruder is under-extruding the filament, resulting in messy prints despite the correct calibration and settings. The images show that the prints are not solid and have a stringy, uneven texture, which is indicative of under-extrusion. ### Step 2: Reason About Relevant Documents To address this issue, the following documents would be relevant: 1. **Extruder Calibration**: Ensure that the extruder is properly calibrated and that the steps per unit (SPU) and other parameters are correctly set. 2. **Filament Settings**: Verify that the filament diameter and other settings in the slicer and firmware are accurate. 3. **Printing Settings**: Check the layer height, first layer height, and other printing parameters to ensure they are appropriate for the filament and nozzle size. 4. **Retraction Settings**:…

**Trained** (reward +0.0647): ### Essential Problem Identification The user is experiencing severe under-extrusion in their 3D prints, despite having calibrated the extruder to extrude exactly 50/100 mm. The issue persists even after replacing the extruder. The prints are messy, with poor adhesion and inconsistent layer bonding. The settings in Slic3 and Marlin appear to be correctly configured, but the prints are still not satisfactory. ### Reasoning 1. **Calibration**: The extruder has been calibrated to extrude 50/100 mm, which suggests that the extrusion volume is correct. However, the prints are under-extruded, indicating a potential issue with the extrusion rate or the amount of filament being fed into the nozzle. 2. **Settings Review**: - **Layer Height (0.16 mm)**: This is a reasonable value for most filaments, but it could be adjusted if the prints are too thin or too thick. - **First Layer Height (0.16 mm)…

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.450

**Untrained** (reward +0.0531): The image shows a snake, specifically a rattlesnake, which is a type of pit viper. To determine what this reptile eats, we need to consider the following: 1. **Identify the snake species**: The image shows a rattlesnake, which is a venomous snake. Rattlesnakes are known to be carnivorous. 2. **Diet of rattlesnakes**: Rattlesnakes primarily feed on small mammals, such as rodents like mice, rats, and squirrels. They also occasionally eat birds, lizards, and other small reptiles. 3. **Behavior and hunting**: Rattlesnakes are ambush predators. They lie in wait for their prey and strike quickly when the prey is close enough. Given this information, the relevant documents should include information about the diet of rattlesnakes, their hunting behavior, and the types of prey they typically consume. **Answer**: The rattlesnake in the image primarily eats small mammals such as rodents, birds, a…

**Trained** (reward +0.0383): The image shows a snake, specifically a rattlesnake, which is a type of pit viper. To determine what this reptile eats, we need to consider the following: 1. **Identify the snake's diet**: Rattlesnakes are carnivorous and primarily feed on small mammals, such as rodents, rabbits, and squirrels. They also occasionally eat birds, lizards, and amphibians. 2. **Analyze the environment**: The image shows the snake in a natural environment with vegetation and dirt, which is consistent with its habitat where it would find its prey. 3. **Consider the snake's hunting behavior**: Rattlesnakes are ambush predators, meaning they wait in a concealed spot and strike quickly when prey approaches. Given these points, the relevant documents would include information on the diet of rattlesnakes, their hunting behavior, and the types of prey they typically consume in their natural habitats. **Answer**: Th…

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.411

**Untrained** (reward +0.1441): (1) The essential problem in the query is to determine the construction date of the museum depicted in the image. (2) To reason about what should be included in the relevant documents: - The image shows the New Museum in New York City, which is known for its modern architecture. - The text on the image mentions "NEW ART NEW MUSEUM," which suggests the museum is new or has undergone a renovation. - To find the construction date, one would need to look for official documents such as the museum's website, press releases, or historical records that detail the construction timeline. (3) Based on the image and the information provided, the New Museum was built in 2007. The building's design and the text on the image suggest it is a relatively new structure, which aligns with the construction date of 2007.

**Trained** (reward +0.1381): (1) The essential problem in the query is to determine the construction date of the museum shown in the image. (2) To reason about what should be included in the relevant documents: - The image shows a modern building with a unique architectural design, which is the New Museum in New York City. - The New Museum is known for its contemporary architecture and is a significant cultural landmark. - To find the construction date, one would need to look for historical records, architectural plans, or official statements from the museum or the city. (3) Based on the information available, the New Museum was built in 2007. The building's design, which is a notable work by the architect Thomas Heatherwick, was completed in 2007.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0324) on _What does this bird eat?_
  ### Step 1: Identify the Essential Problem The question asks, "What does this bird eat?" The image shows a woodpecker, which is the focus of the query. The task is to determine what woodpeckers typically eat. ### Step 2: Reason About What Should be Included in the Relevant Documents To answer this question, we need to consider the following: - **Diet of Birds**: Because woodpeckers are birds, it's important to know the common dietary habits of birds in general. - **Woodpeckers' Specific Diet**: Although all birds might have a similar diet, there are specific details about woodpeckers. - **Det…

- **step 1, worst** (reward -0.0675) on _Do the leaflets of this plant differ or are they the same as trifolium dubium?_
  (1) The essential problem in the query is asking whether the leaflets of the plant in the image differ from or are the same as those of Trifolium dubium. The image shows a plant with clover-like leaves and yellow flowers, while Trifolium dubium is also known as yellow clover. (2) To reason about the question, the relevant documents should include botanical identification guidelines that describe the characteristics of Trifolium dubium and other clover species. It's important to compare the leaf structure (pinnately compound leaves with leaflets), flower color, and overall plant morphology. Th…

- **step 300, best** (reward +0.2350) on _Which forces conquered this castle and when?_
  The relevant information about which forces conquered Navahrudak Castle and when can be determined by analyzing the historical context of the image. Here's a step-by-step thought process: 1. **Contextualize the Image**: The image depicts ruins of a medieval castle with surrounding greenery, indicating it's an historical structure. 2. **Identify Key Details**: The architecture and preservation of the castle suggest it's a medieval castle, likely from the Middle Ages. The presence of a visitor highlights its public interest and historical significance. 3. **Research Navahrudak Castle**: - Navah…

- **step 300, worst** (reward -0.0586) on _I am creating a 3D printed part which will act as an attachment between a plate (actually a strain gauge) with two M2.5 bolts and a 2kg load with a single M4 bolt. I wouldn't be happy with tapping a …_
  The essential problem identified in the query and the text/image is as follows: 1. The user wants to create a 3D printed part that will act as an attachment, combining a strain gauge with a load. Specifically: - The strain gauge will be connected to a 2kg load using an M4 bolt. - For the M2.5 nuts to be installed in an embedded manner, the user intends to print the part, pause the printing, insert the nuts, and then resume the printing. - The user wonders if including washers is worth it, considering it complicates the process and requires additional steps to ensure the washers stay in place …
