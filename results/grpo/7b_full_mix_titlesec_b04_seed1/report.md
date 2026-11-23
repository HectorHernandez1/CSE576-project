# GRPO run `7b_full_mix_titlesec_b04_seed1`

Policy Qwen/Qwen2.5-VL-7B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from 0.0533 at step 1 to 0.0467 at step 300; reward_std at the end 0.0689.
- Dev reward: -0.0156 at the first eval, best -0.0097 at step 100.
- At the end: kl 0.0061, mean completion length 281 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0533 | 0.0752 | 0.572 | 0.626 | 0.00 | 363 | 0.50 | 0.0004 | 0.0000 | 0.00 |
| 2 | -0.0199 | 0.0373 | 0.593 | 0.573 | 0.00 | 458 | 0.56 | 0.0011 | 0.0001 | 0.00 |
| 3 | -0.0289 | 0.0351 | 0.686 | 0.657 | 0.00 | 500 | 1.00 | 0.0000 | 0.0000 | 0.00 |
| 4 | 0.0000 | 0.0324 | 0.705 | 0.705 | 0.00 | 434 | 0.66 | 0.0006 | 0.0000 | 0.00 |
| 5 | -0.0740 | 0.0311 | 0.551 | 0.477 | 0.00 | 365 | 0.28 | 0.0010 | 0.0082 | 0.00 |
| 11 | -0.0276 | 0.0389 | 0.674 | 0.646 | 0.00 | 407 | 0.44 | 0.0009 | -0.0180 | 0.00 |
| 21 | 0.0067 | 0.0505 | 0.654 | 0.660 | 0.00 | 334 | 0.00 | 0.0018 | -0.0004 | 0.00 |
| 31 | -0.0110 | 0.0442 | 0.526 | 0.515 | 0.00 | 398 | 0.44 | 0.0015 | -0.0182 | 0.00 |
| 41 | -0.0340 | 0.0599 | 0.664 | 0.630 | 0.00 | 411 | 0.50 | 0.0014 | 0.0002 | 0.00 |
| 51 | -0.0514 | 0.0261 | 0.352 | 0.301 | 0.00 | 346 | 0.47 | 0.0026 | -0.0016 | 0.00 |
| 61 | 0.0316 | 0.1079 | 0.455 | 0.486 | 0.00 | 309 | 0.00 | 0.0016 | -0.0164 | 0.00 |
| 71 | -0.0120 | 0.0522 | 0.649 | 0.636 | 0.00 | 397 | 0.41 | 0.0026 | -0.0777 | 0.00 |
| 81 | -0.0225 | 0.0294 | 0.585 | 0.562 | 0.00 | 399 | 0.50 | 0.0027 | -0.0469 | 0.00 |
| 91 | -0.0087 | 0.0489 | 0.363 | 0.354 | 0.00 | 326 | 0.03 | 0.0028 | 0.0100 | 0.00 |
| 101 | -0.0304 | 0.0375 | 0.689 | 0.659 | 0.00 | 391 | 0.47 | 0.0028 | -0.0127 | 0.00 |
| 111 | -0.0134 | 0.0240 | 0.498 | 0.484 | 0.00 | 376 | 0.53 | 0.0020 | 0.0001 | 0.00 |
| 121 | 0.0194 | 0.0475 | 0.661 | 0.681 | 0.00 | 380 | 0.47 | 0.0032 | -0.0031 | 0.00 |
| 131 | -0.0145 | 0.0376 | 0.624 | 0.609 | 0.00 | 359 | 0.47 | 0.0024 | 0.0410 | 0.00 |
| 141 | -0.0204 | 0.0343 | 0.652 | 0.631 | 0.00 | 316 | 0.06 | 0.0030 | -0.0089 | 0.00 |
| 151 | -0.0089 | 0.0279 | 0.476 | 0.467 | 0.00 | 349 | 0.19 | 0.0033 | 0.0074 | 0.00 |
| 161 | -0.0267 | 0.0289 | 0.649 | 0.623 | 0.00 | 420 | 0.41 | 0.0030 | 0.0138 | 0.00 |
| 171 | -0.0001 | 0.0444 | 0.378 | 0.378 | 0.00 | 305 | 0.03 | 0.0035 | 0.0081 | 0.00 |
| 181 | 0.0261 | 0.0502 | 0.502 | 0.528 | 0.00 | 408 | 0.34 | 0.0032 | -0.0006 | 0.00 |
| 191 | 0.0607 | 0.1480 | 0.438 | 0.498 | 0.00 | 313 | 0.00 | 0.0032 | -0.0074 | 0.00 |
| 201 | -0.0001 | 0.1299 | 0.565 | 0.565 | 0.00 | 387 | 0.34 | 0.0041 | -0.0020 | 0.00 |
| 211 | 0.0467 | 0.0412 | 0.611 | 0.658 | 0.00 | 369 | 0.47 | 0.0052 | -0.1035 | 0.00 |
| 221 | 0.0017 | 0.0438 | 0.431 | 0.432 | 0.00 | 393 | 0.44 | 0.0056 | 0.0239 | 0.00 |
| 231 | -0.0576 | 0.0423 | 0.700 | 0.642 | 0.00 | 432 | 0.44 | 0.0033 | -0.0056 | 0.00 |
| 241 | 0.0194 | 0.0496 | 0.456 | 0.476 | 0.00 | 472 | 0.62 | 0.0042 | 0.0004 | 0.00 |
| 251 | -0.0471 | 0.0341 | 0.531 | 0.484 | 0.00 | 287 | 0.12 | 0.0102 | 0.0199 | 0.00 |
| 261 | 0.0043 | 0.0298 | 0.746 | 0.751 | 0.00 | 500 | 1.00 | 0.0000 | 0.0000 | 0.00 |
| 271 | -0.0382 | 0.0830 | 0.650 | 0.611 | 0.00 | 431 | 0.47 | 0.0045 | -0.0314 | 0.00 |
| 281 | 0.0296 | 0.0520 | 0.554 | 0.583 | 0.00 | 296 | 0.03 | 0.0055 | 0.0007 | 0.00 |
| 291 | -0.0392 | 0.0258 | 0.541 | 0.502 | 0.00 | 222 | 0.00 | 0.0043 | 0.0033 | 0.00 |
| 300 | 0.0467 | 0.0689 | 0.483 | 0.530 | 0.00 | 281 | 0.03 | 0.0061 | -0.0035 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0156 | 0.0569 | 0.00 | 372 | 0.34 |
| 100 | -0.0097 | 0.0573 | 0.00 | 370 | 0.36 |
| 150 | -0.0117 | 0.0540 | 0.00 | 374 | 0.36 |
| 200 | -0.0115 | 0.0549 | 0.00 | 378 | 0.36 |
| 250 | -0.0152 | 0.0575 | 0.00 | 361 | 0.34 |
| 300 | -0.0138 | 0.0547 | 0.00 | 381 | 0.38 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0862): ### Step 1: Identify the Essential Problem The essential problem described in the query is that the filament is not extruding properly during automatic printing, resulting in insufficient filament output and stringy, non-cohesive prints. However, manual extrusion at a specific temperature (220°C) works fine, indicating a potential issue with the printer's automatic extrusion mechanism or the filament itself. ### Step 2: Reason About Relevant Documents To address this issue, the following documents would be relevant: 1. **Printer Configuration and Settings**: Check the OctoPrint settings, particularly the extrusion parameters (e.g., extrusion multiplier, flow rate, temperature settings). Ensure that the settings are appropriate for the filament being used and the printer's capabilities. 2. **Printer Logs and Error Messages**: Review the OctoPrint logs for any error messages or warnings t…

**Trained** (reward -0.0884): ### Step 1: Identify the Essential Problem The essential problem described in the query is that the filament is not extruding properly during automatic printing, resulting in insufficient filament output and stringy, non-cohesive prints. However, manual extrusion at 220°C works fine, indicating a potential issue with the printer's automatic extrusion mechanism or the filament itself. ### Step 2: Reason About Relevant Documents To address this issue, the following documents would be relevant: 1. **Printer Manual**: The manual for the M3D printer would provide specific instructions on how to troubleshoot and clean the extruder. It may also contain information on the recommended temperature settings and the correct procedure for manual extrusion. 2. **OctoPrint Configuration**: The OctoPrint configuration settings could be checked to ensure that the extrusion parameters are correctly set. …

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.709

**Untrained** (reward +0.0514): ### Step 1: Identify the Essential Problem The essential problem in the query is that the extruder is under-extruding the filament, resulting in messy prints despite the correct calibration and settings. The images show that the prints are not solid and have a stringy, uneven texture, which is indicative of under-extrusion. ### Step 2: Reason About Relevant Documents To address this issue, the following documents would be relevant: 1. **Extruder Calibration**: Ensure that the extruder is properly calibrated and that the steps per unit (SPU) and other parameters are correctly set. 2. **Filament Settings**: Verify that the filament diameter and other settings in the slicer and firmware are accurate. 3. **Printing Settings**: Check the layer height, first layer height, and other printing parameters to ensure they are appropriate for the filament and nozzle size. 4. **Retraction Settings**:…

**Trained** (reward +0.0533): ### Step 1: Identify the Essential Problem The primary issue described in the query is that the extruder is under-extruding the filament, resulting in a messy print. The user has already calibrated the extruder to extrude exactly 50/100 mm, but the new extruder is still under-extruding. The user has also provided settings for Slic3 and Marlin, but the prints are still not satisfactory. ### Step 2: Reason About Relevant Documents To address this issue, we need to consider several factors that could be causing the under-extrusion: 1. **Extruder Settings**: Ensure that the extruder settings in both Slic3 and Marlin are correctly configured. 2. **Filament Diameter**: Verify that the filament diameter is accurately set in Slic3 and Marlin. 3. **Extrusion Multiplier**: Check if the extrusion multiplier is set correctly. 4. **Nozzle Temperature**: Ensure the nozzle temperature is appropriate f…

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.450

**Untrained** (reward +0.0531): The image shows a snake, specifically a rattlesnake, which is a type of pit viper. To determine what this reptile eats, we need to consider the following: 1. **Identify the snake species**: The image shows a rattlesnake, which is a venomous snake. Rattlesnakes are known to be carnivorous. 2. **Diet of rattlesnakes**: Rattlesnakes primarily feed on small mammals, such as rodents like mice, rats, and squirrels. They also occasionally eat birds, lizards, and other small reptiles. 3. **Behavior and hunting**: Rattlesnakes are ambush predators. They lie in wait for their prey and strike quickly when the prey is close enough. Given this information, the relevant documents should include information about the diet of rattlesnakes, their hunting behavior, and the types of prey they typically consume. **Answer**: The rattlesnake in the image primarily eats small mammals such as rodents, birds, a…

**Trained** (reward +0.0267): ### Step 1: Identify the Essential Problem The question asks about the diet of the reptile in the image. The key components are: - Identifying the type of reptile in the image. - Determining what the reptile typically eats. ### Step 2: Reason About the Reptile in the Image 1. **Identify the Reptile**: The image shows a snake, specifically a coiled-up rattlesnake. Rattlesnakes are pit vipers, which are part of the family Viperidae. 2. **Diet of Rattlesnakes**: Rattlesnakes are carnivorous and primarily feed on small mammals, such as rodents, rabbits, and sometimes birds. They are known to be ambush predators, waiting for prey to come close before striking. ### Step 3: Draft an Answer The reptile in the image is a rattlesnake. Rattlesnakes are carnivorous and primarily eat small mammals, such as rodents and rabbits. They are ambush predators, waiting for prey to come close before striking.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.411

**Untrained** (reward +0.1441): (1) The essential problem in the query is to determine the construction date of the museum depicted in the image. (2) To reason about what should be included in the relevant documents: - The image shows the New Museum in New York City, which is known for its modern architecture. - The text on the image mentions "NEW ART NEW MUSEUM," which suggests the museum is new or has undergone a renovation. - To find the construction date, one would need to look for official documents such as the museum's website, press releases, or historical records that detail the construction timeline. (3) Based on the image and the information provided, the New Museum was built in 2007. The building's design and the text on the image suggest it is a relatively new structure, which aligns with the construction date of 2007.

**Trained** (reward +0.1558): (1) The essential problem in the query is to determine the construction date of the museum depicted in the image. (2) To reason about what should be included in the relevant documents: - The image shows a modern building with a unique architectural design, which is the New Museum in New York City. - The New Museum is known for its contemporary architecture and is a significant cultural landmark. - To find the construction date, one would need to look for historical records, architectural plans, or official statements from the museum or the city. (3) Draft an answer: The New Museum, as shown in the image, was built in 2007. This information can be verified through official records and architectural history.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.2375) on _Who destroyed the original this fort?_
  (1) The essential problem in the query is to identify who destroyed the original fort shown in the image. (2) To reason about what should be included in the relevant documents, we need to consider the following: - The location of the fort, as seen in the image. - Historical context of the fort's construction and purpose. - Information about any major events or conflicts that occurred near the location. - Records of fortifications and modifications over time. - Information about the current state of the fort. (3) Answer: The original fort shown in the image was likely destroyed by the British …

- **step 1, worst** (reward -0.0297) on _I've read other related questions here and around other forums but none have helped me so far. I do get the rainbow screen (just a sort of RGB color selector) and some console feedback:That is the la…_
  The essential problem you're encountering is a Linux reboot loop on your Raspberry Pi, characterized by a rainbow-colored screen (most likely indicating a boot loop or an issue with boot parameters) and repeated messages from the boot process showing the system attempting to boot normally followed by the recovery screen. Here’s a step-by-step approach to troubleshoot and potentially resolve this issue: ### 1. Check Boot Logs The symptoms suggest that the kernel or the device tree programs used by the Raspberry Pi are having issues during boot (the setup seems a bit odd because you've mentione…

- **step 300, best** (reward +0.1710) on _Who designed this monastery?_
  The essential problem in the query is to determine who designed the Smolny Monastery based on the given text and image. To reason about this, we need to consider the following: 1. The image shows a large, ornate building with distinctive architectural features such as onion-shaped domes, which are characteristic of Russian Orthodox church architecture. 2. The text mentions "Smolny Convent" and "Smolny Monastery," indicating that the information provided is likely about the design and history of this specific location. Given these points, the relevant documents would likely include historical …

- **step 300, worst** (reward -0.1032) on _Who designed this palace?_
  The relevant documents required to answer the question are architectural plans and historical records of Country N. The Nymphenburg Palace, located in Munich, Bavaria, Germany, is a classic example of Baroque architecture and was commissioned by the Duke of Bavaria around 1660. The plans for the palace were designed by Dominikano Aglio and Giovanni Pietro Tanna, and the main architect in charge of constructing the palace was Johann Baptist Zimmermann.
