# GRPO run `3b_full_mix_titlesec_b04_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0166 at step 1 to 0.0205 at step 300; reward_std at the end 0.0346.
- Dev reward: -0.0135 at the first eval, best -0.0018 at step 250.
- At the end: kl 0.0591, mean completion length 101 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0166 | 0.0440 | 0.572 | 0.556 | 0.00 | 224 | 0.16 | 0.0004 | -0.0064 | 0.00 |
| 2 | -0.0410 | 0.0374 | 0.593 | 0.551 | 0.00 | 337 | 0.31 | 0.0009 | -0.0595 | 0.00 |
| 3 | -0.0221 | 0.0297 | 0.686 | 0.663 | 0.00 | 439 | 0.75 | 0.0005 | 0.1665 | 0.00 |
| 4 | -0.0064 | 0.0244 | 0.705 | 0.699 | 0.00 | 247 | 0.16 | 0.0010 | -0.0262 | 0.00 |
| 5 | -0.0490 | 0.0418 | 0.551 | 0.502 | 0.00 | 169 | 0.03 | 0.0008 | 0.1918 | 0.00 |
| 11 | -0.0247 | 0.0334 | 0.674 | 0.649 | 0.00 | 257 | 0.22 | 0.0023 | -0.1181 | 0.00 |
| 21 | -0.0191 | 0.0424 | 0.654 | 0.634 | 0.00 | 171 | 0.03 | 0.0030 | -0.0970 | 0.00 |
| 31 | -0.0095 | 0.0351 | 0.526 | 0.516 | 0.00 | 296 | 0.31 | 0.0021 | -0.0795 | 0.00 |
| 41 | -0.0279 | 0.0286 | 0.664 | 0.636 | 0.00 | 231 | 0.12 | 0.0018 | -0.1083 | 0.00 |
| 51 | -0.0225 | 0.0294 | 0.352 | 0.329 | 0.00 | 213 | 0.25 | 0.0028 | 0.0138 | 0.00 |
| 61 | -0.0181 | 0.0579 | 0.455 | 0.437 | 0.00 | 149 | 0.00 | 0.0040 | 0.0248 | 0.00 |
| 71 | -0.0243 | 0.0420 | 0.649 | 0.624 | 0.00 | 240 | 0.03 | 0.0041 | -0.0879 | 0.00 |
| 81 | -0.0175 | 0.0260 | 0.585 | 0.567 | 0.00 | 201 | 0.12 | 0.0064 | 0.0226 | 0.00 |
| 91 | -0.0080 | 0.0639 | 0.363 | 0.355 | 0.00 | 131 | 0.03 | 0.0103 | 0.0145 | 0.00 |
| 101 | -0.0357 | 0.0345 | 0.689 | 0.653 | 0.00 | 211 | 0.25 | 0.0093 | 0.0121 | 0.00 |
| 111 | -0.0133 | 0.0289 | 0.498 | 0.484 | 0.00 | 268 | 0.41 | 0.0189 | -0.0521 | 0.00 |
| 121 | 0.0227 | 0.0726 | 0.661 | 0.684 | 0.00 | 172 | 0.09 | 0.0072 | -0.0129 | 0.00 |
| 131 | -0.0195 | 0.0301 | 0.624 | 0.604 | 0.00 | 109 | 0.03 | 0.0169 | 0.0629 | 0.00 |
| 141 | -0.0089 | 0.0240 | 0.652 | 0.643 | 0.00 | 82 | 0.03 | 0.0210 | 0.3543 | 0.00 |
| 151 | 0.0141 | 0.0372 | 0.476 | 0.490 | 0.00 | 93 | 0.03 | 0.0221 | 0.0064 | 0.00 |
| 161 | -0.0091 | 0.0340 | 0.649 | 0.640 | 0.00 | 173 | 0.12 | 0.0248 | -0.0054 | 0.00 |
| 171 | -0.0166 | 0.0298 | 0.378 | 0.362 | 0.00 | 71 | 0.00 | 0.0340 | -0.0210 | 0.00 |
| 181 | 0.0204 | 0.0655 | 0.502 | 0.522 | 0.00 | 189 | 0.06 | 0.0154 | 0.0184 | 0.00 |
| 191 | 0.0356 | 0.1057 | 0.438 | 0.473 | 0.00 | 74 | 0.00 | 0.0551 | -0.3794 | 0.00 |
| 201 | -0.0278 | 0.0536 | 0.565 | 0.537 | 0.00 | 67 | 0.00 | 0.0462 | 0.0907 | 0.00 |
| 211 | 0.0296 | 0.0723 | 0.611 | 0.641 | 0.00 | 125 | 0.06 | 0.0352 | -0.0207 | 0.00 |
| 221 | 0.0017 | 0.0414 | 0.431 | 0.432 | 0.00 | 281 | 0.34 | 0.0508 | 0.3877 | 0.00 |
| 231 | -0.0396 | 0.0226 | 0.700 | 0.660 | 0.00 | 226 | 0.12 | 0.0637 | 0.0215 | 0.00 |
| 241 | 0.0261 | 0.0538 | 0.456 | 0.482 | 0.00 | 86 | 0.03 | 0.0512 | -0.1790 | 0.00 |
| 251 | -0.0175 | 0.0227 | 0.531 | 0.514 | 0.00 | 50 | 0.00 | 0.0525 | -0.3148 | 0.00 |
| 261 | -0.0102 | 0.0295 | 0.746 | 0.736 | 0.00 | 124 | 0.12 | 0.0377 | 0.0874 | 0.00 |
| 271 | -0.0149 | 0.0517 | 0.650 | 0.635 | 0.00 | 62 | 0.00 | 0.0579 | 0.0019 | 0.00 |
| 281 | 0.0055 | 0.0403 | 0.554 | 0.559 | 0.00 | 89 | 0.03 | 0.0531 | 0.1063 | 0.00 |
| 291 | -0.0216 | 0.0311 | 0.541 | 0.519 | 0.00 | 48 | 0.00 | 0.0682 | 0.1733 | 0.00 |
| 300 | 0.0205 | 0.0346 | 0.483 | 0.504 | 0.00 | 101 | 0.00 | 0.0591 | 0.0374 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0135 | 0.0459 | 0.00 | 199 | 0.12 |
| 100 | -0.0133 | 0.0394 | 0.00 | 143 | 0.09 |
| 150 | -0.0079 | 0.0428 | 0.00 | 125 | 0.06 |
| 200 | -0.0046 | 0.0443 | 0.00 | 120 | 0.06 |
| 250 | -0.0018 | 0.0415 | 0.00 | 80 | 0.03 |
| 300 | -0.0040 | 0.0459 | 0.00 | 137 | 0.07 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0343): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward +0.0045): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.709

**Untrained** (reward +0.0275): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0084): The essential problem in the query is that the extrusion is not consistent and the print is not smooth.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.450

**Untrained** (reward +0.0083): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or not. Therefore, the query is not clear and does not have a specific image to work with. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We can look for documents that discuss the diet of snakes, their prey, and the types of animals they eat. We can also look for documents that discuss the behavior of snakes and their hunting techniques. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of other animals. They eat a variety of prey, including small mammals, birds, fish, and insects. Some snakes are also known to eat other snakes. The specific diet of a snake can vary depending on the s…

**Trained** (reward -0.0229): (1) The essential problem in the query is identifying what the reptile in the image eats.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.411

**Untrained** (reward +0.1341): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.1256): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was built in 1987.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0849) on _Who destroyed the original this fort?_
  The image shows two brick buildings set within a lush green public park. To its left is a brick building, and to its right is a white building surrounded by greens of a relatively small part of the green space. In the background, the Toronto skyline frames a modern Toronto scene.

- **step 1, worst** (reward -0.1189) on _Who destroyed the original this fort?_
  The query is asking for information regarding who destroyed the original fort. However, the current image does not provide enough context to answer this question directly. NDIC портал is an organization responsible for managing safety, health, and environmental aspects during civil engineering projects, which is not relevant to the query. See here: https://nric買うasup.com/uploads/exported_cases/Documents/NADIOaporan%20-%20North%20Dell%20International%20Oil%20Corps.pdf You can download the PDF file of the pertinent document to answer the question.

- **step 300, best** (reward +0.2010) on _In which city is this hotel located?_
  Answer: Warsaw

- **step 300, worst** (reward -0.0538) on _What kind of medical usage has this plant?_
  The plant in the picture is Buddleia davidii, commonly known as butterfly bush. It belongs to the genus Buddleia and usually grows 1 to 2 m tall with wide branching and large, hanging, marked yellow flower clusters. The specific flower color may vary as the plant comes in different colors, such as blue or purple. The flower clusters may have a rather strong fragrance, much like chocolate. The shape of the flowers is similar to buttons and they contain many small, lightpurple to yellow seeds. It is a deciduous shrub found in temperate climates. Its spread tends to be skin irritant and reduces …
