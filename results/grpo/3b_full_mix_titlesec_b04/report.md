# GRPO run `3b_full_mix_titlesec_b04`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0019 at step 1 to -0.0067 at step 300; reward_std at the end 0.0435.
- Dev reward: -0.0141 at the first eval, best -0.0026 at step 300.
- At the end: kl 0.0540, mean completion length 62 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0019 | 0.0417 | 0.523 | 0.521 | 0.00 | 124 | 0.00 | 0.0002 | -0.0191 | 0.00 |
| 2 | 0.0094 | 0.0775 | 0.607 | 0.617 | 0.00 | 204 | 0.12 | 0.0008 | 0.0499 | 0.00 |
| 3 | -0.0441 | 0.0714 | 0.473 | 0.428 | 0.00 | 203 | 0.19 | 0.0008 | -0.0370 | 0.00 |
| 4 | -0.0194 | 0.0455 | 0.528 | 0.508 | 0.00 | 120 | 0.00 | 0.0014 | -0.1283 | 0.00 |
| 5 | -0.0126 | 0.0280 | 0.612 | 0.599 | 0.00 | 182 | 0.12 | 0.0023 | -0.0771 | 0.00 |
| 11 | -0.0127 | 0.0242 | 0.563 | 0.550 | 0.00 | 294 | 0.50 | 0.0065 | -0.0334 | 0.00 |
| 21 | -0.0149 | 0.0190 | 0.331 | 0.316 | 0.00 | 177 | 0.00 | 0.0040 | -0.0005 | 0.00 |
| 31 | -0.0159 | 0.0209 | 0.539 | 0.523 | 0.00 | 80 | 0.00 | 0.0163 | 0.0140 | 0.00 |
| 41 | -0.0242 | 0.0330 | 0.627 | 0.603 | 0.00 | 78 | 0.00 | 0.0298 | 0.0171 | 0.00 |
| 51 | -0.0217 | 0.0643 | 0.669 | 0.648 | 0.00 | 128 | 0.00 | 0.0068 | -0.0514 | 0.00 |
| 61 | -0.0102 | 0.0303 | 0.328 | 0.318 | 0.00 | 248 | 0.22 | 0.0287 | -0.3868 | 0.00 |
| 71 | -0.0163 | 0.0272 | 0.631 | 0.615 | 0.00 | 241 | 0.16 | 0.0048 | 0.0081 | 0.00 |
| 81 | -0.0150 | 0.0227 | 0.435 | 0.420 | 0.00 | 79 | 0.00 | 0.0107 | 0.1277 | 0.00 |
| 91 | -0.0189 | 0.0420 | 0.660 | 0.641 | 0.00 | 185 | 0.16 | 0.0230 | 0.0907 | 0.00 |
| 101 | -0.0180 | 0.0398 | 0.473 | 0.455 | 0.00 | 98 | 0.00 | 0.0183 | 0.0484 | 0.00 |
| 111 | -0.0129 | 0.0428 | 0.404 | 0.391 | 0.00 | 87 | 0.00 | 0.0230 | 0.1570 | 0.00 |
| 121 | -0.0296 | 0.0332 | 0.619 | 0.589 | 0.00 | 223 | 0.34 | 0.0555 | 0.1229 | 0.00 |
| 131 | 0.0194 | 0.0720 | 0.580 | 0.599 | 0.00 | 27 | 0.00 | 0.0983 | -0.0728 | 0.00 |
| 141 | -0.0301 | 0.0325 | 0.583 | 0.553 | 0.00 | 133 | 0.03 | 0.0180 | 0.0949 | 0.00 |
| 151 | -0.0133 | 0.0354 | 0.614 | 0.601 | 0.00 | 161 | 0.09 | 0.0209 | 0.0756 | 0.00 |
| 161 | -0.0451 | 0.0336 | 0.537 | 0.492 | 0.00 | 109 | 0.00 | 0.0165 | 0.0506 | 0.00 |
| 171 | -0.0218 | 0.0482 | 0.508 | 0.487 | 0.00 | 76 | 0.00 | 0.0313 | 0.0182 | 0.00 |
| 181 | -0.0072 | 0.0455 | 0.388 | 0.381 | 0.00 | 91 | 0.00 | 0.0420 | 0.0204 | 0.00 |
| 191 | 0.0025 | 0.0317 | 0.533 | 0.535 | 0.00 | 183 | 0.12 | 0.0181 | -0.1559 | 0.00 |
| 201 | -0.0323 | 0.0273 | 0.601 | 0.568 | 0.00 | 348 | 0.34 | 0.0066 | -0.0358 | 0.00 |
| 211 | -0.0172 | 0.0252 | 0.565 | 0.548 | 0.00 | 77 | 0.00 | 0.0276 | 0.0449 | 0.00 |
| 221 | -0.0084 | 0.0238 | 0.431 | 0.423 | 0.00 | 157 | 0.16 | 0.0207 | 0.8928 | 0.00 |
| 231 | 0.0048 | 0.0260 | 0.339 | 0.344 | 0.00 | 289 | 0.28 | 0.0170 | 0.0709 | 0.00 |
| 241 | -0.0325 | 0.0185 | 0.393 | 0.361 | 0.00 | 405 | 0.59 | 0.0094 | -0.0640 | 0.00 |
| 251 | -0.0403 | 0.0423 | 0.500 | 0.460 | 0.00 | 114 | 0.03 | 0.0342 | 0.1730 | 0.00 |
| 261 | 0.0079 | 0.0508 | 0.585 | 0.593 | 0.00 | 345 | 0.44 | 0.0148 | 0.2082 | 0.00 |
| 271 | 0.0057 | 0.0102 | 0.675 | 0.681 | 0.00 | 183 | 0.12 | 0.0127 | -0.0926 | 0.00 |
| 281 | -0.0057 | 0.0579 | 0.468 | 0.462 | 0.00 | 280 | 0.47 | 0.0389 | -0.1892 | 0.00 |
| 291 | 0.0030 | 0.0606 | 0.571 | 0.574 | 0.00 | 85 | 0.00 | 0.0510 | 0.0232 | 0.00 |
| 300 | -0.0067 | 0.0435 | 0.392 | 0.385 | 0.00 | 62 | 0.00 | 0.0540 | 0.0695 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0141 | 0.0454 | 0.00 | 179 | 0.12 |
| 100 | -0.0130 | 0.0441 | 0.00 | 184 | 0.12 |
| 150 | -0.0088 | 0.0495 | 0.00 | 149 | 0.08 |
| 200 | -0.0090 | 0.0449 | 0.00 | 160 | 0.09 |
| 250 | -0.0086 | 0.0467 | 0.00 | 157 | 0.08 |
| 300 | -0.0026 | 0.0491 | 0.00 | 137 | 0.07 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.408

**Untrained** (reward -0.0341): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of potential solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of recommended resources for further troubleshooting, such…

**Trained** (reward +0.0053): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.709

**Untrained** (reward +0.0275): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward +0.0008): The essential problem is that the extrusion is not consistent.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.450

**Untrained** (reward +0.0186): (1) The essential problem in the query is that it is asking about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or not. Therefore, the query is not clear and does not have a specific image to work with. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We can look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they eat. (3) The answer to the question is that snakes are carnivorous and eat a variety of prey, including small mammals, birds, fish, and insects. Some snakes are also known to eat other snakes. The specific diet of a snake can vary depending on the species and the environment in which it lives.

**Trained** (reward +0.0227): This reptile is a rattlesnake. Rattlesnakes are venomous snakes that feed on a variety of prey, including small mammals, birds, and reptiles. They are also known to eat insects and other small invertebrates.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.411

**Untrained** (reward +0.1399): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.0374): The museum was built in 1979.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.1633) on _Do the leaflets of this plant differ or are they the same as trifolium dubium?_
  The plant in the image is Trifolium dubium (Black medick).

- **step 1, worst** (reward -0.0648) on _What does this bird eat?_
  (1) The essential problem in the query is that there is no bird mentioned in the text. It also mentions that the bird is sitting on a tree next to another tree. The bird is not eating anything, and no text provides details about the bird's diet. (2) The relevant documents to include for this query would be about the anatomy of birds, their diet, and their natural habitats. These documents would provide information about what types of birds live in the area and what they typically eat. (3) The bird in the image is a Downy Whippoorwill, which is a type of bird that lives in North America and pr…

- **step 300, best** (reward +0.2033) on _Which forces conquered this castle and when?_
  The relevant documents are not provided in the given query. However, the castle in the image is the Navahradak Castle in Hrodna, Belarus. The first mentioned conquerors of the castle were the Duchy of Polotsk in the 7th century CE. The second mention of the castle in 1330 refers to Muscovite-Tartar raids led in later periods by the medieval princely armies. Trying to conquer the place, initially the Tatar leader Tatari arrived to the castle, but by the third assault, evenассperi pcnph listicy h arryyestratc Tatar leader. After the conquest process, evenassperi pscin涌现出一群明代闆クラような日頭contred the …

- **step 300, worst** (reward -0.0952) on _Which forces conquered this castle and when?_
  This castle was not conquered by any particular force. It was built and occupied by the Visigoths southeast of Gnesen in the 7th century. The castle is named after Jeza. No document from the 7th century contains such information.
