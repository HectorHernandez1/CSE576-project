# GRPO run `3b_full_evqa_append_b04_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0428 at step 1 to -0.0226 at step 300; reward_std at the end 0.0280.
- Dev reward: -0.0215 at the first eval, best 0.0022 at step 300.
- At the end: kl 0.0757, mean completion length 110 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0428 | 0.0500 | 0.506 | 0.463 | 0.00 | 75 | 0.00 | 0.0004 | 0.0977 | 0.00 |
| 2 | -0.0050 | 0.0578 | 0.569 | 0.564 | 0.00 | 161 | 0.03 | 0.0008 | -0.1005 | 0.00 |
| 3 | -0.0549 | 0.0514 | 0.575 | 0.520 | 0.00 | 120 | 0.09 | 0.0007 | -0.0467 | 0.00 |
| 4 | -0.0149 | 0.0623 | 0.448 | 0.433 | 0.00 | 124 | 0.00 | 0.0019 | 0.0852 | 0.00 |
| 5 | -0.0652 | 0.0593 | 0.576 | 0.511 | 0.00 | 142 | 0.00 | 0.0014 | 0.0421 | 0.00 |
| 11 | -0.0590 | 0.0387 | 0.602 | 0.543 | 0.00 | 90 | 0.00 | 0.0029 | 0.2860 | 0.00 |
| 21 | -0.0319 | 0.0391 | 0.584 | 0.553 | 0.00 | 128 | 0.03 | 0.0041 | 0.0900 | 0.00 |
| 31 | -0.0042 | 0.0439 | 0.654 | 0.649 | 0.00 | 115 | 0.03 | 0.0020 | 0.1972 | 0.00 |
| 41 | -0.0237 | 0.0298 | 0.575 | 0.551 | 0.00 | 120 | 0.00 | 0.0058 | 0.0456 | 0.00 |
| 51 | -0.0129 | 0.0297 | 0.563 | 0.550 | 0.00 | 108 | 0.03 | 0.0047 | -0.0348 | 0.00 |
| 61 | -0.0125 | 0.0388 | 0.597 | 0.584 | 0.00 | 102 | 0.00 | 0.0128 | -0.1728 | 0.00 |
| 71 | -0.0195 | 0.0557 | 0.490 | 0.471 | 0.00 | 132 | 0.03 | 0.0072 | 0.0876 | 0.00 |
| 81 | -0.0351 | 0.0340 | 0.509 | 0.474 | 0.00 | 88 | 0.03 | 0.0202 | 0.0911 | 0.00 |
| 91 | -0.0301 | 0.0289 | 0.496 | 0.465 | 0.00 | 70 | 0.00 | 0.0368 | 0.2959 | 0.00 |
| 101 | -0.0233 | 0.0430 | 0.550 | 0.526 | 0.00 | 61 | 0.00 | 0.0239 | 0.6029 | 0.00 |
| 111 | -0.0224 | 0.0618 | 0.551 | 0.529 | 0.00 | 87 | 0.00 | 0.0229 | 0.1340 | 0.00 |
| 121 | -0.0448 | 0.0442 | 0.538 | 0.493 | 0.00 | 55 | 0.00 | 0.0265 | 0.2211 | 0.00 |
| 131 | -0.0253 | 0.0292 | 0.501 | 0.476 | 0.00 | 76 | 0.03 | 0.0393 | 0.1002 | 0.00 |
| 141 | -0.0076 | 0.0367 | 0.557 | 0.550 | 0.00 | 86 | 0.00 | 0.0570 | 0.0760 | 0.00 |
| 151 | -0.0162 | 0.0300 | 0.532 | 0.516 | 0.00 | 121 | 0.00 | 0.0235 | -0.0132 | 0.00 |
| 161 | -0.0348 | 0.0351 | 0.470 | 0.436 | 0.00 | 95 | 0.03 | 0.0519 | 0.0331 | 0.00 |
| 171 | -0.0378 | 0.0236 | 0.518 | 0.480 | 0.00 | 82 | 0.00 | 0.0351 | 0.0115 | 0.00 |
| 181 | -0.0249 | 0.0234 | 0.643 | 0.618 | 0.00 | 48 | 0.00 | 0.1083 | 0.0377 | 0.00 |
| 191 | -0.0239 | 0.0292 | 0.605 | 0.581 | 0.00 | 20 | 0.00 | 0.2727 | 0.3032 | 0.00 |
| 201 | -0.0290 | 0.0219 | 0.505 | 0.476 | 0.00 | 63 | 0.00 | 0.0465 | 0.0914 | 0.00 |
| 211 | 0.0258 | 0.0577 | 0.550 | 0.576 | 0.00 | 37 | 0.00 | 0.1138 | -0.0170 | 0.00 |
| 221 | -0.0212 | 0.0260 | 0.514 | 0.493 | 0.00 | 139 | 0.06 | 0.0460 | 0.1552 | 0.00 |
| 231 | -0.0251 | 0.0229 | 0.676 | 0.651 | 0.00 | 77 | 0.00 | 0.0525 | -0.1758 | 0.00 |
| 241 | -0.0144 | 0.0269 | 0.510 | 0.495 | 0.00 | 40 | 0.00 | 0.1118 | -0.0649 | 0.00 |
| 251 | -0.0063 | 0.0200 | 0.599 | 0.592 | 0.00 | 39 | 0.00 | 0.1112 | 0.0169 | 0.00 |
| 261 | -0.0183 | 0.0334 | 0.617 | 0.599 | 0.00 | 84 | 0.00 | 0.0668 | 0.2959 | 0.00 |
| 271 | 0.0012 | 0.0399 | 0.532 | 0.534 | 0.00 | 46 | 0.00 | 0.0815 | 0.1993 | 0.00 |
| 281 | -0.0016 | 0.0492 | 0.577 | 0.575 | 0.00 | 125 | 0.03 | 0.0383 | -0.0403 | 0.00 |
| 291 | -0.0145 | 0.0287 | 0.536 | 0.522 | 0.00 | 90 | 0.03 | 0.0418 | 0.1386 | 0.00 |
| 300 | -0.0226 | 0.0280 | 0.606 | 0.584 | 0.00 | 110 | 0.03 | 0.0757 | 0.2909 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0215 | 0.0502 | 0.00 | 93 | 0.01 |
| 100 | -0.0174 | 0.0484 | 0.00 | 90 | 0.01 |
| 150 | -0.0119 | 0.0526 | 0.00 | 65 | 0.00 |
| 200 | -0.0086 | 0.0453 | 0.00 | 45 | 0.00 |
| 250 | -0.0071 | 0.0440 | 0.00 | 45 | 0.00 |
| 300 | 0.0022 | 0.0559 | 0.00 | 63 | 0.01 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0010): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We should look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and availability of food in its environment. Some snakes are known to be more carnivorous than others, and some may be more omnivorous.

**Trained** (reward -0.0114): The reptile in the image is a rattlesnake. Rattlesnakes are known to eat a variety of prey, including small mammals, birds, lizards, and other snakes. They are also known to eat insects and small mammals.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.1177): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.0357): The museum was built in 1979.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.1017): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, USA. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward -0.0137): The museum was built in 2015.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2415): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3025): The Semper Museum is a museum in Dresden, Germany. It was designed by Gottfried Semper.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0582) on _Where is the rusty brown on this bird?_
  Answer: The rusty brown appears on the bird's wings. The essential problem in the question is to identify what part of a bird, specifically a bird's body, shows rusted brown coloration, based solely on the background scenery of a tree. To address this, we need to consider possible part of a bird (such as wings or feet) that could show rusted brown coloration in a wood background. Considering the dimensions of the bird and typical parts not likely to show rusted brown, the wings are more likely to show rusted brown color. Therefore, the relevant document needed to answer the question is a stat…

- **step 1, worst** (reward -0.1314) on _Where is the rusty brown on this bird?_
  Based on the description provided there is a need to identify a piece of grass in the image to answer the question. My steps will be as follows: 1) first identifying the image to understand the positioning of the pieces of grass, and then 2) cropping out the pieces of grass, and then 3) running OCR code to see the text within the image.

- **step 300, best** (reward +0.1528) on _Who is often seen crossing this bridge in films, news and documentaries?_
  This bridge is known as London Bridge, represented by the image. London Bridge is a famous urban bridge found in London, UK. It spans across the River Thames. Due to its location in the city, many people walking across London Bridgeiner films, news, and documentaries.

- **step 300, worst** (reward -0.1069) on _What type of jewelflower is this plant known as?_
  The plant in the image is known as theii），中文名为蝶柱花或小车前科植物。这种植物主要分布在温带和亚热带地区，常见于草原、草地、干燥的耕地和丘陵地带。
