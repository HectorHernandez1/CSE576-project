# GRPO run `3b_full_evqa_append_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0428 at step 1 to -0.0095 at step 300; reward_std at the end 0.0122.
- Dev reward: -0.0118 at the first eval, best 0.0092 at step 300.
- At the end: kl 0.4362, mean completion length 11 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0428 | 0.0500 | 0.506 | 0.463 | 0.00 | 75 | 0.00 | 0.0004 | 0.0977 | 0.00 |
| 2 | -0.0099 | 0.0602 | 0.569 | 0.559 | 0.00 | 164 | 0.03 | 0.0007 | -0.0435 | 0.00 |
| 3 | -0.0523 | 0.0475 | 0.575 | 0.523 | 0.00 | 105 | 0.03 | 0.0009 | 0.1283 | 0.00 |
| 4 | -0.0157 | 0.0739 | 0.448 | 0.432 | 0.00 | 163 | 0.03 | 0.0011 | 0.1608 | 0.00 |
| 5 | -0.0588 | 0.0617 | 0.576 | 0.517 | 0.00 | 131 | 0.00 | 0.0019 | 0.1194 | 0.00 |
| 11 | -0.0584 | 0.0482 | 0.602 | 0.544 | 0.00 | 116 | 0.03 | 0.0021 | 0.0050 | 0.00 |
| 21 | -0.0225 | 0.0352 | 0.584 | 0.562 | 0.00 | 118 | 0.00 | 0.0084 | 0.0627 | 0.00 |
| 31 | 0.0061 | 0.0441 | 0.654 | 0.660 | 0.00 | 90 | 0.03 | 0.0323 | 0.0222 | 0.00 |
| 41 | -0.0181 | 0.0374 | 0.575 | 0.557 | 0.00 | 58 | 0.00 | 0.0420 | 0.2382 | 0.00 |
| 51 | 0.0018 | 0.0367 | 0.563 | 0.565 | 0.00 | 33 | 0.00 | 0.1007 | 0.1392 | 0.00 |
| 61 | -0.0222 | 0.0428 | 0.597 | 0.574 | 0.00 | 43 | 0.00 | 0.1252 | 0.0837 | 0.00 |
| 71 | 0.0012 | 0.0503 | 0.490 | 0.491 | 0.00 | 44 | 0.00 | 0.1628 | -0.1348 | 0.00 |
| 81 | -0.0020 | 0.0644 | 0.509 | 0.507 | 0.00 | 32 | 0.00 | 0.2654 | 0.0056 | 0.00 |
| 91 | -0.0184 | 0.0325 | 0.496 | 0.477 | 0.00 | 58 | 0.03 | 0.1379 | 0.0930 | 0.00 |
| 101 | 0.0013 | 0.0494 | 0.550 | 0.551 | 0.00 | 24 | 0.00 | 0.3177 | 0.8865 | 0.00 |
| 111 | -0.0111 | 0.0724 | 0.551 | 0.540 | 0.00 | 26 | 0.00 | 0.2090 | 0.1391 | 0.00 |
| 121 | -0.0365 | 0.0622 | 0.538 | 0.502 | 0.00 | 33 | 0.00 | 0.2040 | 0.0733 | 0.00 |
| 131 | -0.0064 | 0.0290 | 0.501 | 0.495 | 0.00 | 20 | 0.00 | 0.2687 | -0.0961 | 0.00 |
| 141 | 0.0102 | 0.0265 | 0.557 | 0.568 | 0.00 | 33 | 0.00 | 0.2732 | 0.4805 | 0.00 |
| 151 | 0.0015 | 0.0253 | 0.532 | 0.533 | 0.00 | 16 | 0.00 | 0.4380 | 0.1840 | 0.00 |
| 161 | -0.0040 | 0.0225 | 0.470 | 0.466 | 0.00 | 14 | 0.00 | 0.4405 | 0.0705 | 0.00 |
| 171 | -0.0160 | 0.0353 | 0.518 | 0.502 | 0.00 | 18 | 0.00 | 0.8125 | -0.0375 | 0.00 |
| 181 | -0.0111 | 0.0132 | 0.643 | 0.632 | 0.00 | 14 | 0.00 | 0.3365 | 0.1665 | 0.00 |
| 191 | -0.0108 | 0.0180 | 0.605 | 0.594 | 0.00 | 15 | 0.00 | 0.4284 | 0.0130 | 0.00 |
| 201 | -0.0262 | 0.0215 | 0.505 | 0.479 | 0.00 | 17 | 0.00 | 0.3354 | 0.0303 | 0.00 |
| 211 | 0.0098 | 0.0573 | 0.550 | 0.560 | 0.00 | 31 | 0.00 | 0.3922 | -0.1138 | 0.00 |
| 221 | -0.0119 | 0.0388 | 0.514 | 0.502 | 0.00 | 23 | 0.00 | 0.3090 | 0.2828 | 0.00 |
| 231 | -0.0071 | 0.0126 | 0.676 | 0.668 | 0.00 | 13 | 0.00 | 0.3425 | 0.0889 | 0.00 |
| 241 | -0.0144 | 0.0116 | 0.510 | 0.495 | 0.00 | 20 | 0.00 | 0.3360 | -0.0786 | 0.00 |
| 251 | 0.0049 | 0.0105 | 0.599 | 0.604 | 0.00 | 18 | 0.00 | 0.3223 | 0.1678 | 0.00 |
| 261 | -0.0047 | 0.0163 | 0.617 | 0.612 | 0.00 | 16 | 0.00 | 0.3408 | 0.0209 | 0.00 |
| 271 | 0.0012 | 0.0059 | 0.532 | 0.534 | 0.00 | 15 | 0.00 | 0.3408 | -0.0770 | 0.00 |
| 281 | 0.0543 | 0.0200 | 0.577 | 0.631 | 0.00 | 11 | 0.00 | 0.5234 | 0.0965 | 0.00 |
| 291 | -0.0009 | 0.0129 | 0.536 | 0.535 | 0.00 | 12 | 0.00 | 0.4602 | -0.1562 | 0.50 |
| 300 | -0.0095 | 0.0122 | 0.606 | 0.597 | 0.00 | 11 | 0.00 | 0.4362 | -0.1158 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0118 | 0.0521 | 0.00 | 60 | 0.01 |
| 100 | 0.0029 | 0.0534 | 0.00 | 29 | 0.00 |
| 150 | 0.0038 | 0.0495 | 0.00 | 25 | 0.00 |
| 200 | 0.0063 | 0.0474 | 0.00 | 20 | 0.00 |
| 250 | 0.0048 | 0.0362 | 0.00 | 15 | 0.00 |
| 300 | 0.0092 | 0.0500 | 0.00 | 17 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0010): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We should look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and availability of food in its environment. Some snakes are known to be more carnivorous than others, and some may be more omnivorous.

**Trained** (reward +0.0444): This reptile eats small mammals, birds, and other snakes.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.1177): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1644): The New Museum was built in 1987.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.1017): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, USA. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.1324): The New Museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2415): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.2462): Semper Gallery

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0582) on _Where is the rusty brown on this bird?_
  Answer: The rusty brown appears on the bird's wings. The essential problem in the question is to identify what part of a bird, specifically a bird's body, shows rusted brown coloration, based solely on the background scenery of a tree. To address this, we need to consider possible part of a bird (such as wings or feet) that could show rusted brown coloration in a wood background. Considering the dimensions of the bird and typical parts not likely to show rusted brown, the wings are more likely to show rusted brown color. Therefore, the relevant document needed to answer the question is a stat…

- **step 1, worst** (reward -0.1314) on _Where is the rusty brown on this bird?_
  Based on the description provided there is a need to identify a piece of grass in the image to answer the question. My steps will be as follows: 1) first identifying the image to understand the positioning of the pieces of grass, and then 2) cropping out the pieces of grass, and then 3) running OCR code to see the text within the image.

- **step 300, best** (reward +0.1925) on _Who is often seen crossing this bridge in films, news and documentaries?_
  London Bridge is a bridge across the River Thames, in central London, that spans the width of the Thames between the City of London and the London Borough of Southwark. It dates from the 11th century and has been in continuous use since 1816 when the tower was built.

- **step 300, worst** (reward -0.0632) on _What type of jewelflower is this plant known as?_
  This plant is known as Physaria purpurea.
