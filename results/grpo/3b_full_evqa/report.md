# GRPO run `3b_full_evqa`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0982 at step 1 to -0.0362 at step 300; reward_std at the end 0.0357.
- Dev reward: -0.0221 at the first eval, best 0.0209 at step 300.
- At the end: kl 0.4477, mean completion length 14 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0982 | 0.1518 | 0.662 | 0.564 | 0.00 | 70 | 0.00 | 0.0002 | 0.0760 | 0.00 |
| 2 | -0.0363 | 0.0820 | 0.584 | 0.548 | 0.00 | 105 | 0.00 | 0.0010 | 0.2099 | 0.00 |
| 3 | -0.1202 | 0.1125 | 0.563 | 0.443 | 0.00 | 85 | 0.00 | 0.0008 | -0.3205 | 0.00 |
| 4 | -0.0728 | 0.0982 | 0.557 | 0.484 | 0.00 | 163 | 0.03 | 0.0010 | -0.1019 | 0.00 |
| 5 | -0.0473 | 0.0699 | 0.612 | 0.565 | 0.00 | 92 | 0.00 | 0.0012 | -0.2031 | 0.00 |
| 11 | -0.0435 | 0.0768 | 0.658 | 0.614 | 0.00 | 146 | 0.06 | 0.0057 | 0.2389 | 0.00 |
| 21 | -0.1183 | 0.1049 | 0.597 | 0.478 | 0.00 | 72 | 0.00 | 0.0164 | -0.0039 | 0.00 |
| 31 | -0.0227 | 0.0918 | 0.520 | 0.498 | 0.00 | 61 | 0.00 | 0.0503 | 0.4408 | 0.00 |
| 41 | -0.0095 | 0.0843 | 0.485 | 0.475 | 0.00 | 34 | 0.00 | 0.1083 | 0.2181 | 0.00 |
| 51 | -0.0401 | 0.1065 | 0.433 | 0.393 | 0.00 | 24 | 0.00 | 0.2884 | 0.1405 | 0.00 |
| 61 | -0.0233 | 0.0739 | 0.485 | 0.462 | 0.00 | 20 | 0.00 | 0.2153 | 0.2781 | 0.00 |
| 71 | -0.0239 | 0.0669 | 0.394 | 0.370 | 0.00 | 47 | 0.00 | 0.1200 | 0.1634 | 0.00 |
| 81 | 0.0360 | 0.0351 | 0.505 | 0.541 | 0.00 | 20 | 0.00 | 0.4135 | 0.2090 | 0.00 |
| 91 | 0.0639 | 0.0513 | 0.533 | 0.597 | 0.00 | 15 | 0.00 | 0.5441 | -0.0549 | 0.00 |
| 101 | -0.0241 | 0.0721 | 0.503 | 0.479 | 0.00 | 22 | 0.00 | 0.7693 | -0.0101 | 0.00 |
| 111 | 0.0459 | 0.0798 | 0.486 | 0.532 | 0.00 | 15 | 0.00 | 0.4138 | -0.2968 | 0.00 |
| 121 | 0.0065 | 0.0805 | 0.494 | 0.500 | 0.00 | 31 | 0.00 | 0.5721 | -0.2118 | 0.00 |
| 131 | -0.0120 | 0.0629 | 0.619 | 0.607 | 0.00 | 41 | 0.00 | 0.3005 | -0.1443 | 0.00 |
| 141 | 0.0004 | 0.0310 | 0.561 | 0.562 | 0.00 | 15 | 0.00 | 0.5281 | -0.0351 | 0.00 |
| 151 | 0.0167 | 0.0569 | 0.537 | 0.553 | 0.00 | 17 | 0.00 | 0.3655 | -0.0644 | 0.00 |
| 161 | 0.0415 | 0.0260 | 0.518 | 0.559 | 0.00 | 11 | 0.00 | 1.0778 | 0.1219 | 0.00 |
| 171 | 0.0546 | 0.0978 | 0.586 | 0.640 | 0.00 | 9 | 0.00 | 0.6278 | 0.1303 | 0.00 |
| 181 | 0.0272 | 0.1098 | 0.497 | 0.524 | 0.00 | 10 | 0.00 | 0.6191 | -0.0351 | 0.00 |
| 191 | -0.0059 | 0.1311 | 0.550 | 0.544 | 0.00 | 15 | 0.00 | 0.4180 | -0.0178 | 0.00 |
| 201 | 0.0323 | 0.0204 | 0.553 | 0.585 | 0.00 | 10 | 0.00 | 0.5983 | 0.0750 | 0.50 |
| 211 | -0.0538 | 0.0623 | 0.620 | 0.566 | 0.00 | 9 | 0.00 | 0.4210 | 0.0102 | 0.50 |
| 221 | -0.0254 | 0.0982 | 0.604 | 0.579 | 0.00 | 14 | 0.00 | 0.5248 | 0.3212 | 0.50 |
| 231 | 0.0252 | 0.0572 | 0.531 | 0.556 | 0.00 | 12 | 0.00 | 0.7232 | 0.1493 | 0.00 |
| 241 | -0.0186 | 0.0703 | 0.593 | 0.574 | 0.00 | 15 | 0.00 | 0.3346 | 0.0277 | 0.00 |
| 251 | 0.0054 | 0.0413 | 0.512 | 0.517 | 0.00 | 11 | 0.00 | 0.5275 | 0.0505 | 0.00 |
| 261 | -0.0217 | 0.0423 | 0.540 | 0.518 | 0.00 | 16 | 0.00 | 0.3352 | 0.0501 | 0.00 |
| 271 | 0.0352 | 0.0334 | 0.555 | 0.591 | 0.00 | 12 | 0.00 | 0.5686 | -0.0583 | 0.00 |
| 281 | 0.0339 | 0.0245 | 0.546 | 0.580 | 0.00 | 13 | 0.00 | 0.3905 | 0.0795 | 0.00 |
| 291 | 0.0174 | 0.0348 | 0.458 | 0.475 | 0.00 | 12 | 0.00 | 0.4370 | -0.0770 | 0.00 |
| 300 | -0.0362 | 0.0357 | 0.618 | 0.582 | 0.00 | 14 | 0.00 | 0.4477 | 0.1439 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0221 | 0.1091 | 0.00 | 27 | 0.00 |
| 100 | 0.0125 | 0.0839 | 0.00 | 22 | 0.00 |
| 150 | 0.0139 | 0.0787 | 0.00 | 15 | 0.00 |
| 200 | 0.0173 | 0.0751 | 0.00 | 13 | 0.00 |
| 250 | 0.0196 | 0.0729 | 0.00 | 14 | 0.00 |
| 300 | 0.0209 | 0.0712 | 0.00 | 14 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0032): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We should look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and availability of food in its environment. Some snakes are known to be more carnivorous than others, and some may be more omnivorous.

**Trained** (reward +0.1028): This snake eats small mammals, birds, and reptiles.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.2119): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.2921): The New Museum was built in 1987.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.2207): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, USA. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.2721): The New Museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2377): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3249): The Semper Gallery was designed by Gottfried Semper.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.1299) on _What is another name for this moth?_
  Another name for this moth is Lymantria monacha.

- **step 1, worst** (reward -0.4298) on _What is another name for this moth?_
  For instance, you could say "The data was sourced from several reliable and credible online sources exceeding one thousand for every query" and "In this scenario, it was determined that the vast majority of data is sourced from web pages, making it the most convenient and comprehensive option." Then, add any extra supportive information you may want to include.

- **step 300, best** (reward +0.1647) on _Who founded this monastery?_
  The monastery was founded by a legendary Georgian prince, David the Great.

- **step 300, worst** (reward -0.1487) on _Are the basal leaves of this plant larger or smaller than the leaves on the upper stem?_
  The basal leaves of this plant are larger than the leaves on the upper stem.
