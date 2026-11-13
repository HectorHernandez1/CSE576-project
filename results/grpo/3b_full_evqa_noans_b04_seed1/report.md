# GRPO run `3b_full_evqa_noans_b04_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0462 at step 1 to -0.0140 at step 300; reward_std at the end 0.0175.
- Dev reward: -0.0236 at the first eval, best 0.0015 at step 300.
- At the end: kl 0.4524, mean completion length 15 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0462 | 0.0469 | 0.506 | 0.460 | 0.00 | 76 | 0.00 | 0.0003 | -0.0610 | 0.00 |
| 2 | -0.0390 | 0.1816 | 0.566 | 0.558 | 0.03 | 91 | 0.03 | 0.0008 | 0.0891 | 0.00 |
| 3 | -0.0269 | 0.0375 | 0.575 | 0.548 | 0.00 | 64 | 0.00 | 0.0008 | 0.0827 | 0.00 |
| 4 | -0.0404 | 0.0573 | 0.448 | 0.408 | 0.00 | 89 | 0.00 | 0.0009 | -0.0201 | 0.00 |
| 5 | -0.0531 | 0.0414 | 0.576 | 0.523 | 0.00 | 100 | 0.00 | 0.0010 | -0.1331 | 0.00 |
| 11 | -0.0893 | 0.1697 | 0.603 | 0.543 | 0.03 | 75 | 0.00 | 0.0027 | -0.0276 | 0.00 |
| 21 | -0.0236 | 0.0354 | 0.584 | 0.561 | 0.00 | 86 | 0.00 | 0.0031 | 0.1700 | 0.00 |
| 31 | -0.0204 | 0.0367 | 0.654 | 0.633 | 0.00 | 105 | 0.00 | 0.0041 | -0.0425 | 0.00 |
| 41 | -0.0185 | 0.0393 | 0.575 | 0.556 | 0.00 | 69 | 0.00 | 0.0050 | 0.1462 | 0.00 |
| 51 | -0.0181 | 0.0314 | 0.563 | 0.545 | 0.00 | 70 | 0.00 | 0.0071 | 0.2891 | 0.00 |
| 61 | -0.0196 | 0.0336 | 0.597 | 0.577 | 0.00 | 69 | 0.00 | 0.0196 | 0.0619 | 0.00 |
| 71 | -0.0144 | 0.0352 | 0.490 | 0.476 | 0.00 | 65 | 0.00 | 0.0254 | -0.0513 | 0.00 |
| 81 | -0.0381 | 0.0234 | 0.509 | 0.471 | 0.00 | 59 | 0.00 | 0.0304 | 0.1236 | 0.00 |
| 91 | -0.0227 | 0.0184 | 0.496 | 0.473 | 0.00 | 57 | 0.00 | 0.0454 | 0.0046 | 0.00 |
| 101 | -0.0180 | 0.0366 | 0.550 | 0.532 | 0.00 | 62 | 0.00 | 0.0292 | -0.0552 | 0.00 |
| 111 | -0.0281 | 0.0337 | 0.551 | 0.523 | 0.00 | 34 | 0.00 | 0.0515 | -0.0170 | 0.00 |
| 121 | -0.0453 | 0.0357 | 0.538 | 0.493 | 0.00 | 69 | 0.00 | 0.0469 | 0.0853 | 0.00 |
| 131 | -0.0140 | 0.0670 | 0.501 | 0.487 | 0.00 | 41 | 0.00 | 0.1111 | 0.0536 | 0.00 |
| 141 | -0.0141 | 0.0416 | 0.557 | 0.543 | 0.00 | 38 | 0.00 | 0.0721 | 0.1587 | 0.00 |
| 151 | -0.0177 | 0.0227 | 0.532 | 0.514 | 0.00 | 46 | 0.00 | 0.0704 | -0.1556 | 0.00 |
| 161 | -0.0212 | 0.0220 | 0.470 | 0.449 | 0.00 | 36 | 0.00 | 0.0875 | 0.0502 | 0.00 |
| 171 | -0.0314 | 0.0276 | 0.518 | 0.487 | 0.00 | 42 | 0.00 | 0.0874 | 0.0719 | 0.00 |
| 181 | -0.0309 | 0.0288 | 0.643 | 0.612 | 0.00 | 47 | 0.00 | 0.0588 | 0.1034 | 0.00 |
| 191 | -0.0336 | 0.0379 | 0.605 | 0.571 | 0.00 | 53 | 0.00 | 0.0484 | -0.0750 | 0.00 |
| 201 | -0.0295 | 0.0257 | 0.505 | 0.475 | 0.00 | 30 | 0.00 | 0.0800 | 0.8717 | 0.00 |
| 211 | -0.0011 | 0.0403 | 0.550 | 0.549 | 0.00 | 22 | 0.00 | 0.1220 | -0.2184 | 0.00 |
| 221 | -0.0241 | 0.0356 | 0.514 | 0.490 | 0.00 | 29 | 0.00 | 0.0993 | -0.0031 | 0.00 |
| 231 | -0.0180 | 0.0140 | 0.676 | 0.658 | 0.00 | 21 | 0.00 | 0.1726 | 0.0289 | 0.00 |
| 241 | -0.0180 | 0.0262 | 0.510 | 0.492 | 0.00 | 44 | 0.03 | 0.1136 | 0.7361 | 0.00 |
| 251 | -0.0240 | 0.0215 | 0.599 | 0.575 | 0.00 | 102 | 0.00 | 0.0534 | 0.0347 | 0.00 |
| 261 | -0.0116 | 0.0259 | 0.617 | 0.606 | 0.00 | 33 | 0.00 | 0.0954 | 0.0725 | 0.00 |
| 271 | -0.0081 | 0.0213 | 0.532 | 0.524 | 0.00 | 14 | 0.00 | 0.3076 | -0.0680 | 0.00 |
| 281 | 0.0046 | 0.0478 | 0.577 | 0.581 | 0.00 | 27 | 0.00 | 0.2747 | -0.0020 | 0.00 |
| 291 | -0.0031 | 0.0235 | 0.536 | 0.533 | 0.00 | 15 | 0.00 | 0.3240 | 0.1150 | 0.00 |
| 300 | -0.0140 | 0.0175 | 0.606 | 0.592 | 0.00 | 15 | 0.00 | 0.4524 | 0.0850 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0236 | 0.0400 | 0.00 | 73 | 0.00 |
| 100 | -0.0214 | 0.0354 | 0.00 | 62 | 0.00 |
| 150 | -0.0180 | 0.0351 | 0.00 | 29 | 0.00 |
| 200 | -0.0112 | 0.0439 | 0.00 | 32 | 0.00 |
| 250 | -0.0114 | 0.0396 | 0.00 | 54 | 0.00 |
| 300 | 0.0015 | 0.0403 | 0.00 | 17 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0385): (1) The essential problem in the query is that it is asking for information about what a specific type of reptile eats, but the query does not specify which reptile. Therefore, the query is incomplete and lacks the necessary information to provide a specific answer. (2) To answer the question, we need to identify the type of reptile in the image and then find relevant information about its diet. The image shows a rattlesnake, so we need to find information about what rattlesnakes eat.

**Trained** (reward +0.0195): This reptile eats mice.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.1239): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a non-profit institution dedicated to contemporary art.

**Trained** (reward +0.0287): The museum was built in 1979.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.1146): The museum in the image is the New Museum, located at 205 1st Avenue, New York, NY 10001, USA. The museum was built in 2007.

**Trained** (reward +0.0052): The museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2428): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page for the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.2566): The museum is Semper Gallery.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0392) on _Where is the rusty brown on this bird?_
  The rusty brown in the bird is on its head.

- **step 1, worst** (reward -0.1485) on _What is another name for this butterfly?_
  The essential problem in the query is "What is another name for this butterfly?" This problem asks for a specific term or name that refers to a butterfly, so to answer this question, I'll need to find some kind of documentation that associates a butterfly with another noun or term. To proceed with this step, I'll need to find relevant documents that might give me this answer. Therefore, the answer is Implicit.

- **step 300, best** (reward +0.0931) on _Who is often seen crossing this bridge in films, news and documentaries?_
  The bridge is across the Thames river.

- **step 300, worst** (reward -0.0388) on _How long ago was this plant redefined as a species?_
  The essential problem is to answer the question "How long ago was this plant redefined as a species?". To answer this question, I should look for information related to the redefinition of the plant as a species in the provided documents like images.
