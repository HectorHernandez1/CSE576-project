# GRPO run `3b_full_evqa_append_b04`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0214 at step 1 to -0.0118 at step 300; reward_std at the end 0.0332.
- Dev reward: -0.0188 at the first eval, best -0.0030 at step 250.
- At the end: kl 0.0997, mean completion length 61 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0214 | 0.0505 | 0.662 | 0.641 | 0.00 | 70 | 0.00 | 0.0002 | 0.0736 | 0.00 |
| 2 | -0.0243 | 0.0282 | 0.584 | 0.560 | 0.00 | 112 | 0.00 | 0.0008 | -0.1329 | 0.00 |
| 3 | -0.0208 | 0.0423 | 0.563 | 0.542 | 0.00 | 88 | 0.00 | 0.0007 | 0.2528 | 0.00 |
| 4 | -0.0200 | 0.0398 | 0.557 | 0.537 | 0.00 | 127 | 0.00 | 0.0008 | -0.0009 | 0.00 |
| 5 | -0.0367 | 0.0434 | 0.612 | 0.576 | 0.00 | 99 | 0.03 | 0.0009 | -0.0166 | 0.00 |
| 11 | -0.0226 | 0.0271 | 0.658 | 0.635 | 0.00 | 148 | 0.00 | 0.0037 | 0.0638 | 0.00 |
| 21 | -0.0313 | 0.0442 | 0.597 | 0.565 | 0.00 | 54 | 0.00 | 0.0122 | -0.1150 | 0.00 |
| 31 | -0.0149 | 0.0215 | 0.520 | 0.505 | 0.00 | 87 | 0.00 | 0.0094 | 0.0178 | 0.00 |
| 41 | -0.0402 | 0.0324 | 0.485 | 0.444 | 0.00 | 74 | 0.00 | 0.0197 | -0.1051 | 0.00 |
| 51 | -0.0114 | 0.0451 | 0.433 | 0.421 | 0.00 | 72 | 0.00 | 0.0112 | 0.0458 | 0.00 |
| 61 | -0.0512 | 0.0300 | 0.485 | 0.434 | 0.00 | 70 | 0.00 | 0.0295 | 0.0556 | 0.00 |
| 71 | -0.0262 | 0.0281 | 0.394 | 0.368 | 0.00 | 70 | 0.00 | 0.0181 | -0.0284 | 0.00 |
| 81 | -0.0157 | 0.0632 | 0.505 | 0.489 | 0.00 | 91 | 0.06 | 0.0560 | -0.0122 | 0.00 |
| 91 | 0.0082 | 0.0728 | 0.533 | 0.541 | 0.00 | 34 | 0.00 | 0.0467 | 0.0937 | 0.00 |
| 101 | -0.0103 | 0.0270 | 0.503 | 0.493 | 0.00 | 66 | 0.00 | 0.0351 | 0.0299 | 0.00 |
| 111 | 0.0299 | 0.0745 | 0.486 | 0.516 | 0.00 | 50 | 0.00 | 0.0276 | -0.0474 | 0.00 |
| 121 | -0.0214 | 0.0292 | 0.494 | 0.472 | 0.00 | 95 | 0.00 | 0.0286 | -0.1531 | 0.00 |
| 131 | -0.0057 | 0.0451 | 0.619 | 0.613 | 0.00 | 153 | 0.03 | 0.0127 | 0.0917 | 0.00 |
| 141 | -0.0189 | 0.0344 | 0.561 | 0.543 | 0.00 | 60 | 0.00 | 0.0380 | 0.1491 | 0.00 |
| 151 | -0.0218 | 0.0397 | 0.537 | 0.515 | 0.00 | 62 | 0.00 | 0.0422 | 0.0561 | 0.00 |
| 161 | -0.0156 | 0.0651 | 0.518 | 0.502 | 0.00 | 67 | 0.00 | 0.0864 | 0.0817 | 0.00 |
| 171 | 0.0084 | 0.0541 | 0.586 | 0.594 | 0.00 | 55 | 0.00 | 0.0412 | 0.0544 | 0.00 |
| 181 | -0.0380 | 0.0439 | 0.497 | 0.459 | 0.00 | 105 | 0.00 | 0.0350 | -0.1880 | 0.00 |
| 191 | -0.0188 | 0.0204 | 0.550 | 0.531 | 0.00 | 110 | 0.00 | 0.0498 | 0.1585 | 0.00 |
| 201 | -0.0060 | 0.0470 | 0.553 | 0.547 | 0.00 | 76 | 0.03 | 0.1243 | 0.1535 | 0.00 |
| 211 | -0.0330 | 0.0357 | 0.620 | 0.587 | 0.00 | 40 | 0.00 | 0.0841 | 0.2838 | 0.00 |
| 221 | -0.0155 | 0.0454 | 0.604 | 0.589 | 0.00 | 88 | 0.06 | 0.1067 | -0.0065 | 0.00 |
| 231 | -0.0065 | 0.0554 | 0.531 | 0.524 | 0.00 | 43 | 0.00 | 0.0897 | -0.3533 | 0.00 |
| 241 | -0.0111 | 0.0284 | 0.593 | 0.582 | 0.00 | 51 | 0.00 | 0.0588 | 0.4348 | 0.00 |
| 251 | -0.0276 | 0.0321 | 0.512 | 0.484 | 0.00 | 60 | 0.00 | 0.1282 | -0.1465 | 0.00 |
| 261 | -0.0170 | 0.0260 | 0.540 | 0.523 | 0.00 | 43 | 0.00 | 0.0741 | 0.0463 | 0.00 |
| 271 | -0.0107 | 0.0494 | 0.555 | 0.545 | 0.00 | 38 | 0.00 | 0.1256 | 0.2843 | 0.00 |
| 281 | -0.0243 | 0.0281 | 0.546 | 0.522 | 0.00 | 56 | 0.00 | 0.0472 | 0.0243 | 0.00 |
| 291 | -0.0155 | 0.0334 | 0.458 | 0.442 | 0.00 | 38 | 0.00 | 0.0908 | 0.1290 | 0.00 |
| 300 | -0.0118 | 0.0332 | 0.618 | 0.606 | 0.00 | 61 | 0.00 | 0.0997 | 0.0670 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0188 | 0.0478 | 0.00 | 76 | 0.00 |
| 100 | -0.0092 | 0.0496 | 0.00 | 47 | 0.00 |
| 150 | -0.0142 | 0.0526 | 0.00 | 77 | 0.01 |
| 200 | -0.0064 | 0.0496 | 0.00 | 46 | 0.00 |
| 250 | -0.0030 | 0.0503 | 0.00 | 43 | 0.00 |
| 300 | -0.0032 | 0.0540 | 0.00 | 57 | 0.01 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0010): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We should look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and availability of food in its environment. Some snakes are known to be more carnivorous than others, and some may be more omnivorous.

**Trained** (reward +0.0119): This reptile is a rattlesnake. Rattlesnakes eat small mammals, birds, and reptiles.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.1177): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1307): The museum in the image is the New Museum, which was built in 1993.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.1017): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, USA. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.0042): The museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2415): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3677): The museum in question is the Semper Gallery, located in Dresden, Germany. The Semper Gallery was designed by Gottfried Semper, a renowned German architect.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0886) on _What is another name for this moth?_
  Another name for this moth is Lymantria monacha.

- **step 1, worst** (reward -0.0926) on _What is another name for this moth?_
  Explanation: Another name for the moth identified in the image is a "bear遭到," "bear-drtype," "bear-trotte," "bear-trot," "arrowent," or "atpeated." By combining the visual elements with natural knowledge about moths, their many names can be understood. For example, the moth's distinct features, such as the presence of longer and more thin wings as well as more protuberant eye spots, which are characteristic for this species, make it easy to remember and associate it with a bear-type noun. Identifying the moth is subjective mainly based on the differences and variations between specific catego…

- **step 300, best** (reward +0.1859) on _Which forces conquered this castle and when?_
  The problem in the query is that it asks about the forces and dates of the castle's conquest, but does not specify the name of the castle. To answer the question, we need to provide a specific location for the castle, such as the Navahradak castle.

- **step 300, worst** (reward -0.0606) on _Who founded this monastery?_
  The query cannot be answered with the given information as it is incomplete and confusing.
