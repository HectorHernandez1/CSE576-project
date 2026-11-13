# GRPO run `3b_full_evqa_titlesec_b04_s600`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 600 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0087 at step 1 to 0.0048 at step 600; reward_std at the end 0.0479.
- Dev reward: -0.0126 at the first eval, best 0.0193 at step 550.
- At the end: kl 0.1320, mean completion length 73 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0087 | 0.0620 | 0.570 | 0.561 | 0.00 | 70 | 0.00 | 0.0002 | 0.0822 | 0.00 |
| 2 | -0.0041 | 0.0327 | 0.422 | 0.418 | 0.00 | 120 | 0.03 | 0.0008 | -0.0478 | 0.00 |
| 3 | -0.0128 | 0.0491 | 0.525 | 0.513 | 0.00 | 72 | 0.00 | 0.0008 | -0.0772 | 0.00 |
| 4 | -0.0051 | 0.0401 | 0.482 | 0.477 | 0.00 | 118 | 0.03 | 0.0009 | -0.0452 | 0.00 |
| 5 | -0.0209 | 0.0428 | 0.568 | 0.547 | 0.00 | 89 | 0.00 | 0.0009 | -0.0069 | 0.00 |
| 11 | -0.0156 | 0.0243 | 0.624 | 0.609 | 0.00 | 137 | 0.03 | 0.0021 | -0.0860 | 0.00 |
| 21 | -0.0316 | 0.0520 | 0.561 | 0.530 | 0.00 | 83 | 0.00 | 0.0032 | -0.1041 | 0.00 |
| 31 | -0.0144 | 0.0241 | 0.478 | 0.463 | 0.00 | 100 | 0.03 | 0.0032 | -0.0474 | 0.00 |
| 41 | -0.0416 | 0.0429 | 0.443 | 0.402 | 0.00 | 81 | 0.00 | 0.0082 | 0.1461 | 0.00 |
| 51 | -0.0129 | 0.0385 | 0.366 | 0.353 | 0.00 | 71 | 0.00 | 0.0101 | 0.1210 | 0.00 |
| 61 | -0.0390 | 0.0279 | 0.496 | 0.457 | 0.00 | 48 | 0.00 | 0.0527 | -0.0196 | 0.00 |
| 71 | -0.0147 | 0.0203 | 0.303 | 0.288 | 0.00 | 68 | 0.00 | 0.0148 | 0.0149 | 0.00 |
| 81 | -0.0173 | 0.0395 | 0.493 | 0.476 | 0.00 | 70 | 0.00 | 0.0347 | 0.0654 | 0.00 |
| 91 | 0.0198 | 0.0713 | 0.478 | 0.498 | 0.00 | 40 | 0.00 | 0.0571 | 0.0122 | 0.00 |
| 101 | -0.0069 | 0.0524 | 0.520 | 0.513 | 0.00 | 45 | 0.00 | 0.0673 | -0.1333 | 0.00 |
| 111 | 0.0037 | 0.0720 | 0.505 | 0.508 | 0.00 | 85 | 0.00 | 0.0245 | -0.0064 | 0.00 |
| 121 | -0.0232 | 0.0446 | 0.501 | 0.478 | 0.00 | 124 | 0.00 | 0.0181 | -0.1247 | 0.00 |
| 131 | -0.0174 | 0.0469 | 0.596 | 0.579 | 0.00 | 142 | 0.00 | 0.0170 | 0.0495 | 0.00 |
| 141 | 0.0032 | 0.0587 | 0.475 | 0.478 | 0.00 | 89 | 0.00 | 0.0205 | -0.0013 | 0.00 |
| 151 | -0.0277 | 0.0304 | 0.476 | 0.449 | 0.00 | 85 | 0.00 | 0.0201 | -0.0248 | 0.00 |
| 161 | -0.0104 | 0.0822 | 0.516 | 0.506 | 0.00 | 91 | 0.03 | 0.0267 | 0.1471 | 0.00 |
| 171 | 0.0061 | 0.0526 | 0.564 | 0.570 | 0.00 | 45 | 0.00 | 0.0359 | 0.0320 | 0.00 |
| 181 | -0.0309 | 0.0366 | 0.493 | 0.462 | 0.00 | 83 | 0.00 | 0.0434 | -0.1487 | 0.00 |
| 191 | 0.0037 | 0.0355 | 0.487 | 0.491 | 0.00 | 96 | 0.00 | 0.0987 | -0.0067 | 0.00 |
| 201 | 0.0127 | 0.0550 | 0.404 | 0.417 | 0.00 | 113 | 0.00 | 0.0227 | 0.0083 | 0.00 |
| 211 | -0.0245 | 0.0508 | 0.594 | 0.569 | 0.00 | 79 | 0.00 | 0.0407 | -0.2038 | 0.00 |
| 221 | -0.0039 | 0.0445 | 0.599 | 0.596 | 0.00 | 89 | 0.00 | 0.0297 | -0.3481 | 0.00 |
| 231 | -0.0257 | 0.0545 | 0.472 | 0.446 | 0.00 | 114 | 0.03 | 0.0270 | -0.0840 | 0.00 |
| 241 | -0.0283 | 0.0254 | 0.518 | 0.490 | 0.00 | 84 | 0.00 | 0.0320 | 0.0214 | 0.00 |
| 251 | -0.0170 | 0.0260 | 0.449 | 0.432 | 0.00 | 84 | 0.00 | 0.0699 | -0.4236 | 0.00 |
| 261 | -0.0163 | 0.0401 | 0.495 | 0.479 | 0.00 | 60 | 0.00 | 0.0432 | 0.0120 | 0.00 |
| 271 | -0.0259 | 0.0509 | 0.516 | 0.491 | 0.00 | 77 | 0.00 | 0.0563 | 0.1257 | 0.00 |
| 281 | -0.0105 | 0.0442 | 0.598 | 0.588 | 0.00 | 91 | 0.00 | 0.0357 | -0.1884 | 0.00 |
| 291 | -0.0197 | 0.0391 | 0.563 | 0.544 | 0.00 | 66 | 0.00 | 0.0598 | 0.0008 | 0.00 |
| 301 | -0.0297 | 0.0416 | 0.486 | 0.456 | 0.00 | 86 | 0.03 | 0.0516 | 0.0739 | 0.00 |
| 311 | 0.0368 | 0.0954 | 0.536 | 0.573 | 0.00 | 119 | 0.03 | 0.0373 | 0.0589 | 0.00 |
| 321 | 0.0294 | 0.0564 | 0.482 | 0.511 | 0.00 | 155 | 0.03 | 0.0359 | 0.1291 | 0.00 |
| 331 | 0.0186 | 0.0437 | 0.409 | 0.428 | 0.00 | 141 | 0.00 | 0.0224 | 0.1383 | 0.00 |
| 341 | -0.0036 | 0.0302 | 0.439 | 0.435 | 0.00 | 154 | 0.09 | 0.0335 | 0.2262 | 0.00 |
| 351 | -0.0268 | 0.0588 | 0.541 | 0.514 | 0.00 | 146 | 0.00 | 0.0310 | -0.0637 | 0.00 |
| 361 | -0.0260 | 0.0342 | 0.561 | 0.535 | 0.00 | 133 | 0.00 | 0.0295 | -0.0656 | 0.00 |
| 371 | -0.0252 | 0.0239 | 0.395 | 0.370 | 0.00 | 94 | 0.00 | 0.0605 | 0.0317 | 0.00 |
| 381 | -0.0062 | 0.0366 | 0.559 | 0.553 | 0.00 | 104 | 0.00 | 0.0397 | 0.0411 | 0.00 |
| 391 | -0.0038 | 0.0408 | 0.425 | 0.421 | 0.00 | 94 | 0.00 | 0.0588 | 0.0473 | 0.00 |
| 401 | 0.0582 | 0.0698 | 0.527 | 0.585 | 0.00 | 54 | 0.00 | 0.0656 | -0.3663 | 0.00 |
| 411 | -0.0132 | 0.0440 | 0.518 | 0.505 | 0.00 | 62 | 0.00 | 0.0755 | 0.0333 | 0.00 |
| 421 | -0.0271 | 0.0244 | 0.578 | 0.551 | 0.00 | 72 | 0.00 | 0.0715 | -0.2027 | 0.00 |
| 431 | 0.0172 | 0.0482 | 0.505 | 0.522 | 0.00 | 64 | 0.00 | 0.1556 | -0.0512 | 0.00 |
| 441 | 0.0023 | 0.0479 | 0.551 | 0.553 | 0.00 | 31 | 0.00 | 0.1984 | 0.0794 | 0.00 |
| 451 | -0.0151 | 0.0377 | 0.553 | 0.538 | 0.00 | 96 | 0.03 | 0.1521 | -0.0255 | 0.00 |
| 461 | -0.0425 | 0.0262 | 0.481 | 0.438 | 0.00 | 28 | 0.00 | 0.1772 | 0.1416 | 0.00 |
| 471 | -0.0175 | 0.0516 | 0.509 | 0.492 | 0.00 | 80 | 0.00 | 0.0686 | 0.0065 | 0.00 |
| 481 | 0.0014 | 0.0387 | 0.522 | 0.523 | 0.00 | 118 | 0.03 | 0.0692 | 0.2856 | 0.00 |
| 491 | -0.0134 | 0.0357 | 0.464 | 0.451 | 0.00 | 68 | 0.00 | 0.1394 | 0.2471 | 0.00 |
| 501 | -0.0206 | 0.0353 | 0.419 | 0.398 | 0.00 | 56 | 0.00 | 0.0855 | -0.2940 | 0.00 |
| 511 | 0.0875 | 0.1313 | 0.479 | 0.567 | 0.00 | 76 | 0.00 | 0.0533 | 0.0428 | 0.00 |
| 521 | -0.0001 | 0.0503 | 0.499 | 0.499 | 0.00 | 123 | 0.03 | 0.0466 | 0.2031 | 0.00 |
| 531 | -0.0079 | 0.0652 | 0.501 | 0.494 | 0.00 | 118 | 0.00 | 0.1336 | -0.1655 | 0.00 |
| 541 | -0.0191 | 0.0590 | 0.596 | 0.577 | 0.00 | 72 | 0.00 | 0.1364 | 0.0437 | 0.00 |
| 551 | 0.0176 | 0.0592 | 0.486 | 0.503 | 0.00 | 134 | 0.03 | 0.2237 | 0.0255 | 0.00 |
| 561 | 0.0085 | 0.0596 | 0.367 | 0.375 | 0.00 | 105 | 0.00 | 0.1554 | -0.0062 | 0.00 |
| 571 | -0.0018 | 0.0341 | 0.449 | 0.447 | 0.00 | 52 | 0.00 | 0.1390 | 0.2049 | 0.00 |
| 581 | -0.1093 | 0.0783 | 0.575 | 0.466 | 0.00 | 52 | 0.00 | 0.3453 | 0.4826 | 0.00 |
| 591 | 0.0323 | 0.0867 | 0.488 | 0.521 | 0.00 | 49 | 0.00 | 0.1029 | -0.1852 | 0.00 |
| 600 | 0.0048 | 0.0479 | 0.457 | 0.462 | 0.00 | 73 | 0.03 | 0.1320 | 0.3062 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0126 | 0.0518 | 0.00 | 79 | 0.00 |
| 100 | -0.0033 | 0.0544 | 0.00 | 43 | 0.00 |
| 150 | -0.0083 | 0.0532 | 0.00 | 68 | 0.00 |
| 200 | -0.0036 | 0.0562 | 0.00 | 67 | 0.00 |
| 250 | 0.0073 | 0.0643 | 0.00 | 60 | 0.00 |
| 300 | 0.0068 | 0.0646 | 0.00 | 79 | 0.00 |
| 350 | 0.0056 | 0.0624 | 0.00 | 114 | 0.01 |
| 400 | 0.0089 | 0.0647 | 0.00 | 71 | 0.01 |
| 450 | 0.0081 | 0.0589 | 0.00 | 52 | 0.00 |
| 500 | 0.0110 | 0.0637 | 0.00 | 77 | 0.01 |
| 550 | 0.0193 | 0.0715 | 0.00 | 99 | 0.01 |
| 600 | 0.0161 | 0.0672 | 0.00 | 66 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.454

**Untrained** (reward +0.0171): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We can look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and the availability of food in its environment. Some snakes are also known to eat plants, but this is not a common part of their diet.

**Trained** (reward +0.0593): This reptile is a rattlesnake, and it eats small mammals, birds, and other reptiles.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.412

**Untrained** (reward +0.1346): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.1290): This museum is the New Museum, located at 200 9th Avenue, New York, NY 10001, United States. It was built in 1998.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.394

**Untrained** (reward +0.1284): The museum in the image is the New Museum, located at 205 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.0153): This museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.518

**Untrained** (reward +0.2124): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.2729): This museum is the Semper Gallery, designed by Gottfried Semper.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.1553) on _What is another name for this moth?_
  The moth in the image is referred to as a Lymantria monacha.

- **step 1, worst** (reward -0.0920) on _What is another name for this moth?_
  Explanation: Another name for the moth identified in the image is a "bear遭到," "bear-drtype," "bear-trotte," "bear-trot," "arrowent," or "atpeated." By combining the visual elements with natural knowledge about moths, their many names can be understood. For example, the moth's distinct features, such as the presence of longer and more thin wings as well as more protuberant eye spots, which are characteristic for this species, make it easy to remember and associate it with a bear-type noun. Identifying the moth is subjective mainly based on the differences and variations between specific catego…

- **step 600, best** (reward +0.2130) on _Who founded this monastery?_
  This monastery is Gelati Monastery. It was founded in the 12th century.

- **step 600, worst** (reward -0.1005) on _Who founded this monastery?_
  This monastery was founded by St Stephen (II).
