# GRPO run `3b_full_evqa_titlesec_b04_s600_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 600 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0430 at step 1 to 0.0020 at step 600; reward_std at the end 0.0450.
- Dev reward: -0.0178 at the first eval, best 0.0230 at step 500.
- At the end: kl 0.0786, mean completion length 93 tokens, clipped ratio 0.03.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0430 | 0.0475 | 0.469 | 0.426 | 0.00 | 75 | 0.00 | 0.0004 | 0.0802 | 0.00 |
| 2 | -0.0083 | 0.0420 | 0.495 | 0.487 | 0.00 | 164 | 0.00 | 0.0008 | -0.0837 | 0.00 |
| 3 | -0.0565 | 0.0507 | 0.542 | 0.486 | 0.00 | 130 | 0.09 | 0.0007 | 0.0939 | 0.00 |
| 4 | -0.0265 | 0.0720 | 0.471 | 0.444 | 0.00 | 138 | 0.00 | 0.0010 | 0.0684 | 0.00 |
| 5 | -0.0503 | 0.0768 | 0.511 | 0.461 | 0.00 | 154 | 0.03 | 0.0007 | -0.0123 | 0.00 |
| 11 | -0.0477 | 0.0357 | 0.525 | 0.478 | 0.00 | 104 | 0.03 | 0.0026 | -0.0803 | 0.00 |
| 21 | -0.0344 | 0.0263 | 0.540 | 0.505 | 0.00 | 111 | 0.00 | 0.0081 | -0.0328 | 0.00 |
| 31 | 0.0053 | 0.0297 | 0.609 | 0.615 | 0.00 | 130 | 0.06 | 0.0147 | 0.0460 | 0.00 |
| 41 | -0.0196 | 0.0349 | 0.510 | 0.490 | 0.00 | 106 | 0.00 | 0.0102 | -0.2114 | 0.00 |
| 51 | -0.0025 | 0.0238 | 0.467 | 0.464 | 0.00 | 90 | 0.03 | 0.0055 | 0.0285 | 0.00 |
| 61 | -0.0177 | 0.0351 | 0.554 | 0.536 | 0.00 | 116 | 0.00 | 0.0082 | 0.0044 | 0.00 |
| 71 | -0.0121 | 0.0757 | 0.459 | 0.447 | 0.00 | 119 | 0.03 | 0.0152 | 0.0792 | 0.00 |
| 81 | -0.0332 | 0.0357 | 0.447 | 0.414 | 0.00 | 87 | 0.00 | 0.0127 | -0.0053 | 0.00 |
| 91 | -0.0369 | 0.0326 | 0.467 | 0.431 | 0.00 | 77 | 0.03 | 0.0243 | 0.0320 | 0.00 |
| 101 | -0.0266 | 0.0394 | 0.538 | 0.511 | 0.00 | 54 | 0.00 | 0.0237 | -0.0304 | 0.00 |
| 111 | -0.0045 | 0.0460 | 0.495 | 0.491 | 0.00 | 82 | 0.00 | 0.0137 | -0.0301 | 0.00 |
| 121 | -0.0451 | 0.0408 | 0.567 | 0.521 | 0.00 | 43 | 0.00 | 0.0462 | 0.3553 | 0.00 |
| 131 | -0.0193 | 0.0392 | 0.445 | 0.425 | 0.00 | 66 | 0.03 | 0.1364 | -0.0204 | 0.00 |
| 141 | -0.0058 | 0.0348 | 0.525 | 0.519 | 0.00 | 113 | 0.00 | 0.0433 | 0.2366 | 0.00 |
| 151 | -0.0114 | 0.0244 | 0.521 | 0.509 | 0.00 | 106 | 0.00 | 0.0264 | -0.0379 | 0.00 |
| 161 | -0.0135 | 0.0385 | 0.407 | 0.393 | 0.00 | 71 | 0.03 | 0.0633 | 0.0975 | 0.00 |
| 171 | -0.0358 | 0.0308 | 0.506 | 0.470 | 0.00 | 52 | 0.00 | 0.0827 | 0.3172 | 0.00 |
| 181 | -0.0206 | 0.0161 | 0.637 | 0.616 | 0.00 | 50 | 0.03 | 0.0924 | 0.1604 | 0.00 |
| 191 | -0.0282 | 0.0413 | 0.583 | 0.555 | 0.00 | 32 | 0.00 | 0.0769 | 0.2948 | 0.00 |
| 201 | -0.0459 | 0.0228 | 0.534 | 0.488 | 0.00 | 89 | 0.03 | 0.0376 | 0.1109 | 0.00 |
| 211 | 0.0009 | 0.0407 | 0.562 | 0.563 | 0.00 | 67 | 0.00 | 0.0343 | 0.0300 | 0.00 |
| 221 | -0.0310 | 0.0424 | 0.495 | 0.464 | 0.00 | 89 | 0.00 | 0.0387 | 0.1547 | 0.00 |
| 231 | -0.0170 | 0.0289 | 0.625 | 0.608 | 0.00 | 71 | 0.00 | 0.0512 | -0.0575 | 0.00 |
| 241 | -0.0132 | 0.0243 | 0.514 | 0.501 | 0.00 | 37 | 0.00 | 0.0826 | -0.0599 | 0.00 |
| 251 | 0.0005 | 0.0177 | 0.455 | 0.456 | 0.00 | 71 | 0.00 | 0.0583 | -0.0254 | 0.00 |
| 261 | -0.0030 | 0.0396 | 0.567 | 0.564 | 0.00 | 93 | 0.03 | 0.0312 | -0.1647 | 0.00 |
| 271 | 0.0294 | 0.0812 | 0.421 | 0.450 | 0.00 | 77 | 0.00 | 0.0853 | 0.0845 | 0.00 |
| 281 | 0.0177 | 0.0493 | 0.578 | 0.596 | 0.00 | 81 | 0.03 | 0.0552 | -0.0988 | 0.00 |
| 291 | -0.0059 | 0.0243 | 0.455 | 0.450 | 0.00 | 80 | 0.00 | 0.0401 | -0.0412 | 0.00 |
| 301 | 0.0040 | 0.0812 | 0.385 | 0.389 | 0.00 | 94 | 0.00 | 0.0566 | -0.0080 | 0.00 |
| 311 | 0.0122 | 0.0815 | 0.430 | 0.443 | 0.00 | 75 | 0.00 | 0.0671 | -0.0276 | 0.00 |
| 321 | 0.0144 | 0.0812 | 0.473 | 0.487 | 0.00 | 73 | 0.00 | 0.0438 | 0.1045 | 0.00 |
| 331 | -0.0071 | 0.0461 | 0.501 | 0.494 | 0.00 | 104 | 0.03 | 0.0777 | 0.0793 | 0.00 |
| 341 | 0.0437 | 0.0725 | 0.531 | 0.575 | 0.00 | 74 | 0.00 | 0.0646 | -0.1056 | 0.00 |
| 351 | -0.0246 | 0.0202 | 0.520 | 0.496 | 0.00 | 40 | 0.00 | 0.0702 | 0.1091 | 0.00 |
| 361 | -0.0135 | 0.0343 | 0.563 | 0.549 | 0.00 | 130 | 0.03 | 0.0575 | -0.5245 | 0.00 |
| 371 | -0.0297 | 0.0478 | 0.512 | 0.483 | 0.00 | 69 | 0.00 | 0.0626 | -0.2933 | 0.00 |
| 381 | 0.0015 | 0.0591 | 0.509 | 0.510 | 0.00 | 48 | 0.00 | 0.0652 | 0.0360 | 0.00 |
| 391 | -0.0085 | 0.0328 | 0.609 | 0.600 | 0.00 | 39 | 0.00 | 0.1282 | 0.1225 | 0.00 |
| 401 | 0.0009 | 0.0676 | 0.516 | 0.517 | 0.00 | 71 | 0.00 | 0.0643 | -0.2770 | 0.00 |
| 411 | 0.0215 | 0.0730 | 0.486 | 0.508 | 0.00 | 104 | 0.00 | 0.0505 | -0.0018 | 0.00 |
| 421 | -0.0095 | 0.0866 | 0.555 | 0.546 | 0.00 | 78 | 0.00 | 0.0566 | -0.0130 | 0.00 |
| 431 | -0.0017 | 0.0309 | 0.608 | 0.607 | 0.00 | 58 | 0.00 | 0.0524 | 0.0969 | 0.00 |
| 441 | 0.0083 | 0.0590 | 0.495 | 0.503 | 0.00 | 83 | 0.00 | 0.0650 | 0.2816 | 0.00 |
| 451 | 0.0412 | 0.0520 | 0.515 | 0.556 | 0.00 | 125 | 0.03 | 0.0571 | -0.1379 | 0.00 |
| 461 | 0.0605 | 0.1070 | 0.541 | 0.602 | 0.00 | 110 | 0.00 | 0.0618 | -0.2079 | 0.00 |
| 471 | 0.0015 | 0.0342 | 0.503 | 0.504 | 0.00 | 100 | 0.00 | 0.0543 | 0.2249 | 0.00 |
| 481 | 0.0177 | 0.0564 | 0.514 | 0.531 | 0.00 | 55 | 0.00 | 0.0982 | -0.0126 | 0.00 |
| 491 | -0.0323 | 0.0281 | 0.509 | 0.477 | 0.00 | 134 | 0.00 | 0.0404 | 0.0266 | 0.00 |
| 501 | -0.0310 | 0.0428 | 0.518 | 0.487 | 0.00 | 75 | 0.00 | 0.1141 | 0.0426 | 0.00 |
| 511 | -0.0022 | 0.0740 | 0.467 | 0.465 | 0.00 | 72 | 0.00 | 0.1348 | -0.0835 | 0.00 |
| 521 | 0.0610 | 0.1114 | 0.488 | 0.549 | 0.00 | 56 | 0.00 | 0.1031 | -0.1820 | 0.00 |
| 531 | 0.0338 | 0.0666 | 0.520 | 0.553 | 0.00 | 94 | 0.00 | 0.0693 | 0.0571 | 0.00 |
| 541 | 0.0050 | 0.0600 | 0.481 | 0.486 | 0.00 | 164 | 0.06 | 0.0557 | -0.0954 | 0.00 |
| 551 | 0.0246 | 0.1158 | 0.495 | 0.519 | 0.00 | 42 | 0.00 | 0.1176 | -0.1092 | 0.00 |
| 561 | 0.0567 | 0.0747 | 0.470 | 0.527 | 0.00 | 85 | 0.00 | 0.0645 | -0.0982 | 0.00 |
| 571 | 0.0502 | 0.0901 | 0.557 | 0.607 | 0.00 | 185 | 0.06 | 0.0981 | -0.0303 | 0.00 |
| 581 | -0.0027 | 0.0562 | 0.528 | 0.525 | 0.00 | 24 | 0.00 | 0.1076 | -0.1159 | 0.00 |
| 591 | 0.0878 | 0.1042 | 0.525 | 0.613 | 0.00 | 32 | 0.00 | 0.0798 | -0.0704 | 0.00 |
| 600 | 0.0020 | 0.0450 | 0.649 | 0.651 | 0.00 | 93 | 0.03 | 0.0786 | 0.1139 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0178 | 0.0535 | 0.00 | 102 | 0.02 |
| 100 | -0.0095 | 0.0542 | 0.00 | 70 | 0.01 |
| 150 | -0.0023 | 0.0574 | 0.00 | 67 | 0.00 |
| 200 | -0.0012 | 0.0527 | 0.00 | 57 | 0.00 |
| 250 | 0.0032 | 0.0558 | 0.00 | 56 | 0.01 |
| 300 | 0.0050 | 0.0596 | 0.00 | 75 | 0.01 |
| 350 | 0.0056 | 0.0586 | 0.00 | 56 | 0.00 |
| 400 | 0.0066 | 0.0602 | 0.00 | 62 | 0.01 |
| 450 | 0.0132 | 0.0682 | 0.00 | 109 | 0.02 |
| 500 | 0.0230 | 0.0758 | 0.00 | 106 | 0.01 |
| 550 | 0.0145 | 0.0691 | 0.00 | 88 | 0.01 |
| 600 | 0.0183 | 0.0682 | 0.00 | 64 | 0.01 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.454

**Untrained** (reward +0.0171): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We can look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and the availability of food in its environment. Some snakes are also known to eat plants, but this is not a common part of their diet.

**Trained** (reward +0.0053): The reptile in the image is a rattlesnake. Rattlesnakes are venomous snakes that feed on a variety of prey, including small mammals, birds, reptiles, and insects. They are known for their distinctive rattle at the end of their tail, which is used to warn potential predators of their presence.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.412

**Untrained** (reward +0.1346): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.1280): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was built in 1987.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.394

**Untrained** (reward +0.1284): The museum in the image is the New Museum, located at 205 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1279): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, United States. The museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.518

**Untrained** (reward +0.2124): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3543): The museum in question is the Semper Gallery, located in Dresden, Germany. The Semper Gallery was designed by Gottfried Semper, a German architect and designer.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0478) on _Where is the rusty brown on this bird?_
  Answer: The rusty brown appears on the bird's wings. The essential problem in the question is to identify what part of a bird, specifically a bird's body, shows rusted brown coloration, based solely on the background scenery of a tree. To address this, we need to consider possible part of a bird (such as wings or feet) that could show rusted brown coloration in a wood background. Considering the dimensions of the bird and typical parts not likely to show rusted brown, the wings are more likely to show rusted brown color. Therefore, the relevant document needed to answer the question is a stat…

- **step 1, worst** (reward -0.1232) on _What is another name for this butterfly?_
  According to my research, there are two well-known name for this butterfly called "Monarch Butterfly" and "Dynamic Caller." In the picture, the butterfly's color includes orange, black, and brown, and it appears on the ground.

- **step 600, best** (reward +0.1650) on _Who is often seen crossing this bridge in films, news and documentaries?_
  This bridge is the London Bridge, and it is often seen crossing this bridge in films, news and documentaries.

- **step 600, worst** (reward -0.0864) on _How long ago was this plant redefined as a species?_
  This question is about the reclassification of the plant's rank. The plant mentioned in this image is "Malacothamnus fasciculatus", also known as the silvery white right-of-way or silverつつled. Based on the image that you provided, I am assuming you saw this species listed after科科 and before Trochodendraceae and Agavaceae".
