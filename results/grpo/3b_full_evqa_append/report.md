# GRPO run `3b_full_evqa_append`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0214 at step 1 to -0.0071 at step 300; reward_std at the end 0.0316.
- Dev reward: -0.0030 at the first eval, best 0.0185 at step 300.
- At the end: kl 0.5901, mean completion length 26 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0214 | 0.0505 | 0.662 | 0.641 | 0.00 | 70 | 0.00 | 0.0002 | 0.0736 | 0.00 |
| 2 | -0.0268 | 0.0314 | 0.584 | 0.557 | 0.00 | 155 | 0.03 | 0.0008 | -0.0603 | 0.00 |
| 3 | -0.0250 | 0.0444 | 0.563 | 0.538 | 0.00 | 82 | 0.00 | 0.0009 | -0.0172 | 0.00 |
| 4 | -0.0154 | 0.0425 | 0.557 | 0.541 | 0.00 | 134 | 0.00 | 0.0009 | -0.0475 | 0.00 |
| 5 | -0.0292 | 0.0403 | 0.612 | 0.583 | 0.00 | 93 | 0.00 | 0.0012 | -0.0035 | 0.00 |
| 11 | -0.0254 | 0.0345 | 0.658 | 0.632 | 0.00 | 145 | 0.00 | 0.0070 | -0.0035 | 0.00 |
| 21 | -0.0474 | 0.0373 | 0.597 | 0.549 | 0.00 | 87 | 0.00 | 0.0037 | 0.0858 | 0.00 |
| 31 | -0.0140 | 0.0234 | 0.520 | 0.506 | 0.00 | 102 | 0.00 | 0.0134 | 0.0216 | 0.00 |
| 41 | -0.0358 | 0.0368 | 0.485 | 0.449 | 0.00 | 52 | 0.00 | 0.0529 | 0.2276 | 0.00 |
| 51 | -0.0170 | 0.0328 | 0.433 | 0.416 | 0.00 | 21 | 0.00 | 0.1951 | 0.0886 | 0.00 |
| 61 | -0.0245 | 0.0469 | 0.485 | 0.461 | 0.00 | 30 | 0.00 | 0.1513 | -0.0768 | 0.00 |
| 71 | -0.0102 | 0.0308 | 0.394 | 0.384 | 0.00 | 57 | 0.00 | 0.2122 | 0.1100 | 0.00 |
| 81 | 0.0202 | 0.0675 | 0.505 | 0.525 | 0.00 | 46 | 0.00 | 0.2135 | -0.1960 | 0.00 |
| 91 | 0.0773 | 0.0861 | 0.533 | 0.610 | 0.00 | 46 | 0.00 | 0.3540 | -0.5355 | 0.00 |
| 101 | 0.0042 | 0.0609 | 0.503 | 0.507 | 0.00 | 25 | 0.00 | 0.2796 | -0.0560 | 0.00 |
| 111 | 0.0275 | 0.0566 | 0.486 | 0.513 | 0.00 | 19 | 0.00 | 0.3477 | -0.0179 | 0.00 |
| 121 | 0.0043 | 0.0517 | 0.494 | 0.498 | 0.00 | 36 | 0.00 | 0.3387 | 0.0017 | 0.00 |
| 131 | -0.0112 | 0.0401 | 0.619 | 0.608 | 0.00 | 75 | 0.03 | 0.1479 | 0.0721 | 0.00 |
| 141 | -0.0146 | 0.0364 | 0.561 | 0.547 | 0.00 | 39 | 0.00 | 0.2321 | -0.1438 | 0.00 |
| 151 | -0.0105 | 0.0461 | 0.537 | 0.526 | 0.00 | 24 | 0.00 | 0.2865 | -0.8898 | 0.00 |
| 161 | 0.0067 | 0.0610 | 0.518 | 0.525 | 0.00 | 56 | 0.00 | 0.1924 | 0.1960 | 0.00 |
| 171 | 0.0278 | 0.0350 | 0.586 | 0.613 | 0.00 | 17 | 0.00 | 0.3361 | -0.2186 | 0.00 |
| 181 | -0.0164 | 0.0291 | 0.497 | 0.480 | 0.00 | 15 | 0.00 | 0.4487 | -0.1086 | 0.00 |
| 191 | -0.0026 | 0.0304 | 0.550 | 0.547 | 0.00 | 36 | 0.00 | 0.2370 | 0.0118 | 0.00 |
| 201 | 0.0092 | 0.0258 | 0.553 | 0.562 | 0.00 | 13 | 0.00 | 0.5629 | 0.1634 | 0.00 |
| 211 | 0.0225 | 0.0760 | 0.620 | 0.642 | 0.00 | 10 | 0.00 | 1.1352 | -0.1206 | 0.00 |
| 221 | 0.0104 | 0.0353 | 0.604 | 0.615 | 0.00 | 13 | 0.00 | 1.1369 | -0.1768 | 0.00 |
| 231 | 0.0052 | 0.0320 | 0.531 | 0.536 | 0.00 | 17 | 0.00 | 0.4124 | 1.0608 | 0.00 |
| 241 | 0.0073 | 0.0159 | 0.593 | 0.600 | 0.00 | 15 | 0.00 | 0.8605 | 0.0061 | 0.00 |
| 251 | -0.0110 | 0.0163 | 0.512 | 0.501 | 0.00 | 11 | 0.00 | 1.1271 | 0.2144 | 0.00 |
| 261 | 0.0191 | 0.0697 | 0.540 | 0.559 | 0.00 | 23 | 0.00 | 0.5950 | -0.0105 | 0.00 |
| 271 | 0.0068 | 0.0222 | 0.555 | 0.562 | 0.00 | 16 | 0.00 | 0.5330 | -0.0135 | 0.00 |
| 281 | -0.0418 | 0.0513 | 0.546 | 0.504 | 0.00 | 68 | 0.00 | 0.2633 | 0.0790 | 0.00 |
| 291 | -0.0170 | 0.0409 | 0.458 | 0.441 | 0.00 | 90 | 0.00 | 0.2125 | 0.0017 | 0.00 |
| 300 | -0.0071 | 0.0316 | 0.618 | 0.611 | 0.00 | 26 | 0.00 | 0.5901 | -0.1618 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0030 | 0.0532 | 0.00 | 42 | 0.01 |
| 100 | 0.0046 | 0.0509 | 0.00 | 27 | 0.00 |
| 150 | 0.0053 | 0.0488 | 0.00 | 34 | 0.00 |
| 200 | 0.0034 | 0.0383 | 0.00 | 16 | 0.00 |
| 250 | 0.0077 | 0.0433 | 0.00 | 17 | 0.00 |
| 300 | 0.0185 | 0.0646 | 0.00 | 39 | 0.01 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0010): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We should look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and availability of food in its environment. Some snakes are known to be more carnivorous than others, and some may be more omnivorous.

**Trained** (reward +0.0487): This reptile eats small mammals, birds, lizards, and snakes.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.1177): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1219): The New Art Museum was built in 2004.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.1017): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, USA. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.1350): The New Museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2415): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3294): Sempergalerie, Semper Museum, or Semperbau is a museum building in Dresden, Germany. It is located on the Neumarkt square and is part of the Albertinum complex. The building was designed by Gottfried Semper.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0886) on _What is another name for this moth?_
  Another name for this moth is Lymantria monacha.

- **step 1, worst** (reward -0.0926) on _What is another name for this moth?_
  Explanation: Another name for the moth identified in the image is a "bear遭到," "bear-drtype," "bear-trotte," "bear-trot," "arrowent," or "atpeated." By combining the visual elements with natural knowledge about moths, their many names can be understood. For example, the moth's distinct features, such as the presence of longer and more thin wings as well as more protuberant eye spots, which are characteristic for this species, make it easy to remember and associate it with a bear-type noun. Identifying the moth is subjective mainly based on the differences and variations between specific catego…

- **step 300, best** (reward +0.2261) on _Are the basal leaves of this plant larger or smaller than the leaves on the upper stem?_
  These examples of Cirsium arizonicum have persistent basal leaves, and smaller leaves on upper stems. The leaves appear over the upper stems.

- **step 300, worst** (reward -0.0531) on _Which animals eat this species?_
  This species is commonly known as a daddy long legs spider. It is a common species throughout North America and is often found in and around buildings and in homes . This species gets its name from the fact that its legs are often very long and thin. This species of spider preys upon small insects such as spiders , beetles and ants . They are most often found on walls , ceilings , and in other high places inside buildings . They also commonly build small webbing between desks and chairs and other objects in the house as a part of their hunting technique . They eat usually at night and are act…
