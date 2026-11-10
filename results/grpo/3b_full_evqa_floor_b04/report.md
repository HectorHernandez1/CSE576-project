# GRPO run `3b_full_evqa_floor_b04`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0165 at step 1 to -0.0173 at step 300; reward_std at the end 0.0328.
- Dev reward: -0.0168 at the first eval, best -0.0102 at step 100.
- At the end: kl 0.0165, mean completion length 182 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0165 | 0.0632 | 0.570 | 0.561 | 0.00 | 70 | 0.00 | 0.0002 | 0.0430 | 0.00 |
| 2 | -0.0147 | 0.0332 | 0.422 | 0.414 | 0.00 | 102 | 0.00 | 0.0009 | 0.1132 | 0.00 |
| 3 | -0.0195 | 0.0449 | 0.525 | 0.512 | 0.00 | 79 | 0.00 | 0.0008 | -0.0629 | 0.00 |
| 4 | -0.0106 | 0.0398 | 0.482 | 0.476 | 0.00 | 139 | 0.00 | 0.0008 | 0.0555 | 0.00 |
| 5 | -0.0316 | 0.0404 | 0.568 | 0.543 | 0.00 | 103 | 0.00 | 0.0009 | -0.2372 | 0.00 |
| 11 | -0.0193 | 0.0246 | 0.624 | 0.611 | 0.00 | 144 | 0.03 | 0.0013 | -0.0790 | 0.00 |
| 21 | -0.0521 | 0.0341 | 0.561 | 0.517 | 0.00 | 103 | 0.00 | 0.0017 | 0.1156 | 0.00 |
| 31 | -0.0135 | 0.0264 | 0.478 | 0.469 | 0.00 | 88 | 0.00 | 0.0098 | 0.1112 | 0.00 |
| 41 | -0.0352 | 0.0415 | 0.443 | 0.412 | 0.00 | 132 | 0.03 | 0.0044 | -0.0484 | 0.00 |
| 51 | -0.0251 | 0.0398 | 0.366 | 0.349 | 0.00 | 95 | 0.00 | 0.0063 | -0.1250 | 0.00 |
| 61 | -0.0410 | 0.0468 | 0.496 | 0.460 | 0.00 | 134 | 0.00 | 0.0072 | -0.0187 | 0.00 |
| 71 | -0.0234 | 0.0300 | 0.303 | 0.283 | 0.00 | 203 | 0.09 | 0.0057 | -0.0270 | 0.00 |
| 81 | -0.0285 | 0.0495 | 0.493 | 0.468 | 0.00 | 127 | 0.00 | 0.0168 | -0.0551 | 0.00 |
| 91 | 0.0197 | 0.0826 | 0.478 | 0.503 | 0.00 | 93 | 0.00 | 0.0175 | -0.2641 | 0.00 |
| 101 | -0.0256 | 0.0368 | 0.520 | 0.497 | 0.00 | 119 | 0.00 | 0.0190 | -0.1132 | 0.00 |
| 111 | 0.0275 | 0.0822 | 0.505 | 0.534 | 0.00 | 138 | 0.03 | 0.0146 | -0.0263 | 0.00 |
| 121 | -0.0198 | 0.0443 | 0.501 | 0.484 | 0.00 | 142 | 0.00 | 0.0207 | 0.0048 | 0.00 |
| 131 | -0.0082 | 0.0427 | 0.596 | 0.588 | 0.00 | 219 | 0.03 | 0.0096 | -0.1022 | 0.00 |
| 141 | -0.0254 | 0.0422 | 0.475 | 0.450 | 0.00 | 184 | 0.03 | 0.0152 | 0.0317 | 0.00 |
| 151 | -0.0445 | 0.0293 | 0.476 | 0.433 | 0.00 | 180 | 0.00 | 0.0109 | 0.2459 | 0.00 |
| 161 | -0.0190 | 0.0783 | 0.516 | 0.499 | 0.00 | 185 | 0.03 | 0.0123 | -0.1410 | 0.00 |
| 171 | -0.0053 | 0.0471 | 0.564 | 0.564 | 0.00 | 121 | 0.00 | 0.0154 | -0.2462 | 0.00 |
| 181 | -0.0418 | 0.0452 | 0.493 | 0.456 | 0.00 | 147 | 0.06 | 0.0372 | 0.1630 | 0.00 |
| 191 | -0.0053 | 0.0490 | 0.487 | 0.483 | 0.00 | 216 | 0.06 | 0.0113 | -0.1136 | 0.00 |
| 201 | -0.0169 | 0.0225 | 0.404 | 0.389 | 0.00 | 163 | 0.03 | 0.0281 | 0.0116 | 0.00 |
| 211 | -0.0256 | 0.0526 | 0.594 | 0.570 | 0.00 | 151 | 0.00 | 0.0130 | 0.0431 | 0.00 |
| 221 | -0.0133 | 0.0368 | 0.599 | 0.589 | 0.00 | 159 | 0.00 | 0.0143 | -0.1083 | 0.00 |
| 231 | -0.0275 | 0.0554 | 0.472 | 0.447 | 0.00 | 143 | 0.03 | 0.0131 | -0.0008 | 0.00 |
| 241 | -0.0370 | 0.0311 | 0.518 | 0.485 | 0.00 | 104 | 0.00 | 0.0136 | -0.0925 | 0.00 |
| 251 | -0.0192 | 0.0275 | 0.449 | 0.433 | 0.00 | 169 | 0.06 | 0.0149 | -0.0528 | 0.00 |
| 261 | -0.0210 | 0.0550 | 0.495 | 0.478 | 0.00 | 130 | 0.00 | 0.0170 | 0.0736 | 0.00 |
| 271 | -0.0291 | 0.0278 | 0.516 | 0.490 | 0.00 | 132 | 0.00 | 0.0195 | 0.1175 | 0.00 |
| 281 | -0.0261 | 0.0369 | 0.598 | 0.578 | 0.00 | 141 | 0.03 | 0.0100 | -0.0720 | 0.00 |
| 291 | -0.0293 | 0.0310 | 0.563 | 0.540 | 0.00 | 103 | 0.00 | 0.0155 | 0.0349 | 0.00 |
| 300 | -0.0173 | 0.0328 | 0.603 | 0.586 | 0.00 | 182 | 0.00 | 0.0165 | -0.2365 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0168 | 0.0543 | 0.00 | 109 | 0.01 |
| 100 | -0.0102 | 0.0597 | 0.00 | 115 | 0.01 |
| 150 | -0.0122 | 0.0555 | 0.00 | 173 | 0.02 |
| 200 | -0.0128 | 0.0599 | 0.00 | 152 | 0.02 |
| 250 | -0.0109 | 0.0579 | 0.00 | 140 | 0.02 |
| 300 | -0.0102 | 0.0558 | 0.00 | 145 | 0.01 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.454

**Untrained** (reward +0.0171): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We can look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and the availability of food in its environment. Some snakes are also known to eat plants, but this is not a common part of their diet.

**Trained** (reward +0.0650): (1) The essential problem in the query is that it is asking about the diet of a specific reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a rattlesnake or another type of snake. Therefore, the query is incomplete and requires more information to be answered accurately. (2) To answer the question, we need to identify the type of snake in the image and then find relevant documents that provide information about its diet. We can use the image to identify the type of snake and then search for documents that mention the diet of that specific snake. (3) The answer to the question is that the type of snake in the image is a rattlesnake. The rattlesnake is a venomous snake that is known to eat a variety of prey, including small mammals, birds, and reptiles. The specific diet of a rattlesnake can vary depending on the species and the …

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.412

**Untrained** (reward +0.1346): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.1331): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.394

**Untrained** (reward +0.1284): The museum in the image is the New Museum, located at 205 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1475): (1) The query asks for the date when the museum was built, but it does not specify which museum is being referred to. The museum in the image is the New Museum, but the query does not mention this. Therefore, the query is incomplete and lacks the necessary information to answer the question. (2) To answer the question, I need to find relevant documents that provide information about the construction date of the New Museum. These documents could be historical records, architectural plans, or news articles about the museum's construction. (3) The New Museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.518

**Untrained** (reward +0.2124): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.2759): The query asks for the designer of the Semper Museum, which is a museum located in Dresden, Germany. To answer this question, I need to find relevant information about the Semper Museum and its designer. Step 1: Identify the essential problem in the query above. The query is asking for the designer of the Semper Museum, which is a specific museum in Dresden, Germany. Step 2: Think step by step to reason about what should be included in the relevant documents. To answer this question, I need to find information about the Semper Museum and its designer. This information can be found in historical records, architectural databases, or museum websites. Step 3: Draft an answer. The Semper Museum was designed by Gottfried Semper, a German architect and designer. Gottfried Semper was a prominent figure in the development of the German Renaissance style and is known for his work on the Semper Mu…

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.1343) on _What is another name for this moth?_
  The moth in the image is referred to as a Lymantria monacha.

- **step 1, worst** (reward -0.1023) on _What is another name for this moth?_
  mot комлпка

- **step 300, best** (reward +0.1189) on _Which forces conquered this castle and when?_
  I will first read through the facts provided in the image and then formulate an answer in a step-wise manner according to the instructions given below. 1. Identify the essential problem in the query above (text and image(s)). - The query says there are no documents available, which suggests we need to rephrase the question to make it clear that we're looking for information about who conquered this castle. 2. Think step by step to reason about what should be included in the relevant documents. - If we don't have specific references to any documents, we will assume that there's no clear inform…

- **step 300, worst** (reward -0.0759) on _Are the basal leaves of this plant larger or smaller than the leaves on the upper stem?_
  The essential problem in the query is the incorrect comparison of the leaf sizes on the basal versus the upper stem of the plant. The query suggests that the basal leaves are larger than the leaves on the upper stem, which is not the typical comparative information provided in plant biology documentation. To answer the question accurately, we need to understand the typical evolutionary patterns in the growth zones of a plant. In most plants, the leaves on the upper stem tend to be smaller than those on the lower part of the stem. This characteristic is due to the mechanism of photosynthesis o…
