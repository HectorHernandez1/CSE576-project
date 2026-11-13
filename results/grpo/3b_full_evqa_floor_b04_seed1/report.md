# GRPO run `3b_full_evqa_floor_b04_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0513 at step 1 to -0.0324 at step 300; reward_std at the end 0.0346.
- Dev reward: -0.0141 at the first eval, best -0.0073 at step 300.
- At the end: kl 0.0155, mean completion length 237 tokens, clipped ratio 0.09.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0513 | 0.0467 | 0.469 | 0.426 | 0.00 | 75 | 0.00 | 0.0004 | 0.0391 | 0.00 |
| 2 | -0.0064 | 0.0598 | 0.495 | 0.491 | 0.00 | 177 | 0.06 | 0.0007 | 0.0964 | 0.00 |
| 3 | -0.0572 | 0.0490 | 0.542 | 0.493 | 0.00 | 110 | 0.06 | 0.0008 | -0.0278 | 0.00 |
| 4 | -0.0231 | 0.0736 | 0.471 | 0.454 | 0.00 | 142 | 0.03 | 0.0008 | 0.2008 | 0.00 |
| 5 | -0.0464 | 0.0618 | 0.511 | 0.468 | 0.00 | 137 | 0.00 | 0.0010 | -0.0264 | 0.00 |
| 11 | -0.0518 | 0.0398 | 0.525 | 0.478 | 0.00 | 127 | 0.00 | 0.0026 | 0.0379 | 0.00 |
| 21 | -0.0291 | 0.0287 | 0.540 | 0.514 | 0.00 | 149 | 0.00 | 0.0018 | -0.0124 | 0.00 |
| 31 | -0.0074 | 0.0465 | 0.609 | 0.606 | 0.00 | 160 | 0.00 | 0.0033 | -0.0020 | 0.00 |
| 41 | -0.0324 | 0.0300 | 0.510 | 0.479 | 0.00 | 157 | 0.00 | 0.0053 | -0.1420 | 0.00 |
| 51 | -0.0070 | 0.0293 | 0.467 | 0.463 | 0.00 | 183 | 0.03 | 0.0111 | -0.0765 | 0.00 |
| 61 | -0.0201 | 0.0559 | 0.554 | 0.537 | 0.00 | 175 | 0.03 | 0.0096 | -0.2308 | 0.00 |
| 71 | -0.0054 | 0.0691 | 0.459 | 0.457 | 0.00 | 194 | 0.06 | 0.0092 | -0.0115 | 0.00 |
| 81 | -0.0353 | 0.0322 | 0.447 | 0.416 | 0.00 | 152 | 0.06 | 0.0124 | 0.0728 | 0.00 |
| 91 | -0.0496 | 0.0268 | 0.467 | 0.422 | 0.00 | 113 | 0.00 | 0.0106 | 0.0260 | 0.00 |
| 101 | -0.0423 | 0.0309 | 0.538 | 0.501 | 0.00 | 112 | 0.00 | 0.0131 | -0.0726 | 0.00 |
| 111 | -0.0215 | 0.0453 | 0.495 | 0.477 | 0.00 | 147 | 0.00 | 0.0165 | -0.0466 | 0.00 |
| 121 | -0.0607 | 0.0486 | 0.567 | 0.509 | 0.00 | 145 | 0.00 | 0.0108 | -0.2151 | 0.00 |
| 131 | -0.0327 | 0.0711 | 0.445 | 0.416 | 0.00 | 160 | 0.03 | 0.0080 | 0.0289 | 0.00 |
| 141 | -0.0117 | 0.0467 | 0.525 | 0.515 | 0.00 | 198 | 0.06 | 0.0110 | 0.0987 | 0.00 |
| 151 | -0.0202 | 0.0286 | 0.521 | 0.504 | 0.00 | 151 | 0.00 | 0.0112 | -0.0206 | 0.00 |
| 161 | -0.0256 | 0.0478 | 0.407 | 0.383 | 0.00 | 158 | 0.03 | 0.0192 | 0.0737 | 0.00 |
| 171 | -0.0376 | 0.0263 | 0.506 | 0.469 | 0.00 | 187 | 0.03 | 0.0168 | 0.0046 | 0.00 |
| 181 | -0.0408 | 0.0285 | 0.637 | 0.598 | 0.00 | 188 | 0.06 | 0.0123 | 0.0136 | 0.00 |
| 191 | -0.0621 | 0.0393 | 0.583 | 0.523 | 0.00 | 146 | 0.00 | 0.0120 | 0.0686 | 0.00 |
| 201 | -0.0499 | 0.0315 | 0.534 | 0.486 | 0.00 | 161 | 0.00 | 0.0134 | 0.0741 | 0.00 |
| 211 | -0.0070 | 0.0346 | 0.562 | 0.556 | 0.00 | 144 | 0.00 | 0.0193 | 0.1396 | 0.00 |
| 221 | -0.0314 | 0.0357 | 0.495 | 0.466 | 0.00 | 209 | 0.06 | 0.0115 | -0.0727 | 0.00 |
| 231 | -0.0282 | 0.0241 | 0.625 | 0.600 | 0.00 | 166 | 0.03 | 0.0128 | 0.0055 | 0.00 |
| 241 | -0.0265 | 0.0308 | 0.514 | 0.490 | 0.00 | 137 | 0.00 | 0.0153 | -0.1834 | 0.00 |
| 251 | -0.0119 | 0.0335 | 0.455 | 0.447 | 0.00 | 157 | 0.06 | 0.0213 | -0.1032 | 0.00 |
| 261 | 0.0161 | 0.0417 | 0.567 | 0.584 | 0.00 | 222 | 0.06 | 0.0153 | -0.1967 | 0.00 |
| 271 | 0.0186 | 0.0988 | 0.421 | 0.440 | 0.00 | 195 | 0.00 | 0.0156 | 0.0595 | 0.00 |
| 281 | 0.0065 | 0.0510 | 0.578 | 0.587 | 0.00 | 169 | 0.03 | 0.0202 | -0.3362 | 0.00 |
| 291 | -0.0084 | 0.0427 | 0.455 | 0.447 | 0.00 | 198 | 0.00 | 0.0149 | -0.0523 | 0.00 |
| 300 | -0.0324 | 0.0346 | 0.526 | 0.494 | 0.00 | 237 | 0.09 | 0.0155 | 0.1330 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0141 | 0.0559 | 0.00 | 165 | 0.02 |
| 100 | -0.0176 | 0.0537 | 0.00 | 154 | 0.01 |
| 150 | -0.0128 | 0.0597 | 0.00 | 124 | 0.01 |
| 200 | -0.0109 | 0.0575 | 0.00 | 142 | 0.01 |
| 250 | -0.0108 | 0.0632 | 0.00 | 139 | 0.03 |
| 300 | -0.0073 | 0.0582 | 0.00 | 174 | 0.02 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.454

**Untrained** (reward +0.0171): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We can look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and the availability of food in its environment. Some snakes are also known to eat plants, but this is not a common part of their diet.

**Trained** (reward +0.0801): (1) The essential problem in the query is that it asks for information about what a specific reptile eats, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a venomous snake or a non-venomous snake. Therefore, the query is incomplete and cannot be answered based on the image provided. (2) To answer the question, we need to identify the specific reptile in the image and find information about its diet. We can search for images of the snake in the image and look for information about its diet in relevant documents. (3) The answer to the question is that the specific reptile in the image is a rattlesnake. Rattlesnakes are known to eat small mammals, birds, and other reptiles. They also eat insects and other invertebrates.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.412

**Untrained** (reward +0.1346): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward -0.0149): (1) The essential problem in the query is that it asks for the construction date of the museum, but the image provided does not contain any information about the museum's construction date. The image shows a building with a red rose on it, but it does not provide any context or information about the museum. (2) To answer the question, I would need to find relevant documents that provide information about the museum's construction date. These documents could be articles, news reports, or other sources that mention the museum's construction date. (3) Based on the information provided in the image, I cannot determine the construction date of the museum. I would need to search for additional information about the museum to answer the question.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.394

**Untrained** (reward +0.1284): The museum in the image is the New Museum, located at 205 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1798): (1) The essential problem in the query is that it asks for the year the museum was built, but the image provided does not contain any information about the museum's construction date. The image shows the New Museum building in New York City, but it does not provide any historical context or information about its construction. (2) To answer the question, I would need to search for relevant documents that contain information about the New Museum's construction date. This could include historical records, architectural plans, or any other documents that provide details about the museum's construction. (3) Answer: The New Museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.518

**Untrained** (reward +0.2124): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3256): The museum in question is the Semper Gallery, located in Dresden, Germany. The Semper Gallery was designed by Gottfried Semper, a renowned German architect and designer. Semper was a prominent figure in the development of the German Renaissance style, and his design for the Semper Gallery was a significant contribution to the city's architectural landscape. The gallery was completed in 1878 and is now one of the most important museums in Dresden, housing a vast collection of art and artifacts.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0478) on _Where is the rusty brown on this bird?_
  Answer: The rusty brown appears on the bird's wings. The essential problem in the question is to identify what part of a bird, specifically a bird's body, shows rusted brown coloration, based solely on the background scenery of a tree. To address this, we need to consider possible part of a bird (such as wings or feet) that could show rusted brown coloration in a wood background. Considering the dimensions of the bird and typical parts not likely to show rusted brown, the wings are more likely to show rusted brown color. Therefore, the relevant document needed to answer the question is a stat…

- **step 1, worst** (reward -0.1287) on _What is another name for this butterfly?_
  According to my research, there are two well-known name for this butterfly called "Monarch Butterfly" and "Dynamic Caller." In the picture, the butterfly's color includes orange, black, and brown, and it appears on the ground.

- **step 300, best** (reward +0.1338) on _Who is often seen crossing this bridge in films, news and documentaries?_
  (1) The question is asking about a specific bridge, but there is no mention of a bridge in the given image. The bridge in the image is not the same as the one associated with the question. (2) To answer the question, the relevant documents should include information about London's most famous bridge. This includes its location, historical background, and its significance in contemporary culture, such as in films, news, and documentaries. The document should also explain why the bridge is frequently featured in these contexts. (3) The bridge being referred to is the London Bridge, which connec…

- **step 300, worst** (reward -0.2000) on _What does this reptile eat?_
  The text of the instruction asks to consider "tasks related to the.js and files.ts files." Thought: 1. "tasks" may be referring to the header `tasks.js` and `files.ts`, so these files are essential parts of the question. 2. "files" may be referring to the `files` variable in files.ts or a scenario where the file path is relevant. Answer: The essential problem is missing before "tasks related to," and the necessary components to solve it are: - `tasks.js` file - `files.ts` file - `files` variable possible in `files.ts`
