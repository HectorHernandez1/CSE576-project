# GRPO run `3b_full_evqa_noans_b04`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (append mode); 16 rollouts per question, lr 1e-06, KL beta 0.04, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0422 at step 1 to -0.0097 at step 300; reward_std at the end 0.0379.
- Dev reward: -0.0206 at the first eval, best -0.0092 at step 300.
- At the end: kl 0.0470, mean completion length 58 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0422 | 0.0410 | 0.662 | 0.620 | 0.00 | 87 | 0.00 | 0.0002 | 0.1763 | 0.00 |
| 2 | -0.0291 | 0.0337 | 0.584 | 0.555 | 0.00 | 95 | 0.00 | 0.0008 | -0.0126 | 0.00 |
| 3 | -0.0570 | 0.0494 | 0.563 | 0.506 | 0.00 | 74 | 0.00 | 0.0010 | -0.0370 | 0.00 |
| 4 | -0.0129 | 0.0396 | 0.557 | 0.544 | 0.00 | 91 | 0.00 | 0.0009 | -0.0513 | 0.00 |
| 5 | -0.0350 | 0.0326 | 0.612 | 0.577 | 0.00 | 99 | 0.00 | 0.0010 | -0.0824 | 0.00 |
| 11 | -0.0210 | 0.0258 | 0.658 | 0.637 | 0.00 | 90 | 0.00 | 0.0029 | 0.2343 | 0.00 |
| 21 | -0.0465 | 0.0435 | 0.597 | 0.550 | 0.00 | 79 | 0.03 | 0.0025 | 0.0631 | 0.00 |
| 31 | -0.0283 | 0.0245 | 0.520 | 0.492 | 0.00 | 49 | 0.00 | 0.0033 | -0.0405 | 0.00 |
| 41 | -0.0309 | 0.0284 | 0.485 | 0.454 | 0.00 | 44 | 0.00 | 0.0117 | -0.1162 | 0.00 |
| 51 | -0.0179 | 0.0345 | 0.433 | 0.415 | 0.00 | 46 | 0.00 | 0.0184 | 0.0245 | 0.00 |
| 61 | -0.0325 | 0.0260 | 0.485 | 0.453 | 0.00 | 64 | 0.00 | 0.0239 | -0.0534 | 0.00 |
| 71 | -0.0246 | 0.0294 | 0.394 | 0.370 | 0.00 | 116 | 0.06 | 0.0362 | 0.0229 | 0.00 |
| 81 | -0.0230 | 0.0286 | 0.505 | 0.482 | 0.00 | 54 | 0.00 | 0.0428 | 0.2096 | 0.00 |
| 91 | -0.0038 | 0.0684 | 0.533 | 0.529 | 0.00 | 42 | 0.00 | 0.0214 | -0.1136 | 0.00 |
| 101 | -0.0122 | 0.0195 | 0.503 | 0.491 | 0.00 | 60 | 0.00 | 0.0341 | 0.0324 | 0.00 |
| 111 | 0.0006 | 0.0753 | 0.486 | 0.486 | 0.00 | 66 | 0.00 | 0.0291 | 0.0980 | 0.00 |
| 121 | -0.0234 | 0.0291 | 0.494 | 0.470 | 0.00 | 55 | 0.00 | 0.0476 | -0.0204 | 0.00 |
| 131 | -0.0212 | 0.0339 | 0.619 | 0.598 | 0.00 | 70 | 0.00 | 0.0344 | 0.1931 | 0.00 |
| 141 | -0.0263 | 0.0401 | 0.561 | 0.535 | 0.00 | 48 | 0.00 | 0.0625 | 0.0076 | 0.00 |
| 151 | -0.0304 | 0.0273 | 0.537 | 0.506 | 0.00 | 33 | 0.00 | 0.0720 | 0.0346 | 0.00 |
| 161 | -0.0076 | 0.0711 | 0.518 | 0.510 | 0.00 | 43 | 0.00 | 0.0830 | -0.0923 | 0.00 |
| 171 | -0.0073 | 0.0518 | 0.586 | 0.578 | 0.00 | 57 | 0.00 | 0.1074 | 0.1441 | 0.00 |
| 181 | -0.0264 | 0.0259 | 0.497 | 0.470 | 0.00 | 47 | 0.00 | 0.0641 | -0.1793 | 0.00 |
| 191 | -0.0147 | 0.0506 | 0.550 | 0.535 | 0.00 | 70 | 0.00 | 0.0563 | 0.1937 | 0.00 |
| 201 | -0.0213 | 0.0445 | 0.553 | 0.532 | 0.00 | 94 | 0.00 | 0.0439 | 0.2571 | 0.00 |
| 211 | -0.0255 | 0.0397 | 0.620 | 0.594 | 0.00 | 50 | 0.00 | 0.0499 | -0.3011 | 0.00 |
| 221 | -0.0112 | 0.0298 | 0.604 | 0.593 | 0.00 | 75 | 0.00 | 0.0505 | 0.1036 | 0.00 |
| 231 | -0.0160 | 0.0388 | 0.531 | 0.515 | 0.00 | 73 | 0.00 | 0.0489 | -0.1149 | 0.00 |
| 241 | -0.0143 | 0.0268 | 0.593 | 0.579 | 0.00 | 57 | 0.00 | 0.0966 | -0.0850 | 0.00 |
| 251 | -0.0174 | 0.0467 | 0.512 | 0.495 | 0.00 | 90 | 0.03 | 0.0399 | -0.1970 | 0.00 |
| 261 | -0.0135 | 0.0529 | 0.540 | 0.526 | 0.00 | 66 | 0.00 | 0.0428 | -0.0349 | 0.00 |
| 271 | -0.0295 | 0.0407 | 0.555 | 0.526 | 0.00 | 100 | 0.00 | 0.0269 | -0.0036 | 0.00 |
| 281 | -0.0261 | 0.0411 | 0.546 | 0.520 | 0.00 | 56 | 0.00 | 0.0375 | -0.0593 | 0.00 |
| 291 | -0.0189 | 0.0330 | 0.458 | 0.439 | 0.00 | 70 | 0.00 | 0.0500 | 0.0573 | 0.00 |
| 300 | -0.0097 | 0.0379 | 0.618 | 0.608 | 0.00 | 58 | 0.00 | 0.0470 | 0.0919 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0206 | 0.0491 | 0.00 | 66 | 0.00 |
| 100 | -0.0207 | 0.0423 | 0.00 | 68 | 0.00 |
| 150 | -0.0118 | 0.0483 | 0.00 | 37 | 0.00 |
| 200 | -0.0125 | 0.0450 | 0.00 | 62 | 0.00 |
| 250 | -0.0094 | 0.0434 | 0.00 | 55 | 0.00 |
| 300 | -0.0092 | 0.0432 | 0.00 | 55 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0385): (1) The essential problem in the query is that it is asking for information about what a specific type of reptile eats, but the query does not specify which reptile. Therefore, the query is incomplete and lacks the necessary information to provide a specific answer. (2) To answer the question, we need to identify the type of reptile in the image and then find relevant information about its diet. The image shows a rattlesnake, so we need to find information about what rattlesnakes eat.

**Trained** (reward -0.0134): (1) The essential problem in the query is to identify what the reptile in the image eats. (2) To answer this question, I should look for relevant documents that discuss the diet of the reptile in the image.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.1239): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a non-profit institution dedicated to contemporary art.

**Trained** (reward +0.1278): The museum in the image is the New Museum, which was built in 1998.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.1146): The museum in the image is the New Museum, located at 205 1st Avenue, New York, NY 10001, USA. The museum was built in 2007.

**Trained** (reward +0.0113): (1) The essential problem in the query is to find the year the museum was built. (2) To answer this question, I need to find relevant documents that provide information about the museum's construction date.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2428): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page for the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.3454): The museum in question is the Semper Gallery, located in Dresden, Germany. The Semper Gallery is a museum that houses a collection of art and artifacts. The museum was designed by the architect Gottfried Semper.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0371) on _What does this bird eat?_
  The question is about what the bird eats. Relevant information would be places where food sources for the woodpecker may be found. The question cannot be effectively answered through the text and image.

- **step 1, worst** (reward -0.1544) on _What is another name for this moth?_
  To retrieve relevant documents that answer this question, we need to think about the butterfly mentioned in the image provided. Once we identify what the butterfly is, we can search for information on its alternative name. Based on the visual context, this appears to be the الفنان的名为KA煤矿蝴蝶 butterfly. To find supplementary information on it, we should revisit the image to ensure we are not missing crucial details about what the butterfly is. We should also refer to comparable illustrations of this butterfly that may mention its name. Lastly, we should look for expert opinions or announcements …

- **step 300, best** (reward +0.1289) on _Which forces conquered this castle and when?_
  Answer: This castle is called Navahradak Castle sin Dzאנרגיה of Sitin smaly. Rzakryb it ife 1283.-

- **step 300, worst** (reward -0.0649) on _Who founded this monastery?_
  The question presented is "Who founded this monastery?" and requests retrieval of relevant documents. Without additional context, the requested document may not answer this question due to variations in 'this'. Task 1: To provide a solution that involves reasoning about the question. Task 2: To determine the writer and create a plausible solution regarding the document.
