# GRPO run `3b_full_evqa_seed1`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-0.6B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0910 at step 1 to -0.0202 at step 300; reward_std at the end 0.0663.
- Dev reward: -0.0381 at the first eval, best 0.0169 at step 300.
- At the end: kl 0.4037, mean completion length 11 tokens, clipped ratio 0.00.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0910 | 0.1147 | 0.506 | 0.415 | 0.00 | 75 | 0.00 | 0.0004 | 0.0064 | 0.00 |
| 2 | -0.0540 | 0.1003 | 0.569 | 0.515 | 0.00 | 159 | 0.00 | 0.0007 | 0.0156 | 0.00 |
| 3 | -0.1576 | 0.1268 | 0.575 | 0.417 | 0.00 | 95 | 0.03 | 0.0008 | -0.2074 | 0.00 |
| 4 | -0.0706 | 0.0912 | 0.448 | 0.377 | 0.00 | 207 | 0.03 | 0.0007 | 0.1454 | 0.00 |
| 5 | -0.1406 | 0.1179 | 0.576 | 0.436 | 0.00 | 142 | 0.00 | 0.0008 | -0.1002 | 0.00 |
| 11 | -0.0982 | 0.0945 | 0.602 | 0.504 | 0.00 | 145 | 0.03 | 0.0034 | 0.0218 | 0.00 |
| 21 | -0.0561 | 0.0797 | 0.584 | 0.528 | 0.00 | 233 | 0.09 | 0.0055 | -0.1739 | 0.00 |
| 31 | -0.0313 | 0.0590 | 0.654 | 0.622 | 0.00 | 217 | 0.00 | 0.0152 | 0.1299 | 0.00 |
| 41 | -0.0422 | 0.0510 | 0.575 | 0.533 | 0.00 | 207 | 0.00 | 0.0337 | 0.0369 | 0.00 |
| 51 | 0.0005 | 0.0544 | 0.563 | 0.563 | 0.00 | 195 | 0.00 | 0.0355 | 0.0146 | 0.00 |
| 61 | -0.0332 | 0.0741 | 0.597 | 0.563 | 0.00 | 187 | 0.00 | 0.0231 | 0.0083 | 0.00 |
| 71 | -0.0020 | 0.0708 | 0.490 | 0.488 | 0.00 | 160 | 0.03 | 0.0438 | -0.0412 | 0.00 |
| 81 | -0.0910 | 0.0592 | 0.509 | 0.418 | 0.00 | 150 | 0.00 | 0.0457 | 0.1286 | 0.00 |
| 91 | -0.0981 | 0.0559 | 0.496 | 0.397 | 0.00 | 135 | 0.00 | 0.0783 | -0.3104 | 0.00 |
| 101 | -0.0579 | 0.0862 | 0.550 | 0.492 | 0.00 | 98 | 0.00 | 0.2938 | -0.1359 | 0.00 |
| 111 | -0.0534 | 0.0787 | 0.551 | 0.498 | 0.00 | 117 | 0.00 | 0.1069 | 0.1081 | 0.00 |
| 121 | -0.0900 | 0.0508 | 0.538 | 0.448 | 0.00 | 125 | 0.00 | 0.1076 | 0.0272 | 0.00 |
| 131 | -0.0478 | 0.0664 | 0.501 | 0.454 | 0.00 | 149 | 0.03 | 0.0382 | 0.0602 | 0.00 |
| 141 | 0.0080 | 0.0516 | 0.557 | 0.566 | 0.00 | 167 | 0.00 | 0.0531 | 0.0101 | 0.00 |
| 151 | -0.0332 | 0.0404 | 0.532 | 0.499 | 0.00 | 147 | 0.00 | 0.0703 | 0.0688 | 0.00 |
| 161 | -0.0635 | 0.0771 | 0.470 | 0.407 | 0.00 | 107 | 0.00 | 0.0439 | -0.0699 | 0.00 |
| 171 | -0.0515 | 0.0618 | 0.518 | 0.467 | 0.00 | 109 | 0.00 | 0.0776 | 0.0440 | 0.00 |
| 181 | -0.0768 | 0.0526 | 0.643 | 0.566 | 0.00 | 117 | 0.03 | 0.0479 | 0.0528 | 0.00 |
| 191 | -0.0846 | 0.0487 | 0.605 | 0.520 | 0.00 | 59 | 0.00 | 0.1032 | 0.0255 | 0.00 |
| 201 | -0.0436 | 0.0609 | 0.505 | 0.461 | 0.00 | 45 | 0.00 | 0.1725 | 0.4499 | 0.00 |
| 211 | 0.0406 | 0.0576 | 0.550 | 0.591 | 0.00 | 97 | 0.00 | 0.0763 | 0.0599 | 0.00 |
| 221 | -0.0031 | 0.0865 | 0.514 | 0.511 | 0.00 | 34 | 0.00 | 0.2256 | 0.1480 | 0.00 |
| 231 | -0.0688 | 0.0699 | 0.676 | 0.607 | 0.00 | 18 | 0.00 | 0.3508 | 0.0392 | 0.00 |
| 241 | -0.0230 | 0.0267 | 0.510 | 0.487 | 0.00 | 18 | 0.00 | 0.2754 | -0.1540 | 0.00 |
| 251 | -0.0008 | 0.0341 | 0.599 | 0.598 | 0.00 | 21 | 0.00 | 0.2650 | 0.0327 | 0.00 |
| 261 | 0.0307 | 0.0227 | 0.617 | 0.648 | 0.00 | 16 | 0.00 | 0.3010 | 0.2169 | 0.00 |
| 271 | 0.0060 | 0.0203 | 0.532 | 0.538 | 0.00 | 14 | 0.00 | 0.3869 | -0.0717 | 0.00 |
| 281 | 0.0680 | 0.0408 | 0.577 | 0.645 | 0.00 | 11 | 0.00 | 0.4117 | -0.1002 | 0.00 |
| 291 | -0.0578 | 0.0637 | 0.536 | 0.479 | 0.00 | 11 | 0.00 | 0.5902 | -0.2054 | 0.00 |
| 300 | -0.0202 | 0.0663 | 0.606 | 0.586 | 0.00 | 11 | 0.00 | 0.4037 | -0.0707 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0381 | 0.0773 | 0.00 | 215 | 0.01 |
| 100 | -0.0305 | 0.0851 | 0.00 | 123 | 0.01 |
| 150 | -0.0262 | 0.0846 | 0.00 | 136 | 0.02 |
| 200 | -0.0038 | 0.0849 | 0.00 | 54 | 0.00 |
| 250 | 0.0103 | 0.0847 | 0.00 | 15 | 0.00 |
| 300 | 0.0169 | 0.0804 | 0.00 | 15 | 0.00 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### evqa-EVQA_100

**Question:** [Image 1: The image depicts a desert scene with a snake coiled in a defensive position. The snake is primarily brown with lighter markings, and it is resting on a rocky surface. The surrounding environment is dry and arid, with sparse vegetation and rocky ground. The snake appears to be in a defensive posture, with its body coiled and its head raised, possibly to alert predators or to protect itself from potential threats. The background includes some small plants and shrubs, typical of a desert landscape.] What does this reptile eat?

**Caption query score (base_cos):** 0.591

**Untrained** (reward -0.0032): (1) The essential problem in the query is that it asks about the diet of a reptile, but the image provided does not show a reptile. The image shows a snake, but it is not clear if it is a reptile or an amphibian. Therefore, the query is not specific enough to answer the question. (2) To answer the question, we need to find relevant documents that provide information about the diet of snakes. We should look for documents that discuss the feeding habits of snakes, their prey, and the types of animals they consume. (3) The answer to the question is that snakes are carnivorous animals and their diet consists of a variety of prey, including small mammals, birds, fish, insects, and other reptiles. The specific prey of a snake depends on its size, habitat, and availability of food in its environment. Some snakes are known to be more carnivorous than others, and some may be more omnivorous.

**Trained** (reward +0.1460): This reptile eats small mammals, birds, and lizards.

### evqa-EVQA_1040

**Question:** [Image 1: The image depicts a modern, multi-story building with a distinctive architectural design. The building has a series of rectangular, gray panels that create a grid-like pattern. The structure appears to be part of a larger complex, as there are additional buildings visible in the background. The facade of the building features a large, prominent red rose sculpture on a pole, adding a unique and artistic element to the otherwise utilitarian design. The building is situated in an urban setting, with a traffic light visible in the foreground and other commercial establishments nearby. T…

**Caption query score (base_cos):** 0.474

**Untrained** (reward +0.2119): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001. The New Museum was founded in 1987 and is a contemporary art museum in New York City.

**Trained** (reward +0.1973): The New Art Museum was built in 2010.

### evqa-EVQA_1044

**Question:** [Image 1: The image depicts a modern architectural structure, likely a museum or cultural center, characterized by its distinctive, geometric design. The building features a series of vertical and horizontal panels, creating a visually striking appearance. The facade is predominantly gray, with a pattern that gives it a textured, almost abstract look. At the top of the building, there is a large, colorful, abstract sculpture or installation that adds a vibrant contrast to the otherwise neutral tones of the structure. The sculpture appears to be a rainbow-colored arch or ribbon, which could sy…

**Caption query score (base_cos):** 0.469

**Untrained** (reward +0.2207): The museum in the image is the New Museum, located at 200 1st Avenue, New York, NY 10001, USA. The New Museum was founded in 1987 and is a contemporary art museum.

**Trained** (reward +0.2739): The New Museum was built in 2007.

### evqa-EVQA_1046

**Question:** [Image 1: The image depicts a large, historic building with a grand architectural style, characterized by a series of evenly spaced windows and a central dome or cupola. The building appears to be made of stone or brick, and it is situated on a wide, paved square. The sky is overcast, suggesting a cloudy day. In the foreground, there are several people walking or standing, indicating that the building is likely a popular tourist attraction or a significant public space. The building's design and the presence of people suggest it could be a museum, a historical landmark, or a government buildi…

**Caption query score (base_cos):** 0.514

**Untrained** (reward +0.2377): The query is asking for the designer of the Semper Museum. The relevant document is the Wikipedia page on the Semper Museum, which states that the museum was designed by Gottfried Semper.

**Trained** (reward +0.2757): The Semper Museum was designed by Gottfried Semper.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0825) on _Where is the rusty brown on this bird?_
  In image1, the rusty brown color is observed on the underside of the bird.

- **step 1, worst** (reward -0.3346) on _What is another name for this butterfly?_
  We cannot answer the question as you haven't asked a question.

- **step 300, best** (reward +0.2515) on _Who is often seen crossing this bridge in films, news and documentaries?_
  London Bridge is often seen crossing this bridge in films, news, and documentaries.

- **step 300, worst** (reward -0.1100) on _How long ago was this plant redefined as a species?_
  The plant was redefined as a species about 50 years ago.
