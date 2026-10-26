# GRPO run `3b_full_r8b`

Policy Qwen/Qwen2.5-VL-3B-Instruct with all weights trained (full fine-tuning, adafactor); reward = cosine gain over the caption query under Qwen/Qwen3-Embedding-8B (rewrite mode); 16 rollouts per question, lr 1e-06, KL beta 0.008, 500 completion tokens, 300 steps of 32 rollouts.

## Summary

- Train reward (group mean) went from -0.0971 at step 1 to -0.1474 at step 300; reward_std at the end 0.0528.
- Dev reward: -0.0786 at the first eval, best -0.0407 at step 300.
- At the end: kl 0.0443, mean completion length 268 tokens, clipped ratio 0.28.

## Curves

![curves](curves.png)

## Training metrics (first steps, every 10, last)

| step | reward | reward_std | base_cos | rewrite_cos | empty | len | clipped | kl | loss | zero_std |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0971 | 0.0981 | 0.613 | 0.544 | 0.00 | 324 | 0.22 | 0.0004 | -0.0453 | 0.00 |
| 2 | -0.1148 | 0.0738 | 0.778 | 0.695 | 0.00 | 357 | 0.44 | 0.0011 | -0.0279 | 0.00 |
| 3 | -0.1109 | 0.1361 | 0.491 | 0.414 | 0.00 | 377 | 0.50 | 0.0006 | 0.1591 | 0.00 |
| 4 | -0.1414 | 0.1025 | 0.771 | 0.668 | 0.00 | 406 | 0.56 | 0.0007 | -0.0219 | 0.00 |
| 5 | -0.0634 | 0.1361 | 0.617 | 0.569 | 0.00 | 223 | 0.06 | 0.0007 | -0.0703 | 0.00 |
| 11 | -0.0528 | 0.0507 | 0.456 | 0.431 | 0.00 | 335 | 0.25 | 0.0010 | -0.0225 | 0.00 |
| 21 | -0.1360 | 0.0566 | 0.811 | 0.719 | 0.00 | 446 | 0.66 | 0.0009 | -0.0289 | 0.00 |
| 31 | -0.0595 | 0.0809 | 0.779 | 0.755 | 0.00 | 386 | 0.41 | 0.0018 | -0.0202 | 0.00 |
| 41 | -0.0978 | 0.0991 | 0.634 | 0.556 | 0.00 | 253 | 0.16 | 0.0023 | -0.0111 | 0.00 |
| 51 | -0.0888 | 0.0469 | 0.700 | 0.644 | 0.00 | 359 | 0.38 | 0.0026 | -0.0251 | 0.00 |
| 61 | -0.1266 | 0.0562 | 0.700 | 0.618 | 0.00 | 455 | 0.66 | 0.0023 | 0.0293 | 0.00 |
| 71 | -0.0847 | 0.0432 | 0.443 | 0.396 | 0.00 | 404 | 0.53 | 0.0035 | -0.0908 | 0.00 |
| 81 | -0.0923 | 0.0992 | 0.485 | 0.431 | 0.00 | 405 | 0.56 | 0.0065 | -0.0855 | 0.00 |
| 91 | -0.1827 | 0.1032 | 0.691 | 0.520 | 0.00 | 201 | 0.03 | 0.0186 | 0.0228 | 0.00 |
| 101 | -0.1000 | 0.0616 | 0.714 | 0.628 | 0.00 | 224 | 0.06 | 0.0402 | 0.1169 | 0.00 |
| 111 | -0.0073 | 0.0777 | 0.582 | 0.591 | 0.00 | 240 | 0.09 | 0.0216 | -0.0282 | 0.00 |
| 121 | -0.0578 | 0.1003 | 0.555 | 0.524 | 0.00 | 320 | 0.09 | 0.0327 | -0.0015 | 0.00 |
| 131 | -0.0681 | 0.0401 | 0.656 | 0.621 | 0.00 | 373 | 0.25 | 0.0126 | 0.0511 | 0.00 |
| 141 | -0.0839 | 0.0993 | 0.680 | 0.609 | 0.00 | 218 | 0.00 | 0.0624 | -0.0283 | 0.00 |
| 151 | -0.0953 | 0.0675 | 0.759 | 0.686 | 0.00 | 284 | 0.16 | 0.0205 | -0.1167 | 0.00 |
| 161 | -0.0860 | 0.0487 | 0.703 | 0.641 | 0.00 | 308 | 0.00 | 0.0186 | 0.0155 | 0.00 |
| 171 | -0.0300 | 0.0458 | 0.736 | 0.722 | 0.00 | 243 | 0.00 | 0.0367 | -0.0241 | 0.00 |
| 181 | -0.0487 | 0.0333 | 0.471 | 0.434 | 0.00 | 216 | 0.00 | 0.0343 | -0.0147 | 0.00 |
| 191 | -0.0447 | 0.0876 | 0.454 | 0.433 | 0.00 | 302 | 0.25 | 0.0271 | 0.1785 | 0.00 |
| 201 | -0.0332 | 0.0590 | 0.491 | 0.463 | 0.00 | 158 | 0.00 | 0.0528 | -0.0275 | 0.00 |
| 211 | -0.0877 | 0.0428 | 0.541 | 0.463 | 0.00 | 199 | 0.00 | 0.0545 | 0.0307 | 0.00 |
| 221 | -0.0683 | 0.1152 | 0.515 | 0.465 | 0.00 | 256 | 0.09 | 0.0296 | -0.0035 | 0.00 |
| 231 | -0.0534 | 0.0745 | 0.519 | 0.495 | 0.00 | 346 | 0.41 | 0.0258 | -0.0870 | 0.00 |
| 241 | -0.0793 | 0.0522 | 0.696 | 0.632 | 0.00 | 230 | 0.12 | 0.0405 | -0.0772 | 0.00 |
| 251 | -0.0772 | 0.0820 | 0.693 | 0.622 | 0.00 | 156 | 0.00 | 0.0498 | -0.1720 | 0.00 |
| 261 | -0.0285 | 0.0549 | 0.620 | 0.610 | 0.00 | 259 | 0.03 | 0.0370 | 0.0305 | 0.00 |
| 271 | -0.0134 | 0.0354 | 0.566 | 0.565 | 0.00 | 220 | 0.00 | 0.0462 | 0.3621 | 0.00 |
| 281 | -0.0917 | 0.0671 | 0.774 | 0.685 | 0.00 | 129 | 0.00 | 0.0680 | -0.0527 | 0.00 |
| 291 | -0.0645 | 0.0380 | 0.694 | 0.642 | 0.00 | 224 | 0.00 | 0.0428 | -0.0478 | 0.00 |
| 300 | -0.1474 | 0.0528 | 0.703 | 0.577 | 0.00 | 268 | 0.28 | 0.0443 | -0.1465 | 0.00 |

## Dev evaluation (reward on held-out questions)

| step | dev reward | dev reward_std | empty | len | clipped |
|---:|---:|---:|---:|---:|---:|
| 50 | -0.0786 | 0.0755 | 0.00 | 342 | 0.33 |
| 100 | -0.0646 | 0.0712 | 0.00 | 253 | 0.12 |
| 150 | -0.0529 | 0.0632 | 0.00 | 244 | 0.07 |
| 200 | -0.0482 | 0.0594 | 0.00 | 236 | 0.07 |
| 250 | -0.0436 | 0.0553 | 0.00 | 217 | 0.04 |
| 300 | -0.0407 | 0.0597 | 0.00 | 177 | 0.02 |

## Before / after on dev questions

Same question, untrained policy vs trained policy (greedy), each scored with the training reward.

### 3dprinting-1316

**Question:** I use OctoPrint on an Ubuntu system with a M3D printer. Midway through a recent print, the filament just stopped extruding although the motor-functions of the printer were proceeding fine. Since then, every print I attempt has trouble extruding proper amounts of filament. It's always not enough. The output is stringy and not cohesive. I'm thinking there may simply be a clog in the extruder and wondering the safest way to remove it. The weird thing, though, is that when I use manual control and extrude at, say, 220C, the filament comes out fine. You can see the raft definitely isn't printing r…

**Caption query score (base_cos):** 0.478

**Untrained** (reward +0.0354): The essential problem in the query is that the filament is not extruding properly, resulting in stringy and non-cohesive output. The printer is also not printing the raft correctly. The issue seems to be related to the extruder, as the filament extrusion is not working as expected. To answer the question, the following documents should be included: 1. A detailed description of the problem, including the symptoms and the steps taken to troubleshoot the issue. 2. A list of potential causes for the problem, such as clogs, nozzle issues, or filament issues. 3. A list of troubleshooting steps that have been taken, such as cleaning the extruder, checking the filament, and adjusting the printer settings. 4. A list of recommended solutions, such as replacing the filament, cleaning the extruder, or adjusting the printer settings. 5. A list of resources for further information, such as manuals, f…

**Trained** (reward -0.0238): (1) The essential problem is that the filament stops extruding during a print, resulting in stringy and non-cohesive output. (2) The relevant documents should include information on how to safely remove a clog in the extruder, as well as troubleshooting steps for filament extrusion issues. (3) The answer should include instructions on how to safely remove a clog in the extruder, such as using a tool to manually clear the clog, and troubleshooting steps for filament extrusion issues, such as checking the filament tension and ensuring the extruder is properly heated.

### 3dprinting-2931

**Question:** I did calibrate the extruder to extrude exactly 50/100 mm and it is fine. I have replaced the old (prehistorical) extruder that was giving me the problem with a new one. The issue does not go away. It is severely under extruded. The nozzle is a 0.4 mm, if I extrude manually the extrusion is nice and clean but when printing its a mess. I have the following setting in Slic3: Layer height: 0,16 First layer height: 0,16 Filament diameter: 2,94 Extruder temperature: 184°C Extrusion multiplier: 1 Fill density: 15% In Marlin I have the following setting for the extruder: Steps per unit: 1450 (I use …

**Caption query score (base_cos):** 0.699

**Untrained** (reward +0.0012): The essential problem in the query is that the extrusion is not consistent and the print is not smooth. The extrusion is under extruded, and the print is a mess. The extrusion is clean when extruding manually, but when printing, it is a mess. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and the print is not smooth. The extrusion is not consistent, and…

**Trained** (reward -0.0407): (1) The essential problem is that the extruder is not extruding the filament correctly, resulting in a messy print. (2) The relevant documents should include information on how to calibrate the extruder, check the filament diameter, and adjust the extrusion settings in Slic3r and Marlin. (3) The answer should include instructions on how to calibrate the extruder, check the filament diameter, and adjust the extrusion settings in Slic3r and Marlin.

### 3dprinting-3084

**Question:** What would cause this effect, and how can it be avoided? This is a PLA print, and it should look like this. I tried 215 and 225°C and both had the same effect. An earlier similar print at 220°C was not as bad but it still had some catching- it seems hit and miss and not strongly related to extrusion temperature. Outside: [Image 1: The image shows a close-up view of an orange-colored object, which appears to be a 3D printed object. The object has a smooth, glossy surface with some minor imperfections and small debris on its surface. The object is likely made of a plastic or similar material, g…

**Caption query score (base_cos):** 0.677

**Untrained** (reward -0.1782): The essential problem in the query is the presence of a white, sticky substance inside the orange PLA print, which is not as smooth or glossy as it should be. This issue is occurring despite using different extrusion temperatures (215°C and 225°C) and a standard profile with 70% infill, 2 shells, and a layer height of 0.14 mm. The problem seems to be related to the extrusion process rather than the temperature settings. To avoid this issue, consider the following steps: 1. **Check Filament Quality**: Ensure that the PLA filament is of high quality and has not been contaminated or damaged. Sometimes, filament can become sticky or have impurities that can cause this issue. 2. **Extruder Cleaning**: Clean the extruder nozzle and the filament path to remove any debris or buildup that might be causing the sticky substance. 3. **Extrusion Settings**: Experiment with different extrusion settin…

**Trained** (reward -0.1678): (1) The essential problem is that the PLA print has a white spot inside the object, which is not as expected. (2) The relevant documents should include information on the causes of this issue, such as the temperature settings, the type of PLA filament, and the printer settings. The answer should also provide suggestions on how to avoid this issue, such as adjusting the temperature settings or using a different type of PLA filament. (3) The answer should include the following information: The white spot inside the object is likely caused by the temperature settings. The printer settings, such as the extrusion temperature and the build plate temperature, can affect the quality of the print. To avoid this issue, you can try adjusting the temperature settings or using a different type of PLA filament.

### 3dprinting-3288

**Question:** I'm new with my 3D printer, I just print two different pawn pieces from thingverse. I just used Cura to convert the files to be readable for the printer. Is my problem with the pieces has to do with the configuration from the Cura software? or with my printer itself? [Image 1: The image shows two 3D printed chess pieces placed on a black surface, likely a laptop keyboard. The chess pieces are white and appear to be made of a material that resembles plastic or a similar lightweight material. The larger piece is standing upright, while the smaller piece is sitting on its side. The background in…

**Caption query score (base_cos):** 0.547

**Untrained** (reward +0.0390): (1) The essential problem in the query is that the 3D printed pieces are not as expected, and the user is unsure if the issue is with the Cura software configuration or the printer itself. (2) To answer this question, the relevant documents would include information about the Cura software configuration, the printer settings, and any troubleshooting guides or forums related to 3D printing. Additionally, the user may want to compare their printer settings with those of other users who have successfully printed similar pieces. (3) The answer to the question would be: The problem with the 3D printed pieces is likely due to the Cura software configuration. The user should review their Cura settings, such as layer height, infill percentage, and print speed, to ensure they are set correctly for the printer. They may also want to check the printer settings, such as nozzle size and bed temperat…

**Trained** (reward +0.0554): (1) The essential problem is that the 3D printed pieces are not as expected. (2) The relevant documents should include information on how to properly configure the 3D printer and Cura software to achieve the desired results. (3) The answer should include instructions on how to properly configure the 3D printer and Cura software to achieve the desired results.

## Logged rollouts: best and worst of the first and last step

- **step 1, best** (reward +0.0099) on _I brought this plant from a local nursery (Jaipur, India), I put this in a big pot few weeks ago but this is growing really fast. I brought this of around 3 feet and now its around 6 feet. I would li…_
  1. The essential problem in the query is: Identifying the plant's name based on its appearance. 2. To answer the query, information related to the plant's identification, its fast growth rate, and any unique characteristics could be useful. Possible relevant documents include plant identification guides, online databases, or photographs of similar plants. I would also need information about the name of the plant in the local language (in this case, Hindi). 3. Identify Plant: The plant in the picture is a kasuri momf "कीदा मम्फ." It's a fast-growing plant with large, green leaves, resembling a…

- **step 1, worst** (reward -0.4843) on _After getting every ending in Needy Streamer Overload, a new save file labeled Data0 appeared on the main menu. Clicking it makes a message appear. You will not be able to return. Continue? | Cancel …_
  Sure, I'll do my best to answer your question.

- **step 300, best** (reward +0.1153) on _I am creating a 3D printed part which will act as an attachment between a plate (actually a strain gauge) with two M2.5 bolts and a 2kg load with a single M4 bolt. I wouldn't be happy with tapping a …_
  (1) The essential problem is that the designer wants to embed nuts into a 3D printed part to provide an attachment point for a strain gauge. (2) To answer the question, it's essential to consider if washers should be added to the part. The designer admits that additional support is not provided because of the small depth of the M2.5 nut's recess. So it is possible that placeholders wouldn't rotate between the M2.5 nut and the edge of the part during the print. (3) The relevant documents are not provided in the existing question.

- **step 300, worst** (reward -0.2716) on _I have a new tablet that I installed CM12.1 and Pico GApps on. Here is a picture of the app screen:I'd like to understand where each app comes from (either AOSP, CM or GApps). Is this something I can…_
  (1) The essential problem is finding the origin of apps installed on the tablet. (2) To answer the question, one should first locate the origin of each app installed on the tablet. Uploading an app to a device requires a dedicated account from the app developer. Web documents such as GitHub provide access to the version of Appsplits. The developer might provide information such as the home screen folder. Points of origin for apps you have never uploaded might include others, but not everything is a consequence of an app developer. This information should not be able to be directly deduced by …
