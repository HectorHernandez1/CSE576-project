# Evidence-anchor rejection analysis

Subset: design; queries: 88.
This is a post-hoc audit of fixed outputs, not a new retrieval experiment.

## Independent failures

The production guard reports missing anchors before excessive editing. These columns count both checks independently.

| Candidate | Both fail | Anchors only | Edit only | Pass both | No rewrite | Length floor fails | At model-token cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3b_constrained | 81 | 0 | 7 | 0 | 0 | 88 | 0 |
| 3b_direct | 88 | 0 | 0 | 0 | 0 | 88 | 0 |
| 7b_constrained | 67 | 1 | 20 | 0 | 0 | 86 | 3 |
| 7b_direct | 88 | 0 | 0 | 0 | 0 | 88 | 0 |

## Length audit

Both lengths use the guard's case-folded whitespace tokens after evidence_text removes structural image labels and retains captions.
For original length N and output length M, the normalized token edit distance is at least abs(N-M)/max(N,M).
If this lower bound exceeds the configured limit, any wording at those observed lengths must fail that check.
This is an observed-length bound, not a theoretical constraint derived from the model-token generation cap.

| Candidate | Original words min/median/max | Rewrite words min/median/max | Edit ratio min/median/max |
|---|---|---|---|
| 3b_constrained | 100 / 206.5 / 237 | 6 / 24 / 52 | 0.7871 / 0.9335 / 0.9935 |
| 3b_direct | 100 / 206.5 / 237 | 7 / 9 / 20 | 0.9313 / 0.9857 / 0.9955 |
| 7b_constrained | 100 / 206.5 / 237 | 5 / 25.5 / 88 | 0.4534 / 0.9207 / 0.9916 |
| 7b_direct | 100 / 206.5 / 237 | 4 / 7 / 18 | 0.944 / 0.9899 / 0.9955 |

## Anchor types

Counts are queries with at least one missing anchor of that type. Types overlap and must not be added together.
Required counts include all queries; missing counts cover the nonempty rewrites for which checks ran.

| Candidate | Type | Required in queries | Missing in queries |
|---|---|---:|---:|
| 3b_constrained | rare_term | 88 | 81 |
| 3b_constrained | entity | 88 | 59 |
| 3b_constrained | numeric | 87 | 54 |
| 3b_direct | rare_term | 88 | 88 |
| 3b_direct | entity | 88 | 88 |
| 3b_direct | numeric | 87 | 86 |
| 7b_constrained | rare_term | 88 | 67 |
| 7b_constrained | entity | 88 | 60 |
| 7b_constrained | numeric | 87 | 44 |
| 7b_direct | rare_term | 88 | 88 |
| 7b_direct | entity | 88 | 87 |
| 7b_direct | numeric | 87 | 87 |

Frequent missing strings (case-folded and counted once per query and type):

### 3b_constrained

| Type | String | Required in queries | Missing in queries |
|---|---|---:|---:|
| rare_term | we | 88 | 72 |
| rare_term | student | 88 | 52 |
| rare_term | also | 50 | 45 |
| rare_term | about | 65 | 37 |
| rare_term | 3d | 68 | 36 |
| entity | one | 60 | 36 |
| entity | mm | 64 | 32 |
| entity | six | 60 | 27 |
| entity | 1 | 23 | 17 |
| entity | fsae | 88 | 12 |
| numeric | 3 | 71 | 38 |
| numeric | 1 | 29 | 22 |
| numeric | 2 | 21 | 15 |
| numeric | 0 | 13 | 12 |
| numeric | 5 | 12 | 9 |

### 3b_direct

| Type | String | Required in queries | Missing in queries |
|---|---|---:|---:|
| rare_term | student | 88 | 88 |
| rare_term | we | 88 | 88 |
| rare_term | 3d | 68 | 68 |
| rare_term | about | 65 | 65 |
| rare_term | can | 64 | 64 |
| entity | mm | 64 | 64 |
| entity | fsae | 88 | 61 |
| entity | one | 60 | 60 |
| entity | six | 60 | 60 |
| entity | cad | 60 | 53 |
| numeric | 3 | 71 | 70 |
| numeric | 1 | 29 | 29 |
| numeric | 2 | 21 | 21 |
| numeric | 0 | 13 | 13 |
| numeric | 5 | 12 | 12 |

### 7b_constrained

| Type | String | Required in queries | Missing in queries |
|---|---|---:|---:|
| rare_term | we | 88 | 53 |
| rare_term | about | 65 | 45 |
| rare_term | our | 64 | 43 |
| rare_term | can | 64 | 42 |
| rare_term | so | 60 | 41 |
| entity | six | 60 | 39 |
| entity | one | 60 | 37 |
| entity | mm | 64 | 34 |
| entity | cad | 60 | 24 |
| entity | 1 | 23 | 11 |
| numeric | 3 | 71 | 29 |
| numeric | 2 | 21 | 15 |
| numeric | 1 | 29 | 14 |
| numeric | 5 | 12 | 8 |
| numeric | 0 | 13 | 7 |

### 7b_direct

| Type | String | Required in queries | Missing in queries |
|---|---|---:|---:|
| rare_term | student | 88 | 88 |
| rare_term | we | 88 | 84 |
| rare_term | 3d | 68 | 67 |
| rare_term | about | 65 | 65 |
| rare_term | can | 64 | 64 |
| entity | mm | 64 | 62 |
| entity | cad | 60 | 60 |
| entity | one | 60 | 60 |
| entity | six | 60 | 60 |
| entity | 1 | 23 | 23 |
| numeric | 3 | 71 | 70 |
| numeric | 1 | 29 | 29 |
| numeric | 2 | 21 | 21 |
| numeric | 6 | 14 | 14 |
| numeric | 0 | 13 | 13 |

## Check-removal counterfactuals on fixed text

These are acceptance counts only: no rewrites were edited, no thresholds were changed in retrieval, and no retrieval scores were recomputed.

| Candidate | Both checks | Anchor check only | Edit check only | Neither (nonempty) |
|---|---:|---:|---:|---:|
| 3b_constrained | 0 | 7 | 0 | 88 |
| 3b_direct | 0 | 0 | 0 | 88 |
| 7b_constrained | 0 | 20 | 1 | 88 |
| 7b_direct | 0 | 0 | 0 | 88 |

## Diagnostic examples

Examples follow declared failure-pattern rules and natural query-id order, without consulting retrieval outcomes.
Full original captioned text, output text and missing strings are in examples.json.

### 3b_constrained, query 2

Selection rule: anchors_pass_edit_fails.
Original/rewrite whitespace lengths: 204/41; length floor: 0.7990; actual edit ratio: 0.8775.
Missing checks: 0; finish reason: stop.

Rewrite: "student FSAE drawing accompanied six CAD bottom feature orientation our so 3D about can inferred lower highlighted pink contextualize units displayed racing car perspectives dimensions entire Dimensions length width Annotations annotations indicating back Perspective comprehensive one mm 1 2 3 4."

### 7b_constrained, query 8

Selection rule: anchors_pass_edit_fails.
Original/rewrite whitespace lengths: 215/41; length floor: 0.8093; actual edit ratio: 0.8744.
Missing checks: 0; finish reason: stop.

Rewrite: We student FSAE drawing accompanied six CAD views bottom feature orientation our so 3D about can inferred highlighted pink contextualize units displayed racing car perspectives layout Left Perspective left highlighting Right right Back back one mm 1 3 2 4 5

### 7b_constrained, query 83

Selection rule: missing_anchors_only.
Original/rewrite whitespace lengths: 161/88; length floor: 0.4534; actual edit ratio: 0.4534.
Missing checks: 26; finish reason: length.

Rewrite: We are a student engineering team designing a vehicle for the FSAE competition. Also attached is an image that shows information about the riders that can be accommodated in the vehicle. At the top of the image, there is general anthropomorphic information. Below that, there is information about the largest man and smallest woman our vehicle can accommodate. The image is a table and two corresponding illustrations that describe the dimensions and measurements of a vehicle's seating system. The table lists the measurements for different dimensions of the

### 3b_constrained, query 0

Selection rule: fewest_missing_both_fail.
Original/rewrite whitespace lengths: 181/38; length floor: 0.7901; actual edit ratio: 0.8564.
Missing checks: 1; finish reason: stop.

Rewrite: "student FSAE drawing accompanied six CAD bottom feature orientation our so 3D about can inferred highlighted pink contextualize units displayed blueprint racing car back dimensions also length 1524 annotations indicating robust appears intended one mm 1524.9 3 9"

### 7b_constrained, query 9

Selection rule: capped_both_fail.
Original/rewrite whitespace lengths: 203/81; length floor: 0.6010; actual edit ratio: 0.7833.
Missing checks: 24; finish reason: length.

Rewrite: We are a student engineering team designing a vehicle for the FSAE competition. We need to find documents that discuss the design requirements of a vehicle that violates the given design specifications. The specifications include an overall length of 309.74 cm and a width of 231.56 cm. The CAD views show the upper side impact member highlighted in blue and the lower side impact member highlighted in pink. The drawing includes various perspectives and dimensions, and the units are in mm

## Interpretation limits

- Whitespace-token edit lengths and model-token generation counts are different units.
- A length-cap finish can be a truncation; a stop finish below the cap does not show that increasing the cap would lengthen the output.
- A selected or missing string's frequency does not establish whether it is useful evidence. Review question and caption context before changing selection.
- The guard's substring checks may match inside another word; passing them is not proof of semantic faithfulness.
- The direct conditions are audited with the same checks post hoc; this is not a new guarded-retrieval evaluation of those conditions.
- Acceptance counterfactuals do not establish retrieval gains. Any changed policy needs a separately labeled controlled evaluation.
