# Prompt ablation: the three prompts

Exact text handed to the rewriter after the query's images and text (chat template, user turn). `{task}` is the subset's task line (MRMR Table 6 instruction, prefixed with `Task:`). v0 is `rewrite.prompt_template` in `configs/index.yaml` (the control, unchanged); v1/v2 are `rewrite.prompts.<name>`. Decoding: greedy, max 1,024 new tokens, query images at full resolution.

## v0

Template:

```
{task}
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

Final text per subset:

**knowledge**

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

**theorem**

```
Task: retrieve relevant theorems that are involved in solving the problem.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

**negation**

```
Task: given an image, retrieve descriptions that have contradictory information with the image.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

**design**

```
Task: given a vehicle design, retrieve the design requirements that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

**traffic**

```
Task: given a traffic case, retrieve the driving rule documents that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

## v1_keep_specifics

Template:

```
{task}
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

Final text per subset:

**knowledge**

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**theorem**

```
Task: retrieve relevant theorems that are involved in solving the problem.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**negation**

```
Task: given an image, retrieve descriptions that have contradictory information with the image.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**design**

```
Task: given a vehicle design, retrieve the design requirements that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**traffic**

```
Task: given a traffic case, retrieve the driving rule documents that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

## v2_no_guessing

Template:

```
{task}
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

Final text per subset:

**knowledge**

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

**theorem**

```
Task: retrieve relevant theorems that are involved in solving the problem.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

**negation**

```
Task: given an image, retrieve descriptions that have contradictory information with the image.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

**design**

```
Task: given a vehicle design, retrieve the design requirements that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

**traffic**

```
Task: given a traffic case, retrieve the driving rule documents that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

## v3_keep_specifics_no_guessing

Template:

```
{task}
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

Final text per subset:

**knowledge**

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**theorem**

```
Task: retrieve relevant theorems that are involved in solving the problem.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**negation**

```
Task: given an image, retrieve descriptions that have contradictory information with the image.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**design**

```
Task: given a vehicle design, retrieve the design requirements that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

**traffic**

```
Task: given a traffic case, retrieve the driving rule documents that it violates.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```
