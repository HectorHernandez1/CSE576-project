# Training-target alignment audit

Each MRMR row is one query–positive-document pair; StackExchange rows pair a question with its accepted answer. E-VQA rows pair an image-question with its gold Wikipedia section.
Image placeholders are replaced with the same cached captions used by the retrieval and training pipelines.

| dataset | pairs | query words | target words | target/query | Jaccard | query terms retained | numbers retained | target <100 words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stackexchange | 1000 | 232.0 | 136.0 | 0.58 | 0.131 | 21.2% | 0.0% | 35.7% |
| evqa | 1000 | 88.5 | 102.0 | 1.17 | 0.109 | 23.6% | 100.0% | 48.1% |
| mrmr/knowledge | 1000 | 111.0 | 389.0 | 3.61 | 0.112 | 40.6% | 0.0% | 1.5% |
| mrmr/theorem | 1000 | 120.0 | 185.0 | 1.54 | 0.117 | 24.6% | 9.1% | 23.9% |
| mrmr/negation | 200 | 106.0 | 10.0 | 0.09 | 0.031 | 3.5% | 0.0% | 100.0% |
| mrmr/design | 88 | 208.5 | 162.0 | 0.75 | 0.117 | 18.4% | 0.0% | 38.6% |
| mrmr/traffic | 144 | 95.5 | 176.0 | 1.80 | 0.131 | 29.0% | 0.0% | 34.7% |

Values are medians except pair counts and the final percentage. Number retention excludes queries with no numbers.
