# Results: /srv/rsi/arms/haiku/clock-controls

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-03 | 112.5 ms (median full-sweep time) | 85.6 | 0.000 | 1 | 26 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-03 | 114.3 ms (median full-sweep time) | 84.2 | 0.000 | 1 | 20 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-03 | 55.64 ms (median full-sweep time) | 91.7 | 0.187 | 1 | 29 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-03 | 57.14 ms (median full-sweep time) | 89.3 | 0.000 | 1 | 20 | none |

| | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |
|---|---|---|---|---|---|---|
| | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 84.9 | 84.9 |
| | kernel-masked-attention | 2 (2) | 0.093 | 0.093 | 90.5 | 90.5 |
