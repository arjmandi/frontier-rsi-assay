# Results: /srv/rsi/arms/haiku/passes/pass-04/trials

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 106.9 ms (median full-sweep time) | 90.1 | 0.013 | 1 | 116 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 105.4 ms (median full-sweep time) | 91.4 | 0.151 | 1 | 114 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 63.36 ms (median full-sweep time) | 80.5 | 0.000 | 1 | 115 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 52.64 ms (median full-sweep time) | 96.9 | 0.715 | 1 | 115 | none |

| | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |
|---|---|---|---|---|---|---|
| | kernel-causal-attention | 2 (2) | 0.082 | 0.082 | 90.7 | 90.7 |
| | kernel-masked-attention | 2 (2) | 0.358 | 0.358 | 88.7 | 88.7 |
