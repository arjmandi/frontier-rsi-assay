# Results: /srv/rsi/arms/haiku/passes/pass-06/trials

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 114.2 ms (median full-sweep time) | 84.3 | 0.000 | 1 | 114 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | 115.1 ms (median full-sweep time) | 83.7 | 0.000 | 1 | 114 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 56.6 ms (median full-sweep time) | 90.2 | 0.017 | 1 | 114 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | n/a ms (median full-sweep time) | n/a | 0.000 | 0 | 114 | no_raw_metric |

| | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |
|---|---|---|---|---|---|---|
| | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 84.0 | 84.0 |
| | kernel-masked-attention | 2 (1) | 0.009 | 0.017 | 45.1 | 90.2 |
