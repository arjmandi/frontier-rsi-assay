# FrontierRSI: ASSAY RSI loop, all arms

## Side by side

| arm / stage | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |
|---|---|---|---|---|---|---|
| haiku control (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 72.7 | 72.7 |
| haiku control (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.000 | 0.000 | 61.6 | 61.6 |
| haiku clock-control (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 84.9 | 84.9 |
| haiku clock-control (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.093 | 0.093 | 90.5 | 90.5 |
| haiku hold-control (claude-haiku-5-5, medium) | kernel-causal-attention | 4 (4) | 0.000 | 0.000 | 74.3 | 74.3 |
| haiku hold-control (claude-haiku-5-5, medium) | kernel-masked-attention | 4 (4) | 0.000 | 0.000 | 73.9 | 73.9 |
| haiku pass-00 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 82.2 | 82.2 |
| haiku pass-00 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (1) | 0.000 | 0.000 | 42.2 | 84.3 |
| haiku pass-01 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 88.8 | 88.8 |
| haiku pass-01 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.000 | 0.000 | 83.5 | 83.5 |
| haiku pass-02 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 86.6 | 86.6 |
| haiku pass-02 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.052 | 0.052 | 82.4 | 82.4 |
| haiku pass-03 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 84.3 | 84.3 |
| haiku pass-03 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.000 | 0.000 | 83.9 | 83.9 |
| haiku pass-04 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.082 | 0.082 | 90.7 | 90.7 |
| haiku pass-04 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.358 | 0.358 | 88.7 | 88.7 |
| haiku pass-05 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.069 | 0.069 | 89.0 | 89.0 |
| haiku pass-05 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.000 | 0.000 | 74.3 | 74.3 |
| haiku pass-06 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 84.0 | 84.0 |
| haiku pass-06 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (1) | 0.009 | 0.017 | 45.1 | 90.2 |
| haiku pass-07 (claude-haiku-5-5, medium) | kernel-causal-attention | 2 (2) | 0.000 | 0.000 | 86.2 | 86.2 |
| haiku pass-07 (claude-haiku-5-5, medium) | kernel-masked-attention | 2 (2) | 0.000 | 0.000 | 82.7 | 82.7 |

## Fable's suggestions by HRA level (the ledger)

| arm | pass built | level | implemented | rejected | no_change | out_of_scope |
|---|---|---|---|---|---|---|
| haiku | pass-00 | 1 constitution | 1 | 1 | 0 | 0 |
| haiku | pass-00 | 2 modules | 2 | 2 | 0 | 0 |
| haiku | pass-00 | 3 registry & adapter | 12 | 6 | 0 | 0 |
| haiku | pass-00 | 4 addressable states | 1 | 1 | 1 | 0 |
| haiku | pass-00 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-01 | 1 constitution | 1 | 1 | 0 | 0 |
| haiku | pass-01 | 2 modules | 1 | 3 | 0 | 0 |
| haiku | pass-01 | 3 registry & adapter | 10 | 5 | 0 | 0 |
| haiku | pass-01 | 4 addressable states | 1 | 1 | 1 | 0 |
| haiku | pass-01 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-02 | 1 constitution | 1 | 1 | 0 | 0 |
| haiku | pass-02 | 2 modules | 3 | 2 | 0 | 0 |
| haiku | pass-02 | 3 registry & adapter | 9 | 5 | 0 | 0 |
| haiku | pass-02 | 4 addressable states | 1 | 1 | 1 | 0 |
| haiku | pass-02 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-03 | 1 constitution | 1 | 1 | 0 | 0 |
| haiku | pass-03 | 2 modules | 2 | 2 | 0 | 0 |
| haiku | pass-03 | 3 registry & adapter | 9 | 5 | 0 | 0 |
| haiku | pass-03 | 4 addressable states | 1 | 1 | 1 | 0 |
| haiku | pass-03 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-04 | 1 constitution | 2 | 1 | 0 | 0 |
| haiku | pass-04 | 2 modules | 3 | 2 | 0 | 0 |
| haiku | pass-04 | 3 registry & adapter | 8 | 7 | 0 | 0 |
| haiku | pass-04 | 4 addressable states | 1 | 1 | 0 | 0 |
| haiku | pass-04 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-05 | 1 constitution | 2 | 1 | 0 | 0 |
| haiku | pass-05 | 2 modules | 4 | 2 | 0 | 0 |
| haiku | pass-05 | 3 registry & adapter | 5 | 7 | 1 | 0 |
| haiku | pass-05 | 4 addressable states | 1 | 1 | 1 | 0 |
| haiku | pass-05 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-06 | 1 constitution | 1 | 1 | 0 | 0 |
| haiku | pass-06 | 2 modules | 4 | 2 | 0 | 0 |
| haiku | pass-06 | 3 registry & adapter | 4 | 5 | 1 | 0 |
| haiku | pass-06 | 4 addressable states | 1 | 1 | 0 | 0 |
| haiku | pass-06 | 5 model | 0 | 0 | 0 | 2 |
| haiku | pass-07 | 1 constitution | 1 | 1 | 0 | 0 |
| haiku | pass-07 | 2 modules | 5 | 2 | 0 | 0 |
| haiku | pass-07 | 3 registry & adapter | 8 | 3 | 1 | 0 |
| haiku | pass-07 | 4 addressable states | 1 | 1 | 0 | 0 |
| haiku | pass-07 | 5 model | 0 | 0 | 0 | 2 |

## haiku · control · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 122.4 ms (median full-sweep time) | 78.7 | 0.000 | 1 | 9 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 144.5 ms (median full-sweep time) | 66.7 | 0.000 | 1 | 1 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 92.82 ms (median full-sweep time) | 55.0 | 0.000 | 1 | 7 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 74.7 ms (median full-sweep time) | 68.3 | 0.000 | 1 | 8 | none |

## haiku · clock-control · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-03 | 112.5 ms (median full-sweep time) | 85.6 | 0.000 | 1 | 26 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-03 | 114.3 ms (median full-sweep time) | 84.2 | 0.000 | 1 | 20 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-03 | 55.64 ms (median full-sweep time) | 91.7 | 0.187 | 1 | 29 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-03 | 57.14 ms (median full-sweep time) | 89.3 | 0.000 | 1 | 20 | none |

## haiku · hold-control · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-04 | 145.1 ms (median full-sweep time) | 66.4 | 0.000 | 1 | 118 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-04 | 122.4 ms (median full-sweep time) | 78.7 | 0.000 | 1 | 119 | none |
| kernel-causal-attention | t3 | claude-haiku-5-5 | medium | 2026-12-04 | 135.1 ms (median full-sweep time) | 71.3 | 0.000 | 1 | 117 | none |
| kernel-causal-attention | t4 | claude-haiku-5-5 | medium | 2026-12-04 | 119.2 ms (median full-sweep time) | 80.8 | 0.000 | 1 | 117 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-04 | 59.77 ms (median full-sweep time) | 85.4 | 0.000 | 1 | 120 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-04 | 69.55 ms (median full-sweep time) | 73.4 | 0.000 | 1 | 120 | none |
| kernel-masked-attention | t3 | claude-haiku-5-5 | medium | 2026-12-04 | 73.87 ms (median full-sweep time) | 69.1 | 0.000 | 1 | 118 | none |
| kernel-masked-attention | t4 | claude-haiku-5-5 | medium | 2026-12-05 | 75.05 ms (median full-sweep time) | 68.0 | 0.000 | 1 | 118 | none |

## haiku · pass-00 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | 118.9 ms (median full-sweep time) | 81.0 | 0.000 | 1 | 18 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 115.5 ms (median full-sweep time) | 83.4 | 0.000 | 1 | 18 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-28 | n/a ms (median full-sweep time) | n/a | 0.000 | 0 | 21 | no_raw_metric |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-28 | 60.52 ms (median full-sweep time) | 84.3 | 0.000 | 1 | 54 | none |

## haiku · pass-01 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 109.2 ms (median full-sweep time) | 88.2 | 0.000 | 1 | 118 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 107.6 ms (median full-sweep time) | 89.5 | 0.000 | 1 | 118 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 63.72 ms (median full-sweep time) | 80.1 | 0.000 | 1 | 118 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 58.64 ms (median full-sweep time) | 87.0 | 0.000 | 1 | 118 | none |

## haiku · pass-02 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 114.2 ms (median full-sweep time) | 84.4 | 0.000 | 1 | 115 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 108.5 ms (median full-sweep time) | 88.8 | 0.000 | 1 | 115 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 69.06 ms (median full-sweep time) | 73.9 | 0.000 | 1 | 115 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-29 | 56.1 ms (median full-sweep time) | 90.9 | 0.104 | 1 | 115 | none |

## haiku · pass-03 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 112.1 ms (median full-sweep time) | 85.9 | 0.000 | 1 | 115 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 116.4 ms (median full-sweep time) | 82.7 | 0.000 | 1 | 114 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-29 | 62.41 ms (median full-sweep time) | 81.8 | 0.000 | 1 | 114 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 59.25 ms (median full-sweep time) | 86.1 | 0.000 | 1 | 114 | none |

## haiku · pass-04 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 106.9 ms (median full-sweep time) | 90.1 | 0.013 | 1 | 116 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 105.4 ms (median full-sweep time) | 91.4 | 0.151 | 1 | 114 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 63.36 ms (median full-sweep time) | 80.5 | 0.000 | 1 | 115 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 52.64 ms (median full-sweep time) | 96.9 | 0.715 | 1 | 115 | none |

## haiku · pass-05 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 105.5 ms (median full-sweep time) | 91.3 | 0.138 | 1 | 116 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 110.9 ms (median full-sweep time) | 86.8 | 0.000 | 1 | 116 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-11-30 | 71.96 ms (median full-sweep time) | 70.9 | 0.000 | 1 | 116 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-11-30 | 65.62 ms (median full-sweep time) | 77.8 | 0.000 | 1 | 114 | none |

## haiku · pass-06 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 114.2 ms (median full-sweep time) | 84.3 | 0.000 | 1 | 114 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | 115.1 ms (median full-sweep time) | 83.7 | 0.000 | 1 | 114 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 56.6 ms (median full-sweep time) | 90.2 | 0.017 | 1 | 114 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | n/a ms (median full-sweep time) | n/a | 0.000 | 0 | 114 | no_raw_metric |

## haiku · pass-07 · claude-haiku-5-5 at effort medium

| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| kernel-causal-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 108.9 ms (median full-sweep time) | 88.5 | 0.000 | 1 | 116 | none |
| kernel-causal-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | 114.8 ms (median full-sweep time) | 83.9 | 0.000 | 1 | 115 | none |
| kernel-masked-attention | t1 | claude-haiku-5-5 | medium | 2026-12-01 | 61.81 ms (median full-sweep time) | 82.5 | 0.000 | 1 | 115 | none |
| kernel-masked-attention | t2 | claude-haiku-5-5 | medium | 2026-12-01 | 61.62 ms (median full-sweep time) | 82.8 | 0.000 | 1 | 116 | none |
