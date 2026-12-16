# How far does one prompt's expert selection transfer?

The two prompts have **1,170 layer–expert pairs in common**. Some are used much more often than others. A fixed cache containing all pairs selected by [X](../analysis/prompt-X.json) would cover **55.49%** of the distinct forward-level uses recorded on [Y](../analysis/prompt-Y.json). The reverse direction gives **54.65%**. These estimates use the routed identities recorded by the target model. They say nothing about the time spent on unselected experts, device transfers or first-time loads.

| Plan | Selected pairs | Other prompt | Covered uses | Raw capacity | Repacked capacity |
|---|---:|---|---:|---:|---:|
| X | 2,691 | Y | 3,832 / 6,906 | 29.10 GiB | 33.26 GiB |
| Y | 2,478 | X | 4,226 / 7,733 | 26.80 GiB | 30.63 GiB |

## Counting one use

Each successful request had 34 prompt tokens, 32 output tokens and 31 output intervals. DSpark proposed up to two tokens at a time. X used 15 target forward passes during decode and accepted 16 draft tokens. Y used 13 passes and accepted 18. We captured the six selected expert IDs at each of the 40 target layers, before the gate matrix multiplication. The three prefill chunks of 1, 29 and 4 tokens were excluded. A second X/Y pair reproduced both selections exactly in this test.

Within each forward, we count each expert once per layer even when two or three positions select it. The same expert selected in the next forward counts again. To estimate transfer from X to Y, sum the Y counts of pairs present in X, then divide by all Y counts. The 1,170 shared identities alone would give the wrong numerator. A real scheduler may execute fewer uses on the GPU to balance CPU work, or pay to populate an empty cache.

Each [recording](../measurements/route/) is an array of forward passes. Each forward contains 40 arrays. A layer holds either 6 or 18 IDs, grouped in sets of 6 in position order. Each expert consists of gate, up and down projections. Each matrix occupies 3,870,720 bytes in Q2_K. One early GPU representation used 4,423,680 bytes per matrix. Capacities use 2³⁰ bytes per GiB and exclude scratch space, allocator overhead, attention and draft weights.

## Reproduce the table

Run the following from the repository root using Python 3.9 or newer.

```bash
python3 analysis/routes.py
python3 analysis/routes.py --limit 1600
python3 analysis/routes.py --plan X > X.plan
python3 -m unittest discover -s analysis -p 'test_routes.py'
```

The plan lists layer number and expert ID in decreasing order of use count. Ties go to smaller layer numbers, then smaller expert IDs. The tests compare both plans against digests taken on the S4000. The two generated plan files are optional. This is a diagnostic on two short, deterministic questions. It provides no estimate of cache coverage on the full AgentX corpus.
