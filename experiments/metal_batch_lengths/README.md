# A long context in a short batch on Metal

[Design](PROTOCOL.md) · [Replay and capture](RUN.md) · [All scores and paired differences](report.md)

**The uniform batch at the mean length was closer than the one at
the maximum length.** This held in 12/12 cells by the registered
paired statistic and 109/144 individual blocks within cells. The
opposite direction was predicted. The result applies to this resident
llama.cpp run. It is a reason to test masking before charging the
longest history to every request.

**The calibration failed to transfer.** Median absolute error on the
18 uniform cells was **84.18%** with the fit and **7.13%** without.
The frozen model overpredicted all 18, by 55.61–119.82%. Do not
use this fit as a recommended profile. It remains here to make that
failure reproducible.

## What was fixed when

| Public record | Contents |
| --- | --- |
| [Design and recorder](https://github.com/yonabeya/lamport/tree/2cae0d3b5e9361a57cbbb09aef882cba683f107d/experiments/metal_batch_lengths) | Hypothesis, windows, split, schedule and comparisons |
| [Frozen predictions](https://github.com/yonabeya/lamport/tree/67c201e138a82b1cdbafe1ecf5866a9e4c760038/experiments/metal_batch_lengths/frozen) | Fit on 12 cells and 99 reads, 18 predictions before held-out capture |
| [All held-out blocks](https://github.com/yonabeya/lamport/tree/de4a684d1f24b73cd6fafbf26d98c7151c18b44c/experiments/metal_batch_lengths/hold) | The complete 12 blocks before scoring |

One M5 Ultra, Qwen3-0.6B-Base, llama.cpp F16 weights and KV, full
vocabulary output. The unmodified scorer uses its own default
activation format (BF16). In total, 9,216 fit steps and 23,040 test
steps. A point is the median of twelve 64-step means. No time from
the earlier MLX study in [#501](https://github.com/inferphysics/lamport/pull/501)
enters this result. The GPU is the same. No new hardware claim.

## Why the score deserves caution

The same grid was repeated in each fit block. The median over its
12 window means was 8.13 ms in block 0, 4.38 in block 5 and 8.17
in block 11. On the separate test grid of 18 uniform cells the
block median fell from 9.35 ms in block 0 to 4.82 in block 11.
Values in each series compare identical shapes. Across series the
shapes change too. The fitted fixed cost alone was 2.54 ms plus
0.245 ms per sequence. At batch 14 that sum already exceeds the
entire measured time of the shortest test cell.

Omitting the same reversal pair in both splits and fitting again
six times gives 82.55–85.10% median absolute error. No individual
pair explains the failure. We did not record clocks or concurrent
GPU activity. These data cannot attribute the shifts to a specific
cause. In a future prospective split, repeat a common reference
shape throughout both captures to track shifts independently.

## Equal total context

Each block compared a half-short, half-long batch to two uniform
controls at the mean and at the longer length. In the table, each
entry is the median of 12 paired differences in microseconds.
A negative number favors the mean. Compute the two absolute
distances before subtracting, then take the median.

| Sequences | Mean 1088 | 1600 | 2112 | 2624 |
| ---: | ---: | ---: | ---: | ---: |
| 6 | −294.8 | −289.2 | −253.0 | −376.3 |
| 10 | −403.4 | −521.0 | −582.7 | −629.7 |
| 14 | −777.5 | −665.1 | −713.2 | −629.1 |

The mixed-to-mean median time ratios ranged from 0.9905 to 1.0091.
Ten cells favored the mean in **both** stream assignments. In the
reversed assignment, batch 10 at 1088 and batch 14 at 2112 favored
the longer control by 31.5 and 61.9 µs. Assignment and traversal
order change together. These comparisons share controls and come
from one machine.

The program compared 1,440 repeated final logit vectors with identical
per-stream histories. Of 218,787,840 entries, 54,684,979 differed,
with maximum absolute difference 0.00789642. The highest-logit token
agreed on all 1,440 pairs. The forward passes are numerically distinct.
There was no text generation quality test.

OpenAI Codex designed, measured and analyzed this follow-up with
authorization from @yonabeya.
