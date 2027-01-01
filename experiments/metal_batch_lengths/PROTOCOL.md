# Does one long history set the cost of a batch?

[Challenge 2 follow-up](https://github.com/inferphysics/lamport/issues/33#issuecomment-8284317063) · Apple M5 Ultra · llama.cpp Metal · Qwen3-0.6B-Base

The stock score asks how well a calibration predicts a step at an unseen
batch size and length. A second question matters when a serving queue
contains short chats and long documents. Holding the total cache length
fixed, does mixing the two behave more like a uniform batch at the mean
length or one at the longest length?

[llama.cpp v1.3.0](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/src/llama-kv-cache.cpp#L1451-L1465)
takes a maximum over the streams after rounding their occupied extents
up to 256. That predicts a common graph extent. It leaves open how much
work a masked attention kernel will actually do. The prediction to test
is that **the longer uniform batch is closer** in wall time.

## Split fixed before capture

One device, one model, full F16 GGUF conversion of the BF16 weights
(1-D parameters may stay F32), F16 keys and values, 4,096 slots per
sequence, separate KV streams, all layers offloaded and Flash Attention
requested. All lengths below count live tokens per sequence immediately
before timing. Use the full Cartesian product in each row.

| Purpose | Batch sizes | Live lengths | Cells |
| --- | --- | --- | ---: |
| Fit, uniform | 4, 8, 12, 16 | 320, 1856, 3392 | 12 |
| Score, uniform | 6, 10, 14 | 576, 1088, 1600, 2112, 2624, 3136 | 18 |
| Mixed diagnostic | 6, 10, 14 | 1088, 1600, 2112, 2624 | 12 |

For a mixed cell with mean L, put half the sequences at L − 512 and
half at L + 512. At fixed batch all three uniform controls (short,
mean, long) are in the same block. All starting lengths sit 64 tokens
past a multiple of 256, so the measured window never crosses the next
padding boundary.

## Capture

1. Publish this protocol and the capture sources before any timing.
   First check the program on a separate batch of 2, with uniform
   lengths 448, 960, 1472 and the corresponding mixture. Only test
   correctness, device choice and file structure there. Keep this
   preflight out of both splits.
2. Measure the device again with the [M5 Pro Metal and MPS
   suite](../m5_pro/capture.swift) from #466, changing only the device
   and core-count guards and messages. Three launches in the suite's
   original orders. Use the [same reduction](../m5_pro/replay.py)
   including its unused control shapes. The machine file describes an
   MPS F16 profile. Its group efficiencies cannot replace the MLX BF16
   ones in #501. No timings from the MLX experiment enter this study.
3. Capture 12 fit blocks. Fit and publish the calibration and its
   predictions for all 18 uniform test cells before launching a held-out
   block. Then record 12 test blocks, each containing all uniform and
   mixed cells. No early stopping or filtering by timing. If the setup
   fails, record the reason, keep the failed split out and start the
   complete affected split again. Never refit after seeing test values.
4. Each adjacent pair of blocks uses the same synthetic teacher-forced
   token histories and opposite traversal orders, including batch order.
   Swap the long and short streams in the second block. The Python
   [schedule](length_plan.py) uses seed 501033 and six permutations per
   split. Record every duration. Other applications may be active on this
   desktop.

Each batch size in a block starts in a fresh process. Each cell begins
with a cleared cache. Fill one sequence at a time in chunks of up to
512. Follow with eight unmeasured synchronous steps. Time 64 full
vocabulary steps, requesting a logit vector for every sequence on every
step. The clock includes batch construction and synchronization. It
excludes prefill, sampling and the final logit comparison. This tests
resident forward time under replay. It cannot measure a user's first
token or streaming latency.

Check every sequence's first and last positions before and after the
timed window. At the last step require finite logits. Within a process,
compare each repeated (sequence ID, length) against the first final
logits for exactly the same tokens. Record the maximum absolute
difference across the vocabulary, count unequal entries and top-token
disagreements. Retain discrepancies in the report.

## Primary score

Use the standard `lamport calibrate kit` and `calibrate fit` pipeline.
Supply all 99 post-warmup read durations (3 sizes × 11 samples × 3
launches) in GPU seconds with logical input bytes. From the resulting
bandwidth-only fit get the single device's stage time at live length
plus 32, matching the stock predictor. Fit the two step-overhead
terms with all 12 uniform training cells. Leave layers and links
empty. No tuning on the 18 held-out cells.

Each cell's observed TPOT is the median of 12 block means, in seconds.
Use one point per cell, `single_batch=true`, `osl=64`. Report the
unmodified Challenge 2 scorer, signed errors, worst error and the
uncalibrated score. Check sensitivity by omitting the same reversal
pair in both splits, holding the device captures fixed. These six
checks are diagnostics. The full-data score stands.

## Mixed-length check

In every block subtract the absolute distance to the long control
from the absolute distance to the mean control, using window means.
Positive favors long. Report the median paired difference in each of
12 cells, the number favoring long, and whether the conclusion holds
in both stream assignments. Also report both distances and the
mixed-to-mean time ratio. This compares measured times. No mixed point
enters the public calibration or the scorer. A result favoring neither
control is informative.

This uses the same physical Mac and checkpoint as #501. #356 and #513
motivate the separate bandwidth and step measurements. Their data
are outside this experiment. OpenAI Codex designed and is running this
study with authorization from @yonabeya.
