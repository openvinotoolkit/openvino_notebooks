# OpenHLM with OpenVINO

This experimental notebook converts the official OpenHLM 12-task pi0.5
checkpoint into OpenVINO prefix and denoising models and compares their
outputs with precision-matched PyTorch on synthetic inputs and on frames from
the public OpenHLM-data set.

Run [openhlm.ipynb](openhlm.ipynb) from Jupyter on Python 3.11 (tested; 3.10
and 3.12 also have wheels for every pinned package). Python 3.13 and 3.14 are
not supported: OpenHLM requires `numpy<2`, which has no wheel for them. Its first
cell creates a notebook-local virtual environment and installs the
dependencies there. If the Jupyter environment already provides Transformers
4.53.2, pip keeps that copy and the notebook patches it in place.
Set `OPENHLM_WORKDIR` before starting Jupyter to choose where source,
checkpoint, and IR files are stored. The notebook pins the upstream code and
checkpoint revisions and applies OpenHLM's Transformers patch to the
Transformers copy it imports. Allow at least 30 GiB of free disk space. A
first GPU run used 22.5 GiB: the 7 GiB checkpoint, the 13 GiB FP32 IR and
the 2.3 GiB notebook environment. `RUN_INT8` adds about 4 GiB. On the test
system (62 GiB RAM), a run used about 27 GiB of host memory with CPU selected
(the default when no GPU is found) and 29–31 GiB on the integrated GPU,
whose buffers also live in system memory. Peak resident set size reads
higher (31–46 GiB) because it also counts the memory-mapped IR and
checkpoint files, which the system can reclaim. From a clean environment
(new Python 3.12 environment, nothing cached), the GPU run took 8.8 minutes,
including 1 minute of package installation and 1.4 minutes for the source
and checkpoint downloads. With downloads cached, the first GPU run took
about 6.3 minutes with the IR written to disk (5.6 minutes when written to a
RAM disk). Its first compilation was slower than later ones (34–38 s instead
of 6–8 s). Later GPU runs reuse the IR and took about 4.2–4.8 minutes, and a
CPU run took about 7 minutes. About 2.3 minutes of each run is the PyTorch
FP32 reference for the 12 smoke-test frames.
The FP32 IRs occupy about 13 GiB in `ir-fp32`, separate from any earlier
mixed-precision export. Conversion, and INT8 compression in `ir-int8`, write
into a `.partial` subdirectory and move the files into place only after
both IRs are saved. If either step is interrupted, the notebook repeats it on
the next run and replaces the leftover `.partial` directory. Review the
upstream code, checkpoint, and component
licenses before use. The OpenHLM code is Apache-2.0 and its model and data
cards state MIT, but the upstream NOTICE also applies the Gemma Terms of Use
to the PaliGemma-derived weights.

On the Intel Arc B390 with OpenVINO 2026.0, the GPU plugin promoted the original
graph's BF16 operations to FP32. The padding masks still matched, but precision
differences in the prefix cache and denoiser grew during the final denoising
steps on shortened synthetic prompts. For the worst case in the original
comparison, changing precision in PyTorch alone reproduced the discrepancy
(about 0.480 max absolute error).

The notebook now exports FP32 weights, keeps the KV cache in FP32, and defaults
to the FP32 inference hint. Both models executed on `GPU.0`, and maximum
absolute error versus FP32 PyTorch was below 0.00017 across 16 synthetic cases.
The notebook also reports the separate difference from checkpoint-native
PyTorch; FP32 does not reproduce the original BF16 trajectory.

### Reduced precision on GPU

Both components ran on `GPU.0` in each configuration below. Error is the
worst absolute difference from FP32 PyTorch across 16 synthetic cases. The
median is from five warm runs of the three-camera case, including transfers
and ten denoising steps but not compilation.

| Configuration | Combined weights | Warm median | Worst absolute error |
| --- | ---: | ---: | ---: |
| FP32 | 12.09 GiB | 1.024 s | 0.000155 |
| FP16 hint | 12.09 GiB | 0.315 s | 0.0536 |
| Mixed (`precision_hint="mixed"`) | 12.09 GiB | 0.477 s | 0.0541 |
| INT8, all weights, FP32 hint | 3.03 GiB | 1.161 s | 1.639 |
| INT8, all weights, FP16 hint | 3.03 GiB | 0.231 s | 1.636 |

The FP16 hint changes execution precision, not the on-disk IR. Four FP16
cases exceeded 0.03 maximum error, all with shortened prompts. The INT8 rows
use NNCF symmetric, per-channel weight-only compression of every weight, not
full INT8 activation quantization. All 16 INT8 cases exceeded 0.03 under both
hints. The hybrid INT8 recipe that the notebook now uses (see the real-frame
results) was evaluated on real frames only, not on these synthetic cases. The
mixed mode met the FP32 checks (maximum error below 0.001, mean
below 0.0001) on all 11 full-prompt cases, with a worst maximum error of
0.00059. Its five failures are the shortened-prompt stress cases described
below. Tokenized task prompts are not exempt. Across 96 draws (eight pi0 and
pi0.5 prompts, two image sets, six noise seeds), mixed exceeded 0.001 versus
GPU FP32 in 36 draws and reached 0.37 in the worst. Keep FP32 as the default.

#### What drives the error

The OpenHLM checkpoint is stored in BF16. Running it in checkpoint-native
BF16 PyTorch instead of FP32 already moves the outputs (maximum absolute
error per case) by 0.0065 to 0.48 on the 16 synthetic cases, and by up to
2.03 on the tokenized-prompt draws. This per-case BF16 deviation is used
below as a model noise floor.

- **Input conditioning:** some inputs amplify any numerical difference,
  whatever its source.
  - *Same cache error, different output error.* Mixed mode's prefix-cache
    error is about the same on all 16 cases: relative RMS of 0.12% to 0.14%
    for image rows and 0.06% to 0.12% for text rows. Its output error
    still ranges from 0.0003 to 0.054.
  - *Any noise is amplified.* Random cache noise with the same RMS moves
    the stress-case outputs by 0.024 to 0.26, versus at most 0.0009 on the
    other cases. FP32-level noise (1e-6 relative) is amplified as well.
  - *Growth is in the last two Euler steps.* In four probed cases, a
    perturbation of the initial noise shrinks to about 0.2 of its size by
    t = 0.2. It then grows to 0.78 to 1.30 on three stress cases, but
    shrinks to 0.03 on a well-conditioned case.
  - *Ten steps do not resolve the flow there.* On the stress cases the
    ten-step result differs from a 40-step solution by 1.1 to 1.5, versus
    0.055 on a well-conditioned case. The learned velocity field is steep
    near the end of the flow.
  - *Not limited to shortened prompts.* Tokenized task prompts are
    affected with some noise draws. On the most sensitive draw, even GPU
    FP32 differed from FP32 PyTorch by 0.0028.

- **FP16:** no infinities or NaNs occurred on the synthetic cases, but one
  of 240 real frames produced all-NaN actions (see the real-frame results).
  The error is precision loss from three sources:
  - *Sinusoidal angles.* The rotary embedding angle (`inv_freq * position`)
    is computed in FP16, so layer-0 key error grows with token position
    from 1% to 8% while value error stays at 0.24%. The denoiser's FP64
    time embedding reaches a phase of about 1571 rad, where adjacent FP16
    values are 1.0 apart. Fixing both lowers the FP16 denoiser's worst
    error from 0.054 to 0.0098.
  - *RMS normalization fusion.* The GPU plugin fuses the RMS norm pattern
    into an FP16 primitive even when its source operations are marked to
    stay in FP32.
  - *Weight GEMM rounding.* The remaining error is spread across the vision,
    language, and expert layers. Pinning any single region to FP32 did not
    remove it, and keeping every MatMul in FP32 ran no faster than FP32.

  `precision_hint="mixed"` runs only multi-row weight MatMuls in FP16. It
  keeps every other operation in FP32 with `precise_0` runtime info,
  rebuilds the time embedding in FP32, and replaces `Power(x, 2)` with
  `x * x` so that RMS fusion does not apply.

  On ill-conditioned inputs the flow amplifies the remaining GEMM rounding,
  and no FP16 placement fixes that:
  - Meeting 0.001 there would need a cache error of about 5e-5 relative,
    below the FP16 rounding unit of 4.9e-4.
  - An FP32 prefix with a near-FP32 denoiser still failed three of the
    five stress cases.
  - Across the 16 synthetic cases and 96 tokenized-prompt draws, mixed
    error stayed at or below 0.42 times the BF16 noise floor (median about
    0.04 on the 96 draws).
  - A runtime check could rerun the denoiser from perturbed noise and fall
    back to FP32 when the output moves too much. It fell back on 25% of
    draws and still missed a 0.012 error. Estimated from component timings,
    it would average about 0.96 s, close to FP32.

  The GPU does not support BF16 inference precision.
- **INT8:** per-channel INT8 weights have a relative RMS error of about
  1.3% to 1.7%, coarser than BF16 rounding. Group-wise INT8 (32 values per
  group) only lowers this to about 0.7%. The language-model layers are the
  most sensitive: compressing them alone reached about 3 times the noise
  floor. The token embedding alone also reproduced the 1.64 maximum error.
  On real frames the embedding is also the largest single source (see
  "Remediating the INT8 error").

| INT8 scope (NNCF weight-only, FP32 hint) | Combined weights | Worst error | Cases within BF16 floor |
| --- | ---: | ---: | ---: |
| All layers, symmetric | 3.03 GiB | 1.639 | 0 / 16 |
| All layers, asymmetric | 3.03 GiB | 1.754 | 0 / 16 |
| Vision + language + expert layers, symmetric | 3.53 GiB | 0.455 | 4 / 16 |
| Language-model layers only, asymmetric | 4.30 GiB | 0.445 | 4 / 16 |
| Vision layers only, asymmetric | 5.66 GiB | 0.193 | 16 / 16 |
| Action-expert layers only, symmetric | 5.65 GiB | 0.055 | 16 / 16 |

Combined weights in this table count uncompressed weights at FP16 size
(6.05 GiB with no INT8). None of the INT8 configurations met the FP32 checks.
The two scopes that stayed within the noise floor save only about 0.4 GiB
and are not faster. Because results change between symmetric and
asymmetric modes on the shortened-prompt cases, they are not robust
defaults.

**Recommendation.** Use FP32 when outputs must match FP32 PyTorch in every
case. `precision_hint="mixed"` is about 2.1 times faster and passed the
real-frame gate below on all 240 frames; on ill-conditioned synthetic inputs
individual outputs can still differ by up to 0.37, while staying within 0.42
times the checkpoint's own BF16 deviation. The plain FP16 hint is about 3.2
times faster, but it produced all-NaN actions on one of 240 real frames and
meets the strict FP32 checks on no synthetic case; do not use it without a
finite-output check. INT8 compression of every weight failed the real-frame
gate in every tier. The hybrid INT8 recipe that keeps the token embedding,
the adaRMS modulation and the language-model attention weights in FP16
(3.78 GiB, about 38% smaller than 6.05 GiB) passed the 120- and 240-frame
tiers with the FP32 hint and with the mixed hint (2.4 times faster than FP32).
Do not combine INT8 with the plain FP16 hint: on the frame where FP16 gives
NaN, INT8 gives a finite but wrong action chunk that a finite-output check
does not catch.

### Validation on real robot frames

The final section of the notebook runs frames from
[OpenHLM/OpenHLM-data](https://huggingface.co/datasets/OpenHLM/OpenHLM-data)
(`g1_HLM-12_full_teleop`, MIT license, pinned revision
`fe7f13138d0a22a2a2b06b775e4effef9eb54903`) through the checkpoint. Inputs
follow the openpi pi0.5 pipeline: quantile-normalized state discretized into
the prompt, the task text, three camera images, and the checkpoint's quantile
action unnormalization. [validation_manifest.json](validation_manifest.json)
fixes 20 frames for each of the 12 tasks, each from a different episode, and
is verified by SHA-256 (`355cc9fc…6c53fe`) on load. Each frame is a
row-group range read of about 14 MB, cached locally. All variants receive
identical images, prompts, and initial noise.

The tiers and the gate follow the validation of the Polyglot-Lion speech
notebook ([openvino_notebooks#3896](https://github.com/openvinotoolkit/openvino_notebooks/pull/3896)):

| | PR 3896 | This notebook |
| --- | --- | --- |
| Smoke test | 1 clip, 4 for compressed variants; not an accuracy claim | 12 frames (1 per task) |
| Evaluation | 256 clips (64 per language) plus 40 newly reserved clips | 120 frames (10 per task) and 240 frames (20 per task); no held-out slice exists |
| Groups | 4 languages | 12 tasks |
| Metric | WER or CER | Mean absolute error against the recorded demonstration actions (physical units, 50-step chunk) |
| Gate | Each language within +2 percentage points of PyTorch and of the same-device FP16 baseline; end-of-sequence required | Every output finite, and each task within +2% (relative) of PyTorch FP32 and of same-device OpenVINO FP32 |
| Diagnostics | Logit cosine, RMSE, top-1 | Median and maximum absolute difference from PyTorch FP32 (normalized units) |

The 2% budget is a chosen threshold that mirrors PR 3896's +2 point budget;
it is not derived from task success. The passing variants in that PR stayed within
about 2% relative of PyTorch, and its failing full INT8 variant changed by
about 23% relative.

Results on Intel Arc B390, OpenVINO 2026.0 (`SAMPLES_PER_TASK = 20`; PyTorch
FP32 mean demonstration error 0.006802). Change is in the mean demonstration
error relative to PyTorch FP32 with a paired 95% bootstrap interval; times are
warm medians per frame. Statistics exclude non-finite frames, which fail the
gate.

| Variant | Change (95% CI) | Worst task | Median / worst max abs diff | Non-finite frames | s/frame | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| OpenVINO FP32 | +0.000% | +0.000% | 1e-6 / 0.0004 | 0 | 1.03 | pass |
| Mixed | +0.004% (−0.002, +0.009) | +0.018% | 0.00052 / 0.030 | 0 | 0.48 | pass |
| FP16 hint | +0.033% (+0.001, +0.068) | +0.134% | 0.00091 / 0.118 | 1 | 0.32 | fail |
| INT8 hybrid, FP32 hint | +0.093% (−0.21, +0.37) | +0.724% | 0.0063 / 1.85 | 0 | 1.16 | pass |
| INT8 hybrid, mixed hint | +0.831% (+0.47, +1.19) | +1.596% | 0.012 / 2.01 | 0 | 0.42 | pass |
| INT8 hybrid, FP16 hint | +2.639% (+0.30, +7.15) | +23.682% | 0.012 / 2.01 | 0 | 0.24 | fail |
| INT8 all weights, FP32 hint | +2.015% (+1.53, +2.56) | +3.113% | 0.014 / 1.94 | 0 | 1.16 | fail |
| INT8 all weights, FP16 hint | +2.688% (+2.09, +3.38) | +3.322% | 0.019 / 2.01 | 0 | 0.23 | fail |
| Checkpoint-native BF16 (PyTorch) | +0.630% (+0.37, +0.98) | +2.412% | 0.0070 / 1.76 | 0 | n/a | fail |

"INT8 hybrid" is the notebook's `compress_weights_int8` default: symmetric
per-channel INT8 everywhere except the token embedding, the adaRMS modulation
MatMuls (`norm.dense`) and the language-model attention projections, which
are stored as FP16. It is 3.78 GiB, versus 3.03 GiB when every weight is INT8.

Gate verdicts by tier, with the worst task's change from PyTorch FP32 in
parentheses for failures and passes alike:

| Variant | Smoke (12 frames) | Slice (120) | Full (240) |
| --- | --- | --- | --- |
| FP32 | pass | pass | pass |
| Mixed | pass (+0.09%) | pass (+0.02%) | pass (+0.02%) |
| FP16 | pass (+0.23%) | pass (+0.16%) | fail (1 NaN frame) |
| INT8 hybrid, FP32 hint | fail (+2.7%) | pass (+0.72%) | pass (+0.72%) |
| INT8 hybrid, mixed hint | fail (+5.0%) | pass (+1.83%) | pass (+1.60%) |
| INT8 hybrid, FP16 hint | fail (+6.5%) | fail (+2.3%) | fail (+23.7%) |
| INT8 all weights, FP32 hint | fail (+8.0%) | fail (+4.2%) | fail (+3.1%) |
| INT8 all weights, FP16 hint | fail (+10.3%) | fail (+5.7%) | fail (+3.3%) |

With one frame per task, a single frame moves a task's error by several
percent, so the smoke tier cannot resolve a 2% budget for a variant whose
outputs differ at the 1% level; it fails for every INT8 variant. Treat it as a
check that the pipeline runs, as PR 3896 does.

- **FP16 hint:** the one non-finite frame (task 2, episode 105, frame 703)
  is deterministic. The prefix's last-layer key/value cache became non-finite
  at one text-token position, and the denoiser output was all NaN. Mixed,
  FP32, and INT8 with the FP32 or mixed hint were finite and accurate on that
  frame. The frame is not in the 120-frame slice, so the slice passes. On the
  other 239 frames FP16 stayed close to FP32 (worst task +0.13%), but its
  maximum output difference exceeds 0.001 on 103 of them.
- **Mixed:** six frames exceed 0.001 maximum difference (worst 0.030, at most
  0.15 times that frame's BF16 deviation).
- **INT8, every weight:** the demonstration error is higher on 12 of 12 tasks
  with both hints, and the median output difference is two to three times the
  BF16 deviation. Three frames (FP32 hint) and six frames (FP16 hint) differ
  by more than 0.5. Only one frame (also in the BF16 outliers) is far from FP32
  under BF16 as well. The others are frames where the policy is bimodal:
  different noise draws of FP32 already differ by about 2.0, and INT8 lands in
  the other mode for the same noise. Under a 5% budget this recipe would pass
  the slice and full tiers with the FP32 hint and only the full tier with the
  FP16 hint, so its verdict depends on the budget.
- **INT8 hybrid:** with the FP32 hint the change is +0.09% (the interval
  spans zero), the median output difference is about the BF16 deviation's
  size (0.0063 versus 0.0070), and 164 of 240 frames are within the per-frame
  BF16 gap. With the mixed hint the change is +0.83%, higher on 12 of 12
  tasks, and the worst task (+1.60% full, +1.83% slice) is within the 2% budget
  by a small margin. Three frames (FP32 hint) and five frames (mixed hint)
  still differ from PyTorch FP32 by more than 0.5. With the FP16 hint, frame
  703 gives a finite but wrong chunk (error 0.0385 versus 0.0054 for PyTorch,
  maximum difference 0.315), which moves task 2 by +23.7%.
- **Sampling noise:** nine noise draws of OpenVINO FP32 on the same frames
  change the overall demonstration error by up to +5.2% (standard deviation
  1.7% of the mean; per task a median of 4.3% and at most 9.6%). A budget of
  2% is meaningful only because every variant shares its noise draw with the
  baseline. The checkpoint-native BF16 run fails the full-tier gate, at +2.4% on
  its worst task, which shows how strict the budget is.
- **Time:** INT8 weights with the FP32 hint (1.16 s) are slower than FP32
  (1.03 s); the benefit is size. With the mixed hint, the hybrid is 0.42 s,
  slightly faster than mixed with FP16 weights (0.48 s), and 2.4 times faster
  than FP32.

#### Remediating the INT8 error

The all-INT8 failure is concentrated in a few layer groups. Sensitivity sweep
on the first 60 frames (5 per task), FP32 hint, with only the named group
compressed to symmetric per-channel INT8; change in mean demonstration error
relative to PyTorch FP32:

| Group compressed | Change |
| --- | ---: |
| Every group | +1.57% |
| Token embedding (527 M weights) | +1.02% |
| Language-model attention | +0.15% |
| adaRMS modulation (denoiser) | +0.12% |
| Language-model MLP, expert MLP and attention, vision, small projections | −0.14% to −0.01% |

At 60 frames, differences below about 0.2% are not distinguishable from zero.
The embedding dominates. A plausible reason, which I did not test, is that
text and state tokens enter the model through it directly, with no averaging
over many weights. Its row-wise INT8 error is about 1.7% relative RMS (median
over the 94 distinct tokens in the prompts of 60 manifest frames, measured on
the weights alone). Candidate recipes on all 240 frames, compressed in memory
by the study harness (the first row is the earlier exported IR), with the
paired change and the worst task against PyTorch FP32:

| Recipe | Weights | FP32 hint | Mixed hint | FP16 hint |
| --- | ---: | --- | --- | --- |
| Every weight INT8 | 3.03 GiB | +2.02% / +3.11% | not run | +2.69% / +3.32% |
| Embedding FP16 | 3.52 GiB | +0.70% / +1.14% | +1.65% / +2.48% | +1.48% / +2.23% |
| Embedding, adaRMS, LM attention FP16 | 3.78 GiB | +0.09% / +0.73% | +0.72% / +1.42% | +2.64% / +23.7% |

The third row is the shipped recipe. The exported IR, measured through the
notebook's code path, gave +0.83% / +1.60% with the mixed hint and the same
+0.09% / +0.72% with the FP32 hint; the exported IR stores the embedding as
FP16, and I did not isolate the source of the small mixed-hint difference.
Keeping only the embedding in FP16 removes most of the error but
fails the gate with the mixed and FP16 hints; the other two groups cost 0.26
GiB and restore the margin. Running the embedding-only recipe with the prefix
and denoiser at different precisions gave +0.96% (FP16 denoiser, FP32 prefix)
and +1.27% (FP16 prefix, FP32 denoiser) against +0.70% (both FP32) and +1.48%
(both FP16), so both components add error when INT8 weights are combined with
FP16 execution. I did not isolate the cause.

What did not help or was not tried: NNCF rejects group-wise INT8 ("INT8
modes require per-channel quantization"), and asymmetric INT8 for every weight
(+1.30% at 60 frames) or only the embedding (+0.51% alone) reduced the error
only partly. Quantizing the embedding group-wise would halve its weight error
(median relative RMS 0.89% at 64 values per group, 0.73% at 32, versus 1.74%
row-wise, measured on the weights only), which could recover about 0.5 GiB,
but needs a custom gather-then-dequantize graph and was not tried end to end.
The choice of which groups to keep in FP16 was informed by these same
frames, so the hybrid's pass is an optimistic estimate; no held-out frames
exist in the public data set.

Limits of this validation:
- The frames come from the checkpoint's own training data; the public data
  set has no held-out split. Demonstration error measures imitation, not task
  success or safety, and the gate uses one noise draw per frame.
- One Linux host and one OpenVINO release (2026.0): GPU (Arc B390 iGPU) and
  CPU (Core Ultra X7 358H), one 240-frame manifest. NPU and Windows were not
  tested. The notebook's default run is the 12-frame smoke test, which is not
  an accuracy claim.
- On CPU, OpenVINO FP32 passed every tier on the 240 frames (worst task
  +0.00005%, 10.4 s per frame). The notebook offers reduced precision and
  INT8 on GPU only. With default CPU settings, the INT8 hybrid IR failed the
  gate (+1.35%, worst task +2.53%; 5.2 s per frame) because the CPU plugin
  also quantizes activations to INT8 at run time
  (`DYNAMIC_QUANTIZATION_GROUP_SIZE` 32). With that set to 0, its output
  matched GPU INT8 within 3.4e-6 on six frames, but at 11.6 s per frame it
  was slower than CPU FP32.
- The INT8 hybrid recipe was selected using these same frames, so its pass is
  optimistic; the worst-task margin with the mixed hint (+1.60% against a 2%
  budget) is small. On 120 further frames (10 per task) from episodes outside
  the manifest, scored against PyTorch FP32 on XPU, every variant passed. The
  worst task was +1.04% for the INT8 hybrid with the FP32 hint and +1.29% with
  the mixed hint. These frames are also training data. FP16 produced no
  non-finite output there, which does not clear its failure above.
- Compiling INT8 models repeatedly in one process failed with
  `CL_OUT_OF_RESOURCES` on this setup: the fourth in a row, or the fifth model
  after FP32, mixed, and FP16 models. Six consecutive FP32 or FP16 compilations
  succeeded. The notebook therefore requires `RUN_REDUCED_PRECISION = False`
  when `RUN_INT8 = True`; run INT8 in a fresh kernel.
- Reproducing the reference for all 240 frames takes about 50 minutes of CPU
  time (about 12 s per frame).

All errors in the synthetic sections are on normalized outputs, not physical
actions. NPU execution, task success, and closed-loop behavior have not been
validated. The notebook must not be used to control a robot.

## Installation instructions
This is a self-contained example that relies solely on its own code.</br>
We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/openhlm/README.md" />
