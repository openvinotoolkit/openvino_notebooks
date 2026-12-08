# Laya Decision Models with OpenVINO™

[Laya](https://huggingface.co/convaiinnovations/laya) is a multilingual, non-autoregressive **System 1 decision model** from [Convai Innovations](https://huggingface.co/convaiinnovations). Instead of generating text token by token, it scores answer options in a single forward pass, which makes it a fast and reliable building block for routing, triage and filtering tasks:

* **Single-pass decisions**: no autoregressive decoding — one forward pass scores all answer options at once.
* **No hallucinations by design**: the model never generates free-form text, it only scores the options you provide.
* **Three question types**: `choice` (pick one of N options), `score` (rate on a fixed scale) and `noul` (none-of-the-above / binary uncertainty).
* **Calibrated probabilities**: trained and calibrated with RLCD (RL from Contrastive Distillation), so confidence scores are meaningful.
* **Multilingual**: strong out-of-the-box quality in English plus 100+ other languages.

More details can be found in the original [model card](https://huggingface.co/convaiinnovations/laya).

In this tutorial, we will:
1. Install required dependencies
2. Download the Laya checkpoint from the Hugging Face Hub
3. Convert the model to OpenVINO IR with `optimum-intel`, choosing between fp16, int8 and int4 weight compression
4. Run an email-triage example with the official `system_one` API on CPU or Intel GPU and measure inference latency
5. Cut latency on Intel GPU with static-shape buckets and a split QKV projection, and check that decisions stay the same (identical for `fp16` on the evaluated sample; validate `int8`/`int4` on your own data)
6. Triage custom emails interactively

The notebook installs `optimum-intel` from a pinned commit (`b8b312d`) of the [fork branch `laya`](https://github.com/xiangfuxwang/optimum-intel-dev/tree/laya) that adds Laya export and inference support, until it is upstreamed. The commit is pinned because the GPU optimization relies on internals of the fork.

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/laya-decision-models/README.md" />
