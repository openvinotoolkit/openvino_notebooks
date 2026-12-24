# Qwen3-TTS Text-to-Speech with OpenVINO™

Qwen3-TTS is a state-of-the-art text-to-speech model developed by Alibaba's Qwen team. It offers high-quality speech synthesis with support for multiple languages, voice cloning, and voice design features.
Qwen3-TTS covers 10 major languages (Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, and Italian) as well as multiple dialectal voice profiles to meet global application needs. In addition, the models feature strong contextual understanding, enabling adaptive control of tone, speaking rate, and emotional expression based on instructions and text semantics, and they show markedly improved robustness to noisy input text. Key features:

* **Powerful Speech Representation**: Powered by the self-developed Qwen3-TTS-Tokenizer-12Hz, it achieves efficient acoustic compression and high-dimensional semantic modeling of speech signals. It fully preserves paralinguistic information and acoustic environmental features, enabling high-speed, high-fidelity speech reconstruction through a lightweight non-DiT architecture.
* **Universal End-to-End Architecture**: Utilizing a discrete multi-codebook LM architecture, it realizes full-information end-to-end speech modeling. This completely bypasses the information bottlenecks and cascading errors inherent in traditional LM+DiT schemes, significantly enhancing the model’s versatility, generation efficiency, and performance ceiling.
* **Extreme Low-Latency Streaming Generation**: Based on the innovative Dual-Track hybrid streaming generation architecture, a single model supports both streaming and non-streaming generation. It can output the first audio packet immediately after a single character is input, with end-to-end synthesis latency as low as 97ms, meeting the rigorous demands of real-time interactive scenarios.
* **Intelligent Text Understanding and Voice Control**: Supports speech generation driven by natural language instructions, allowing for flexible control over multi-dimensional acoustic attributes such as timbre, emotion, and prosody. By deeply integrating text semantic understanding, the model adaptively adjusts tone, rhythm, and emotional expression, achieving lifelike “what you imagine is what you hear” output.

<p align="center">
    <img src="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/overview.png" width="80%"/>
<p>

More details can be found in the original [repository](https://github.com/QwenLM/Qwen3-TTS) and [model card](https://huggingface.co/collections/Qwen/qwen3-tts)

In this tutorial, we will:
1. Install required dependencies
2. Export a Qwen3-TTS model with Optimum Intel
3. Generate speech using `Text2SpeechPipeline` from OpenVINO GenAI with CustomVoice, VoiceDesign, or Base voice cloning
4. Build an interactive Gradio demo for text-to-speech


### Installation Instructions

The notebook installs the export and inference dependencies in its own virtual environment. It exports to a new `-genai-ov` directory instead of reusing IR files created by the previous notebook-specific exporter.

Select CPU, GPU, or AUTO on a system with a GPU. The notebook disables fallback at startup and during inference for AUTO so the GenAI pipeline can reset its model state.

We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/README.md#-installation-guide).
<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/qwen3-tts/README.md" />
