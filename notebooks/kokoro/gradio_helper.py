from pathlib import Path
from typing import Callable, Optional

import gradio as gr
import numpy as np
import openvino as ov
import requests

# A Kokoro voice pack name starts with a language letter and a gender letter, e.g. `af_heart` or `jf_alpha`, so the
# language that the pipeline needs follows from the selected voice.
VOICE_LANGUAGES = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "zh",
}

# The two languages that the pipeline cannot convert to phonemes itself.
PHONEME_LANGUAGES = {"zh", "ja"}

# The pipeline has no Chinese or Japanese text front end, so these voices are offered only when the caller passes a
# grapheme-to-phoneme function that produces the phonemes instead.
PHONEME_CHOICES = {
    "🇨🇳 🚺 Xiaobei": "zf_xiaobei",
    "🇨🇳 🚺 Xiaoni": "zf_xiaoni",
    "🇨🇳 🚺 Xiaoxiao": "zf_xiaoxiao",
    "🇨🇳 🚺 Xiaoyi": "zf_xiaoyi",
    "🇨🇳 🚹 Yunjian": "zm_yunjian",
    "🇨🇳 🚹 Yunxi": "zm_yunxi",
    "🇨🇳 🚹 Yunxia": "zm_yunxia",
    "🇨🇳 🚹 Yunyang": "zm_yunyang",
    "🇯🇵 🚺 Alpha": "jf_alpha",
    "🇯🇵 🚺 Gongitsune": "jf_gongitsune",
    "🇯🇵 🚺 Nezumi": "jf_nezumi",
    "🇯🇵 🚺 Tebukuro": "jf_tebukuro",
    "🇯🇵 🚹 Kumo": "jm_kumo",
}

# Short Chinese and Japanese prompts for the random quote button: classical poems and proverbs, which are public
# domain, while the downloaded quote list is English text.
PHONEME_QUOTES = {
    "zh": [
        "海内存知己，天涯若比邻。",
        "会当凌绝顶，一览众山小。",
        "春眠不觉晓，处处闻啼鸟。",
    ],
    "ja": [
        "七転び八起き。",
        "明日は明日の風が吹く。",
        "猿も木から落ちる。",
    ],
}


def make_demo(pipeline, model_dir: Path, phonemize: Optional[Callable[[str, str], str]] = None):
    model_dir = Path(model_dir)
    speaker_embedding_shape = pipeline.get_speaker_embedding_shape()

    def load_voice(voice: str) -> ov.Tensor:
        voice_path = model_dir / "voices" / f"{voice}.bin"
        data = np.fromfile(voice_path, dtype=np.float32)
        expected_size = int(np.prod(speaker_embedding_shape))
        if data.size != expected_size:
            raise ValueError(f"Voice embedding has {data.size} values, but the model expects " f"{expected_size} for shape {tuple(speaker_embedding_shape)}")
        return ov.Tensor(data.reshape(speaker_embedding_shape))

    def get_audio_data(speech: ov.Tensor) -> np.ndarray:
        try:
            return np.asarray(speech.data, dtype=np.float32).reshape(-1)
        except RuntimeError:
            host_tensor = ov.Tensor(speech.element_type, speech.shape)
            speech.copy_to(host_tensor)
            return np.asarray(host_tensor.data, dtype=np.float32).reshape(-1)

    def generate(text: str, voice: str = "af_heart", speed: float = 1.0):
        if not text or not text.strip():
            raise gr.Error("Enter the text to synthesize")
        if not voice:
            raise gr.Error("Select a voice")
        speaker_embedding = load_voice(voice)
        language = VOICE_LANGUAGES.get(voice[0], "en-us")
        if language in PHONEME_LANGUAGES:
            # `zh` and `ja` have no text front end in the pipeline, so the phonemes come from the caller.
            if phonemize is None:
                raise gr.Error(f"The {language} voices need a phoneme front end, and this demo was not given one")
            result = pipeline.generate(
                phonemize(text=text, language=language),
                speaker_embedding,
                language=language,
                input_type="phonemes",
                speed=float(speed),
            )
        else:
            result = pipeline.generate(
                text,
                speaker_embedding,
                language=language,
                speed=float(speed),
            )
        audio = get_audio_data(result.speeches[0])
        return result.output_sample_rate, audio

    if not Path("en.txt").exists():
        r = requests.get("https://huggingface.co/spaces/hexgrad/Kokoro-TTS/raw/main/en.txt", timeout=30)
        r.raise_for_status()
        with open("en.txt", "w") as f:
            f.write(r.text)
    with open("en.txt", "r") as r:
        random_quotes = [line.strip() for line in r]

    def get_random_quote(voice: str = "af_heart"):
        language = VOICE_LANGUAGES.get(voice[0], "en-us") if voice else "en-us"
        return str(np.random.choice(PHONEME_QUOTES.get(language, random_quotes)))

    CHOICES = {
        "🇺🇸 🚺 Heart ❤️": "af_heart",
        "🇺🇸 🚺 Bella 🔥": "af_bella",
        "🇺🇸 🚺 Nicole 🎧": "af_nicole",
        "🇺🇸 🚺 Aoede": "af_aoede",
        "🇺🇸 🚺 Kore": "af_kore",
        "🇺🇸 🚺 Sarah": "af_sarah",
        "🇺🇸 🚺 Nova": "af_nova",
        "🇺🇸 🚺 Sky": "af_sky",
        "🇺🇸 🚺 Alloy": "af_alloy",
        "🇺🇸 🚺 Jessica": "af_jessica",
        "🇺🇸 🚺 River": "af_river",
        "🇺🇸 🚹 Michael": "am_michael",
        "🇺🇸 🚹 Fenrir": "am_fenrir",
        "🇺🇸 🚹 Puck": "am_puck",
        "🇺🇸 🚹 Echo": "am_echo",
        "🇺🇸 🚹 Eric": "am_eric",
        "🇺🇸 🚹 Liam": "am_liam",
        "🇺🇸 🚹 Onyx": "am_onyx",
        "🇺🇸 🚹 Santa": "am_santa",
        "🇺🇸 🚹 Adam": "am_adam",
    }
    shown_languages = "American English voices"
    if phonemize is not None:
        CHOICES.update(PHONEME_CHOICES)
        shown_languages += ", plus Chinese and Japanese voices that take their phonemes from `misaki`"

    BANNER_TEXT = f"""
    [***Kokoro*** **is an open-weight TTS model with 82 million parameters.**](https://huggingface.co/hexgrad/Kokoro-82M)
    This OpenVINO GenAI demo showcases {shown_languages}.
    """
    with gr.Blocks() as app:
        gr.Markdown(BANNER_TEXT, container=True)
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(
                    label="Input Text",
                    info="Long text is split into supported phoneme-length chunks automatically.",
                )
                voice = gr.Dropdown(
                    list(CHOICES.items()),
                    value="af_heart",
                    label="Voice",
                )
                speed = gr.Slider(minimum=0.5, maximum=2, value=1, step=0.1, label="Speed")
                with gr.Row():
                    generate_btn = gr.Button("Generate", variant="primary")
                    random_btn = gr.Button("🎲 Random Quote 💬", variant="secondary")
                out_audio = gr.Audio(label="Output Audio", interactive=False, autoplay=True)
        random_btn.click(fn=get_random_quote, inputs=[voice], outputs=[text])
        generate_btn.click(fn=generate, inputs=[text, voice, speed], outputs=[out_audio])

    return app
