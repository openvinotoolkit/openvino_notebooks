from pathlib import Path
import re
import statistics
import time
from typing import Any, Optional, Sequence, Union

import librosa
import numpy as np
from transformers.generation.streamers import BaseStreamer


class _FirstTokenStreamer(BaseStreamer):
    """Record the timestamp of the first generated token, skipping the initial prompt call."""

    def __init__(self):
        self._seen_prompt = False
        self.first_token_time: Optional[float] = None
        self.generated_tokens = 0

    def put(self, value):
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()
        self.generated_tokens += int(value.numel()) if hasattr(value, "numel") else 1

    def end(self):
        pass


def normalize_text(text: str) -> list[str]:
    """Lowercase text, replace punctuation (except intra-word apostrophes) with spaces, and split into words."""
    text = text.lower()
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    text = re.sub(r"[^\w\s']", " ", text)
    return text.split()


def compute_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute word error rate (WER) using word-level Levenshtein distance.

    Note: whitespace-delimited WER is intended for space-separated languages such as English.
    For languages without word spaces (such as Chinese or Japanese), character error rate (CER) is usually preferred.
    """
    ref_words = normalize_text(reference)
    hyp_words = normalize_text(hypothesis)

    n_ref = len(ref_words)
    n_hyp = len(hyp_words)
    if n_ref == 0:
        return {
            "wer": 0.0 if n_hyp == 0 else 1.0,
            "edits": n_hyp,
            "ref_words": 0,
            "hyp_words": n_hyp,
        }

    prev_row = list(range(n_hyp + 1))
    for i, ref_word in enumerate(ref_words, start=1):
        curr_row = [i] + [0] * n_hyp
        for j, hyp_word in enumerate(hyp_words, start=1):
            cost = 0 if ref_word == hyp_word else 1
            curr_row[j] = min(
                prev_row[j] + 1,
                curr_row[j - 1] + 1,
                prev_row[j - 1] + cost,
            )
        prev_row = curr_row

    edits = prev_row[n_hyp]
    return {
        "wer": edits / n_ref,
        "edits": edits,
        "ref_words": n_ref,
        "hyp_words": n_hyp,
    }


def _load_audio_16k(audio: Union[str, Path, np.ndarray], sr: int = 16000) -> np.ndarray:
    """Load an audio path or resample a 1D waveform to 16 kHz mono float32."""
    if isinstance(audio, (str, Path)):
        wav, _ = librosa.load(audio, sr=16000, mono=True)
        return np.asarray(wav, dtype=np.float32)

    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1, dtype=np.float32)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav


def transcribe_with_metrics(
    model,
    processor,
    audio: Union[str, Path, np.ndarray],
    sr: int = 16000,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Transcribe a single audio clip and measure TTFT and RTF.

    The timer starts right before ``model.generate()``, so TTFT includes the audio encoder,
    prompt prefill, and first decode step. When ``language`` is None, Qwen3-ASR generates
    a short ``language <Name><asr_text>`` prefix before the transcript text; passing an
    explicit ``language`` pre-fills that prefix so token 1 is already transcript text.
    """
    wav = _load_audio_16k(audio, sr=sr)
    audio_duration = len(wav) / 16000.0

    inputs = processor.apply_transcription_request(audio=wav, language=language, prompt=prompt)
    inputs = inputs.to(model.device)

    streamer = _FirstTokenStreamer()
    t_start = time.perf_counter()
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, streamer=streamer)
    t_end = time.perf_counter()

    total_time = t_end - t_start
    ttft = (streamer.first_token_time - t_start) if streamer.first_token_time is not None else total_time
    rtf = total_time / audio_duration if audio_duration > 0 else float("inf")

    generated_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
    parsed = processor.decode(generated_ids, return_format="parsed")[0]
    detected_language = parsed.get("language", "") or (language or "")
    transcription = parsed.get("transcription", "") or ""

    return {
        "transcription": transcription,
        "language": detected_language,
        "audio_duration_s": audio_duration,
        "inference_time_s": total_time,
        "ttft_s": ttft,
        "rtf": rtf,
        "generated_tokens": streamer.generated_tokens,
    }


def evaluate_samples(
    model,
    processor,
    samples: Sequence[dict[str, Any]],
    language: Optional[str] = None,
    max_new_tokens: int = 256,
    warmup: bool = True,
) -> dict[str, Any]:
    """Evaluate WER, RTF, and TTFT across a list of audio samples.

    Each item in ``samples`` is a dict with:
        - ``audio``: path to an audio file or a 1D waveform array
        - ``reference`` (optional): ground-truth transcript for WER
        - ``name`` (optional): display label
        - ``prompt`` (optional): context string passed to ``apply_transcription_request``
        - ``language`` (optional): per-sample language override
        - ``sr`` (optional): sample rate when ``audio`` is an array (default 16000)
    """
    if not samples:
        raise ValueError("samples must contain at least one entry.")

    if warmup:
        first = samples[0]
        transcribe_with_metrics(
            model=model,
            processor=processor,
            audio=first["audio"],
            sr=first.get("sr", 16000),
            language=first.get("language", language),
            prompt=first.get("prompt"),
            max_new_tokens=max_new_tokens,
        )

    per_sample = []
    total_audio = 0.0
    total_time = 0.0
    total_edits = 0
    total_ref_words = 0
    has_references = False

    for idx, sample in enumerate(samples):
        audio = sample["audio"]
        default_name = Path(audio).name if isinstance(audio, (str, Path)) else f"sample_{idx}"
        name = sample.get("name", default_name)
        reference = sample.get("reference")

        result = transcribe_with_metrics(
            model=model,
            processor=processor,
            audio=audio,
            sr=sample.get("sr", 16000),
            language=sample.get("language", language),
            prompt=sample.get("prompt"),
            max_new_tokens=max_new_tokens,
        )
        result["name"] = name
        result["reference"] = reference

        if reference is not None:
            has_references = True
            wer_info = compute_wer(reference, result["transcription"])
            result["wer"] = wer_info["wer"]
            result["edits"] = wer_info["edits"]
            result["ref_words"] = wer_info["ref_words"]
            total_edits += wer_info["edits"]
            total_ref_words += wer_info["ref_words"]
        else:
            result["wer"] = None
            result["edits"] = None
            result["ref_words"] = None

        total_audio += result["audio_duration_s"]
        total_time += result["inference_time_s"]
        per_sample.append(result)

    ttfts = [item["ttft_s"] for item in per_sample]
    rtfs = [item["rtf"] for item in per_sample]

    if has_references:
        if total_ref_words > 0:
            corpus_wer: Optional[float] = total_edits / total_ref_words
        else:
            corpus_wer = 0.0 if total_edits == 0 else 1.0
    else:
        corpus_wer = None

    summary = {
        "num_samples": len(per_sample),
        "total_audio_duration_s": total_audio,
        "total_inference_time_s": total_time,
        "overall_rtf": total_time / total_audio if total_audio > 0 else float("inf"),
        "mean_rtf": statistics.mean(rtfs),
        "mean_ttft_s": statistics.mean(ttfts),
        "median_ttft_s": statistics.median(ttfts),
        "corpus_wer": corpus_wer,
        "total_edits": total_edits if has_references else None,
        "total_ref_words": total_ref_words if has_references else None,
    }
    return {"samples": per_sample, "summary": summary}


def format_metrics_report(results: dict[str, Any]) -> str:
    """Format per-sample and aggregate WER, RTF, and TTFT metrics as a readable text table."""
    rows = results["samples"]
    summary = results["summary"]

    name_width = max(len("Sample"), *(len(str(row["name"])) for row in rows))
    header = f"{'Sample':<{name_width}}  {'Audio (s)':>9}  {'TTFT (ms)':>9}  {'Time (s)':>8}  {'RTF':>6}  {'WER':>8}"
    sep = "-" * len(header)
    lines = [header, sep]

    for row in rows:
        wer_str = f"{row['wer'] * 100:6.2f}%" if row["wer"] is not None else "    n/a"
        lines.append(
            f"{row['name']:<{name_width}}  "
            f"{row['audio_duration_s']:9.2f}  "
            f"{row['ttft_s'] * 1000:9.1f}  "
            f"{row['inference_time_s']:8.2f}  "
            f"{row['rtf']:6.3f}  "
            f"{wer_str:>8}"
        )

    lines.append(sep)
    if summary["corpus_wer"] is not None:
        lines.append(f"Corpus WER  : {summary['corpus_wer'] * 100:.2f}% ({summary['total_edits']} edits / {summary['total_ref_words']} ref words)")
    else:
        lines.append("Corpus WER  : n/a (no references provided)")
    lines.append(f"Overall RTF : {summary['overall_rtf']:.3f} (mean {summary['mean_rtf']:.3f}, lower is faster)")
    lines.append(f"TTFT        : mean {summary['mean_ttft_s'] * 1000:.1f} ms, median {summary['median_ttft_s'] * 1000:.1f} ms")
    return "\n".join(lines)
