"""Direct OpenVINO inference for the Qwen3 forced aligner.

Compared to `OVModelForQwen3ASRForcedAligner`, all 800-frame attention windows of the audio go through the audio
encoder in a single batched request (instead of one request per window), tensors are passed without copies, and the
decoder is called directly. Frame selection follows `OVEncoder.chunked_forward` of Optimum Intel, so the results match.
"""

from pathlib import Path

import numpy as np
import openvino as ov
import torch

CHUNK = 100  # mel frames per chunk
WINDOW = 800  # mel frames per attention window (8 chunks)
FRAMES_PER_CHUNK = 13  # encoder output frames per full chunk


def _post_cnn_length(length):
    for _ in range(3):  # three stride-2 convolutions
        length = (length - 1) // 2 + 1 if length > 0 else 0
    return length


class FastAlignerPipeline:
    def __init__(self, model_dir, device="CPU"):
        core = ov.Core()
        model_dir = Path(model_dir)
        config = {"PERFORMANCE_HINT": "LATENCY"}
        encoder = core.read_model(model_dir / "openvino_encoder_model.xml")
        encoder.reshape({encoder.input(0): ov.PartialShape([-1, 128, WINDOW])})
        self.encoder = core.compile_model(encoder, device, config).create_infer_request()
        self.decoder = core.compile_model(model_dir / "openvino_decoder_model.xml", device, config).create_infer_request()

    def encode(self, input_features, input_features_mask):
        mel = input_features[0].numpy()  # (mel bins, frames)
        frames = mel.shape[-1]
        windows = -(-frames // WINDOW)
        mel = np.pad(mel, ((0, 0), (0, windows * WINDOW - frames)))
        self.encoder.infer({0: np.ascontiguousarray(mel.reshape(128, windows, WINDOW).transpose(1, 0, 2))}, share_inputs=True)
        hidden = self.encoder.get_output_tensor(0).data.reshape(windows * WINDOW // CHUNK, FRAMES_PER_CHUNK, -1)
        # keep only the frames of the valid (non-padding) part of every chunk
        valid = np.clip(int(input_features_mask.sum()) - np.arange(len(hidden)) * CHUNK, 0, CHUNK)
        keep = np.array([_post_cnn_length(int(n)) for n in valid])
        return hidden[np.arange(FRAMES_PER_CHUNK)[None, :] < keep[:, None]][None]

    def __call__(self, input_ids, input_features, input_features_mask, **kwargs):
        """Returns the logits of the token classifier, like `OVModelForQwen3ASRForcedAligner(...).logits`."""
        audio_features = self.encode(input_features.cpu(), input_features_mask.cpu())
        self.decoder.infer({"input_ids": input_ids.cpu().numpy(), "encoder_hidden_states": audio_features}, share_inputs=True)
        return torch.from_numpy(self.decoder.get_output_tensor(0).data.copy())
