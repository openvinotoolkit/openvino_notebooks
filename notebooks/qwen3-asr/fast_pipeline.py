"""Direct OpenVINO inference for the Qwen3 forced aligner.

Compared to `OVModelForQwen3ASRForcedAligner`, all 800-frame attention windows of the audio go through the audio
encoder in a single batched request (instead of one request per window), tensors are passed without copies, and the
decoder is called directly. Frame selection follows `OVEncoder.chunked_forward` of Optimum Intel, so the results match.

The helper handles one audio at a time (batch size 1) and expects the 128 mel bins of the Qwen3 feature extractor.
"""

from pathlib import Path
from typing import Union

import numpy as np
import openvino as ov
import torch

CHUNK = 100  # mel frames per chunk
WINDOW = 800  # mel frames per attention window (8 chunks)
MEL_BINS = 128  # mel bins of the feature extractor
FRAMES_PER_CHUNK = 13  # encoder output frames per full chunk


def _post_cnn_length(length: int) -> int:
    """
    Number of encoder output frames produced for a chunk of mel frames.

    :param length: number of mel frames in the chunk
    :return: number of frames after the three stride-2 convolutions
    """
    for _ in range(3):
        length = (length - 1) // 2 + 1 if length > 0 else 0
    return length


class FastAlignerPipeline:
    def __init__(self, model_dir: Union[str, Path], device: str = "CPU") -> None:
        """
        Compile the audio encoder and the decoder of an exported forced aligner.

        :param model_dir: folder with `openvino_encoder_model.xml` and `openvino_decoder_model.xml`
        :param device: OpenVINO device name, for example "CPU", "GPU" or "AUTO"
        """
        core = ov.Core()
        model_dir = Path(model_dir)
        config = {"PERFORMANCE_HINT": "LATENCY"}
        encoder = core.read_model(model_dir / "openvino_encoder_model.xml")
        encoder.reshape({encoder.input(0): ov.PartialShape([-1, MEL_BINS, WINDOW])})
        self.encoder = core.compile_model(encoder, device, config).create_infer_request()
        self.decoder = core.compile_model(model_dir / "openvino_decoder_model.xml", device, config).create_infer_request()

    def encode(self, input_features: torch.Tensor, input_features_mask: torch.Tensor) -> np.ndarray:
        """
        Run the audio encoder over all attention windows of one audio in a single request.

        :param input_features: mel features of shape (1, 128, frames)
        :param input_features_mask: mask of shape (1, frames) with 1 for valid frames and 0 for padding
        :return: audio features of shape (1, audio tokens, hidden size)
        """
        assert input_features.shape[0] == 1 and input_features.shape[1] == MEL_BINS, "expected a single audio with 128 mel bins"
        mel = input_features[0].numpy()  # (mel bins, frames)
        frames = mel.shape[-1]
        windows = -(-frames // WINDOW)
        mel = np.pad(mel, ((0, 0), (0, windows * WINDOW - frames)))
        self.encoder.infer({0: np.ascontiguousarray(mel.reshape(MEL_BINS, windows, WINDOW).transpose(1, 0, 2))}, share_inputs=True)
        hidden = self.encoder.get_output_tensor(0).data.reshape(windows * WINDOW // CHUNK, FRAMES_PER_CHUNK, -1)
        # keep only the frames of the valid (non-padding) part of every chunk
        valid = np.clip(int(input_features_mask.sum()) - np.arange(len(hidden)) * CHUNK, 0, CHUNK)
        keep = np.array([_post_cnn_length(int(n)) for n in valid])
        return hidden[np.arange(FRAMES_PER_CHUNK)[None, :] < keep[:, None]][None]

    def __call__(self, input_ids: torch.Tensor, input_features: torch.Tensor, input_features_mask: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Compute the logits of the token classifier, like `OVModelForQwen3ASRForcedAligner(...).logits`.

        :param input_ids: token ids of the prompt of shape (1, tokens), without padding
        :param input_features: mel features of shape (1, 128, frames)
        :param input_features_mask: mask of shape (1, frames) with 1 for valid frames and 0 for padding
        :param kwargs: other processor outputs (for example `attention_mask`), ignored
        :return: logits of shape (1, tokens, number of classes)
        """
        audio_features = self.encode(input_features.cpu(), input_features_mask.cpu())
        self.decoder.infer({"input_ids": input_ids.cpu().numpy(), "encoder_hidden_states": audio_features}, share_inputs=True)
        return torch.from_numpy(self.decoder.get_output_tensor(0).data.copy())
