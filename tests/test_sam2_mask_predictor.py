import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("matplotlib")

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks" / "sam2-image-segmentation"
FAKE_SCORE = 0.75


@pytest.fixture
def helper(monkeypatch):
    # sam2 is not installed for tests, so stand in for the one function the helper imports
    amg = ModuleType("sam2.utils.amg")
    amg.calculate_stability_score = lambda masks, threshold, offset: torch.full(masks.shape[:2], FAKE_SCORE)
    for name, module in [("sam2", ModuleType("sam2")), ("sam2.utils", ModuleType("sam2.utils")), ("sam2.utils.amg", amg)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(NOTEBOOK_DIR))
    monkeypatch.delitem(sys.modules, "ov_sam2_helper", raising=False)
    import ov_sam2_helper

    return ov_sam2_helper


class FakeDecoder(torch.nn.Module):
    def forward(self, **kwargs):
        # 4x4 mask: top half is object (positive), bottom half is background (negative)
        masks = torch.full((1, 1, 4, 4), -5.0)
        masks[..., :2, :] = 5.0
        return masks, torch.tensor([[0.5]]), None, None


def run_predictor(helper, **options):
    prompt_encoder = SimpleNamespace(
        pe_layer=SimpleNamespace(_pe_encoding=lambda coords: torch.zeros(*coords.shape[:-1], 8)),
        num_point_embeddings=0,
        not_a_point_embed=torch.nn.Embedding(1, 8),
        no_mask_embed=torch.nn.Embedding(1, 8),
        get_dense_pe=lambda: None,
    )
    model = SimpleNamespace(sam_mask_decoder=FakeDecoder(), sam_prompt_encoder=prompt_encoder, image_size=8, mask_threshold=0.0)
    predictor = helper.SamImageMaskPredictionModel(model, multimask_output=False, **options)
    return predictor(torch.zeros(1, 8, 64, 64), torch.zeros(1, 2, 2), torch.ones(1, 2))


def test_stability_score_replaces_iou_prediction(helper):
    _, iou_pred, _ = run_predictor(helper, use_stability_score=True)

    assert iou_pred.item() == FAKE_SCORE


def test_extra_metrics_returns_stability_score_and_area(helper):
    upscaled_masks, low_res_masks, stability_scores, areas = run_predictor(helper, return_extra_metrics=True)

    assert upscaled_masks.shape == (1, 1, 8, 8)
    assert low_res_masks.shape == (1, 1, 4, 4)
    assert stability_scores.item() == FAKE_SCORE
    assert areas.item() == 32  # top half of the 8x8 mask
