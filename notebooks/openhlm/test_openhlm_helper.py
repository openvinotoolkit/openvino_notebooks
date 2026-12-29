from types import SimpleNamespace

import numpy as np
import openvino as ov
import pytest
import torch

from openhlm_helper import Denoise, OpenHLMOpenVINO, Prefix, example_inputs, keep_sensitive_ops_fp32, run_openvino


class FakeCache:
    def __init__(self, positions):
        self.positions = positions

    def to_legacy_cache(self):
        return ((self.positions, self.positions),)


class FakeExpert(torch.nn.Module):
    def forward(self, *, position_ids, **kwargs):
        return None, FakeCache(position_ids.float())


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = FakeExpert()

    def embed_prefix(self, images, image_masks, tokens, token_mask):
        padding = torch.cat([torch.stack(image_masks, dim=1), token_mask], dim=1)
        return tokens, padding, torch.zeros_like(padding)

    def _prepare_attention_masks_4d(self, mask):
        return mask


def test_prefix_positions_do_not_overflow_int8():
    wrapper = Prefix(FakeModel()).eval()
    images = torch.zeros((1, 3, 3, 1, 1))
    image_masks = torch.tensor([[1, 0, 1]], dtype=torch.int32)
    tokens = torch.zeros((1, 260), dtype=torch.int64)
    token_mask = torch.ones((1, 260), dtype=torch.int32)
    token_mask[0, 10] = 0
    inputs = (images, image_masks, tokens, token_mask)
    expected = wrapper(*inputs)

    graph = ov.convert_model(wrapper, example_input=inputs)
    compiled = ov.Core().compile_model(graph, "CPU")
    actual = compiled([value.numpy() for value in inputs])

    assert expected[1][0, -1].item() > 127
    np.testing.assert_array_equal(actual[compiled.output(1)], expected[1].numpy())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_denoiser_cache_retains_expert_precision(dtype):
    class FakeDenoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            projection = torch.nn.Linear(1, 1, dtype=dtype)
            layer = SimpleNamespace(self_attn=SimpleNamespace(k_proj=projection))
            expert = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
            self.paligemma_with_expert = SimpleNamespace(gemma_expert=expert)

        def denoise_step(self, state, padding, cache, actions, time):
            return cache[0]

    cache_tensors = (torch.full((1, 1, 2, 1), 1.001), torch.full((1, 1, 2, 1), -0.999))
    cache = Denoise(FakeDenoiser())(torch.ones((1, 2)), torch.zeros((1, 1, 1)), torch.ones(1), *cache_tensors)
    for actual, expected in zip(cache, cache_tensors):
        torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)


def test_sampling_requires_positive_steps():
    with pytest.raises(ValueError, match="num_steps must be positive"):
        run_openvino(".", (), num_steps=0)


def test_compiled_gpu_models_are_reused_without_stale_inputs(monkeypatch):
    class Port:
        def __init__(self, shape):
            self.shape = shape

        def get_shape(self):
            return self.shape

    class Graph:
        def __init__(self, name):
            self.name = name
            self.outputs = [Port((1, 2)), Port((1, 1, 2, 2)), Port((1, 1, 2, 2))]

        def input(self, index):
            return index

        def reshape(self, shapes):
            self.shapes = shapes

    class Compiled:
        def __init__(self, graph):
            self.name = graph.name
            self.outputs = graph.outputs
            self.calls = 0

        def get_property(self, name):
            assert name == "EXECUTION_DEVICES"
            return ["GPU.0"]

        def output(self, index):
            return self.outputs[index]

        def __call__(self, inputs):
            self.calls += 1
            if self.name == "prefix.xml":
                mask = np.array([[inputs[1][0, 0], 1]], dtype=np.int32)
                return {self.outputs[0]: mask, self.outputs[1]: np.zeros((1,)), self.outputs[2]: np.zeros((1,))}
            return {self.outputs[0]: np.full((1, 50, 34), inputs[0][0, 0], dtype=np.float32)}

    class Core:
        def __init__(self):
            self.compilations = []

        def read_model(self, path):
            return Graph(path.name)

        def compile_model(self, graph, device, options):
            self.compilations.append((graph.name, device, options))
            return Compiled(graph)

    core = Core()
    monkeypatch.setattr("openhlm_helper.ov.Core", lambda: core)
    runner = OpenHLMOpenVINO(".", device="GPU")
    inputs = list(example_inputs())
    first = runner.infer(inputs, num_steps=2)
    inputs[1][0, 0] = 0
    second = runner.infer(inputs, num_steps=2)

    assert [(device, options) for _, device, options in core.compilations] == [
        ("GPU", {"INFERENCE_PRECISION_HINT": "f32"}),
        ("GPU", {"INFERENCE_PRECISION_HINT": "f32"}),
    ]
    assert runner.execution_devices == {"prefix": ["GPU.0"], "denoiser": ["GPU.0"]}
    assert runner.prefix.calls == 2 and runner.denoiser.calls == 4
    np.testing.assert_allclose(first, inputs[4].numpy() - 1, atol=1e-6)
    np.testing.assert_array_equal(second, inputs[4].numpy())
    OpenHLMOpenVINO(".", device="GPU", precision_hint="f16")
    assert all(options == {"INFERENCE_PRECISION_HINT": "f16"} for _, _, options in core.compilations[-2:])

    attempts = []

    def reject_gpu(graph, device, options):
        attempts.append(device)
        raise RuntimeError("GPU unavailable")

    core.compile_model = reject_gpu
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        OpenHLMOpenVINO(".", device="GPU")
    assert attempts == ["GPU"]


def test_invalid_precision_fails_before_loading_models():
    with pytest.raises(ValueError, match="precision_hint"):
        OpenHLMOpenVINO(".", device="GPU", precision_hint="bf16")


def test_mixed_precision_keeps_sinusoids_and_norms_in_fp32():
    import openvino.opset16 as opset

    time = opset.parameter([1], ov.Type.f32, name="time")
    hidden = opset.parameter([1, 4, 8], ov.Type.f32, name="hidden")
    frequencies = opset.constant(np.linspace(1.0, 1000.0, 4).reshape(1, 4))
    phase = opset.multiply(opset.convert(opset.unsqueeze(time, 1), ov.Type.f64), frequencies)
    embedding = opset.convert(opset.concat([opset.sin(phase), opset.cos(phase)], axis=1), ov.Type.f32)
    square = opset.power(hidden, opset.constant(np.float32(2)))
    weights = opset.constant(np.random.default_rng(0).normal(size=(8, 8)).astype(np.float32))
    projected = opset.matmul(opset.add(square, opset.unsqueeze(embedding, 1)), weights, False, False)
    graph = ov.Model([projected], [time, hidden])
    inputs = [np.array([0.7], np.float32), np.random.default_rng(1).normal(size=(1, 4, 8)).astype(np.float32)]
    expected = ov.Core().compile_model(graph, "CPU")(inputs)[0]

    keep_sensitive_ops_fp32(graph)

    ops = graph.get_ordered_ops()
    assert not [op for op in ops if op.get_type_name() in {"Power", "Sin"} and op.get_output_element_type(0) != ov.Type.f32]
    marked = {op.get_type_name() for op in ops if "precise_0" in op.get_rt_info()}
    assert {"Sin", "Cos", "Multiply", "Add"} <= marked
    assert "MatMul" not in marked and "Power" not in {op.get_type_name() for op in ops}
    np.testing.assert_allclose(ov.Core().compile_model(graph, "CPU")(inputs)[0], expected, rtol=1e-5, atol=1e-4)


def _write_tiny_export(directory):
    import openvino.opset16 as opset

    rng = np.random.default_rng(0)

    def weight(*shape):
        return opset.constant(rng.normal(size=shape).astype(np.float32))

    ids = opset.parameter([1, 4], ov.Type.i64, name="ids")
    embedded = opset.gather(weight(300, 64), ids, opset.constant(0))
    embedded.set_friendly_name("model.language_model.embed_tokens/Gather")
    hidden = embedded
    for name in ("layers.0.self_attn.q_proj", "layers.0.input_layernorm.dense", "layers.0.mlp.up_proj"):
        hidden = opset.matmul(hidden, weight(64, 64), False, False, name=name + "/MatMul")
    directory.mkdir()
    for name in ("prefix", "denoiser"):
        ov.save_model(ov.Model([hidden], [ids]), directory / f"{name}.xml", compress_to_fp16=False)
    return np.array([[3, 17, 299, 5]], np.int64)


def _constant_types(path):
    graph = ov.Core().read_model(path)
    return {
        node.friendly_name: node.get_output_element_type(0).get_type_name()
        for node in graph.get_ordered_ops()
        if node.get_type_name() == "Constant" and node.get_output_size() and int(np.prod(node.get_output_shape(0))) > 1000
    }, graph


def test_int8_compression_keeps_sensitive_weight_groups_in_fp16(tmp_path):
    from openhlm_helper import compress_weights_int8

    ids = _write_tiny_export(tmp_path / "fp32")
    expected = ov.Core().compile_model(tmp_path / "fp32" / "prefix.xml", "CPU")([ids])[0]

    compress_weights_int8(tmp_path / "fp32", tmp_path / "hybrid", keep_fp16=("token_embedding", "adarms_modulation"))
    types, graph = _constant_types(tmp_path / "hybrid" / "prefix.xml")
    assert sorted(types.values()) == ["f16", "f16", "i8", "i8"]
    actual = ov.Core().compile_model(graph, "CPU")([ids])[0]
    assert np.abs(actual - expected).max() < 0.05 * np.abs(expected).max()

    compress_weights_int8(tmp_path / "fp32", tmp_path / "all", keep_fp16=())
    assert set(_constant_types(tmp_path / "all" / "prefix.xml")[0].values()) == {"i8"}

    with pytest.raises(ValueError, match="Unknown weight groups"):
        compress_weights_int8(tmp_path / "fp32", tmp_path / "bad", keep_fp16=("lm_head",))


def test_failed_export_leaves_no_completion_marker(tmp_path):
    from openhlm_helper import compress_weights_int8

    _write_tiny_export(tmp_path / "fp32")
    with pytest.raises(RuntimeError, match="No weights matched"):
        compress_weights_int8(tmp_path / "fp32", tmp_path / "int8", keep_fp16=("language_attention",))
    assert list((tmp_path / "int8").iterdir()) == []

    compress_weights_int8(tmp_path / "fp32", tmp_path / "int8", keep_fp16=("token_embedding",))
    assert sorted(path.name for path in (tmp_path / "int8").iterdir()) == ["denoiser.bin", "denoiser.xml", "prefix.bin", "prefix.xml"]
