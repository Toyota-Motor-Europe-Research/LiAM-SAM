"""Optional depth input, local loading and per-instance attention contracts."""
import builtins
import json
from functools import wraps
from types import SimpleNamespace
import sys

import pytest
import torch

from liam_sam import build_sam, inference
from liam_sam.depth import (DepthInputAdapter, configure_depth_sdpa,
                            load_depth_model, load_depth_config, local_depth_path, prepare_depth_rgb)


@pytest.fixture(autouse=True)
def forbid_cuda(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("CPU depth tests must not query CUDA")
    for name in ("is_available", "get_device_properties", "current_device", "device_count"):
        monkeypatch.setattr(torch.cuda, name, denied)


def test_unit_rgb_preserves_native_normalization_and_input():
    source = torch.tensor([0, 64, 255], dtype=torch.uint8).view(3, 1, 1)
    rgb = source.double() / 255.0
    before = rgb.clone()
    prepared = prepare_depth_rgb(rgb)
    assert prepared.dtype == torch.float32
    assert torch.equal(prepared, rgb.float() * 255.0)
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    torch.testing.assert_close((prepared / 255 - mean) / std,
                               (source.float() / 255 - mean) / std)
    assert torch.equal(before, rgb)


@pytest.mark.parametrize("rgb,error", [
    ([0, 1], TypeError),
    (torch.ones(1, 2, 2), ValueError),
    (torch.ones(3, 0, 2), ValueError),
    (torch.full((3, 1, 1), float("nan")), ValueError),
    (torch.full((3, 1, 1), float("inf")), ValueError),
    (torch.full((3, 1, 1), -1.), ValueError),
    (torch.full((3, 1, 1), 1.01), ValueError),
    (torch.ones(3, 1, 1, dtype=torch.uint8), TypeError),
])
def test_invalid_rgb_fails(rgb, error):
    with pytest.raises(error):
        prepare_depth_rgb(rgb)


def test_adapter_retains_camera_rays_and_normalization():
    class Probe(torch.nn.Module):
        def infer(self, rgb, **kwargs):
            return {"rgb": rgb, **kwargs}
    model = Probe()
    adapter = DepthInputAdapter(model).eval()
    rgb = torch.full((2, 3, 2, 2), .5)
    result = adapter.infer(rgb, camera="camera", rays="rays")
    assert result["camera"] == "camera" and result["rays"] == "rays"
    assert result["normalize"] is True and not model.training
    assert torch.equal(result["rgb"], rgb * 255)
    for call in (lambda: adapter.infer(rgb, normalize=False),
                 lambda: adapter.infer(rgb, None, None, False)):
        with pytest.raises(ValueError, match="normalize=True"):
            call()


@pytest.fixture
def depth_snapshot(tmp_path):
    path = tmp_path / "depth"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model": {"pixel_encoder": {
        "name": "dinov2_vitl14", "pretrained": None}}, "training": {}, "data": {}}))
    (path / "model.safetensors").write_bytes(b"stub")
    return path


@pytest.fixture
def fake_unik(monkeypatch):
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.))
        def forward(self, x):
            return x * self.scale
    class MemEffAttention(Attention):
        def forward(self, x, attn_bias=None):
            raise AssertionError("Unselected optional backend")
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = MemEffAttention()
    calls = []
    class UniK3D:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            calls.append((args, kwargs))
            return Model()
    monkeypatch.setitem(sys.modules, "unik3d.models", SimpleNamespace(UniK3D=UniK3D))
    monkeypatch.setitem(sys.modules, "unik3d.models.metadinov2.attention",
                        SimpleNamespace(Attention=Attention, MemEffAttention=MemEffAttention))
    return Model, calls


def test_sdpa_binding_preserves_parameters_and_other_instances(fake_unik):
    Model, _ = fake_unik
    model, untouched = Model(), Model()
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    parameter_ids = [id(value) for value in model.parameters()]
    assert configure_depth_sdpa(model) == 1
    assert torch.equal(model.attention(torch.tensor([3.])), torch.tensor([6.]))
    assert [id(value) for value in model.parameters()] == parameter_ids
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    with pytest.raises(AssertionError, match="Unselected"):
        untouched.attention(torch.tensor([3.]))
    with pytest.raises(ValueError, match="dense tensors"):
        model.attention(torch.tensor([3.]), attn_bias=True)
    with pytest.raises(ValueError, match="Unsupported"):
        configure_depth_sdpa(torch.nn.Linear(2, 2))


def test_local_loader_is_strict_offline_and_records_contract(fake_unik, depth_snapshot):
    _, calls = fake_unik
    wrapper = load_depth_model(depth_snapshot)
    assert calls == [((str(depth_snapshot),), {"local_files_only": True, "strict": True,
        "map_location": "cpu", "config": load_depth_config(depth_snapshot)})]
    assert not wrapper.training and not wrapper.model.training
    assert wrapper.runtime_metadata["attention_backend"] == "torch_sdpa"
    assert wrapper.runtime_metadata["input_preprocessing"] == "unit_rgb_to_float32_byte_rgb_v1"


def test_missing_local_files_fail_before_optional_import(monkeypatch, tmp_path):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith("unik3d"):
            raise AssertionError("Optional import before local validation")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ValueError, match="depth_model_path"):
        load_depth_model(None)
    with pytest.raises(FileNotFoundError, match="config.json"):
        local_depth_path(tmp_path)


@pytest.mark.parametrize("change", ["nested_config", "missing_pretrained", "empty_pretrained",
                                   "remote_pretrained", "data_override", "other_encoder"])
def test_depth_rejects_constructor_download_paths_before_optional_import(depth_snapshot, monkeypatch, change):
    config = load_depth_config(depth_snapshot)
    encoder = config["model"]["pixel_encoder"]
    if change == "nested_config":
        config["config"] = {}
    elif change == "missing_pretrained":
        del encoder["pretrained"]
    elif change == "empty_pretrained":
        encoder["pretrained"] = ""
    elif change == "remote_pretrained":
        encoder["pretrained"] = "https://example.invalid/backbone.pt"
    elif change == "data_override":
        config["data"]["pretrained"] = ""
    else:
        encoder["name"] = "convnext_large"
    (depth_snapshot / "config.json").write_text(json.dumps(config))
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith("unik3d"):
            raise AssertionError("Invalid snapshot attempted optional import")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ValueError):
        load_depth_model(depth_snapshot)


def test_factory_depth_is_explicit_and_no_depth_stays_optional(monkeypatch, tmp_path, depth_snapshot):
    calls = []
    class Detector:
        def __init__(self, **kwargs):
            calls.append(kwargs)
        def optimize_for_inference(self):
            pass
    class Predictor:
        def __init__(self, **kwargs):
            self.use_depth = kwargs.get("use_depth", False)
        def set_depth_module(self, model):
            self.depth_module = model
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRLarge=Detector))
    @wraps(build_sam.build_liam)
    def tracker(**kwargs):
        return Predictor(**kwargs)
    monkeypatch.setattr(build_sam, "build_liam", tracker)
    monkeypatch.setenv("LIAMSAM_RFDETR_CACHE_DIR", str(tmp_path / "cache"))
    sam = tmp_path / "sam.pt"
    sam.write_bytes(b"stub")
    base = {"sam2_checkpoint": str(sam), "device": "cpu"}
    with pytest.raises(ValueError, match="depth_model_path"):
        inference.init_liam_sam({**base, "use_depth": True}, prefer_yml_conf=False)
    with pytest.raises(ValueError, match="disabled"):
        inference.init_liam_sam({**base, "depth_model_path": str(depth_snapshot)})
    assert not calls
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith("unik3d"):
            raise AssertionError("No-depth attempted optional import")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    plain = inference.init_liam_sam(base)
    assert plain.runtime_metadata["motion_history_mode"] == "bbox_history"
    assert "depth" not in plain.runtime_metadata
    from liam_sam import depth
    marker = SimpleNamespace(runtime_metadata={"attention_backend": "test"})
    paths = []
    monkeypatch.setattr(depth, "load_depth_model", lambda path: paths.append(path) or marker)
    enabled = inference.init_liam_sam({**base, "use_depth": True, "depth_model_path": str(depth_snapshot)}, prefer_yml_conf=False)
    assert paths == [depth_snapshot]
    assert enabled.depth_module is marker
    assert enabled.runtime_metadata["depth"] == marker.runtime_metadata


def test_live_depth_cli_plumbing_and_disabled_path_rejection(depth_snapshot):
    from liam_sam.live.cli import build_tracker_conf, parse_args
    args = parse_args(["--liam-override", "use_depth=true", "--depth-model-path", str(depth_snapshot)])
    config = build_tracker_conf(args)
    assert config["depth_model_path"] == str(depth_snapshot)
    assert config["use_depth"] is True
    with pytest.raises(SystemExit):
        parse_args(["--liam-override", "use_depth=true"])
    with pytest.raises(SystemExit):
        parse_args(["--depth-model-path", str(depth_snapshot)])
