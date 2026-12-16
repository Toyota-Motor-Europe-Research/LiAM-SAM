"""Regressions for checkpoint identity, class filtering and config precedence."""
from copy import deepcopy
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from liam_sam import inference
from liam_sam import build_sam


@pytest.fixture
def constructors(monkeypatch, tmp_path):
    calls = []
    class Detector:
        def __init__(self, **kwargs):
            calls.append(kwargs)
        def optimize_for_inference(self):
            calls.append("optimized")
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRBase=Detector, RFDETRSmall=Detector, RFDETRLarge=Detector))
    @wraps(build_sam.build_liam)
    def tracker(**kwargs):
        return SimpleNamespace(use_depth=False, config=kwargs)
    monkeypatch.setattr(build_sam, "build_liam", tracker)
    monkeypatch.setenv("LIAMSAM_RFDETR_CACHE_DIR", str(tmp_path / "cache"))
    sam = tmp_path / "sam.pt"
    sam.write_bytes(b"mock SAM checkpoint")
    return calls, sam


def config(sam, **kwargs):
    return {"sam2_checkpoint": str(sam), "device": "cpu", "tracked_classes": [1], **kwargs}


def test_custom_checkpoint_identity_head_and_input_immutability(constructors, tmp_path):
    calls, sam = constructors
    detector = tmp_path / "custom.pth"
    torch.save({"model": {"class_embed.bias": torch.zeros(1)}}, detector)
    settings = config(sam, detector_ckpt=str(detector), detector_num_classes=1, tracked_classes=[0])
    original = deepcopy(settings)
    first = inference.init_liam_sam(settings)
    second = inference.init_liam_sam(settings)
    assert settings == original
    assert calls[0]["pretrain_weights"] == str(detector)
    assert calls[0]["num_classes"] == 0
    assert first.config["tracked_classes"] == second.config["tracked_classes"] == [0]
    assert first.config["use_depth"] is False
    assert first.runtime_metadata["motion_history_mode"] == "bbox_history"


def test_hosted_class_filter_does_not_resize_head(constructors):
    calls, sam = constructors
    result = inference.init_liam_sam(config(sam, tracked_classes=[1, 3]))
    assert "num_classes" not in calls[0]
    assert result.config["tracked_classes"] == [1, 3]


def test_existing_official_named_checkpoint_uses_local_bytes(constructors, tmp_path, monkeypatch):
    calls, sam = constructors
    detector = tmp_path / "rf-detr-large.pth"
    torch.save({"model": {"class_embed.bias": torch.zeros(1)}}, detector)
    monkeypatch.chdir(tmp_path)
    inference.init_liam_sam(config(sam, detector_ckpt=detector.name, tracked_classes=[0]))
    assert calls[0]["pretrain_weights"] == str(detector)
    assert calls[0]["num_classes"] == 0
    assert Path.cwd() == tmp_path


@pytest.mark.parametrize("prefer_yml_conf", [True, False])
def test_factory_defaults_do_not_override_custom_yaml(constructors, tmp_path, prefer_yml_conf):
    calls, sam = constructors
    yaml = tmp_path / "tracker.yaml"
    yaml.write_text("device: cpu\nsam_resolution: 512\ndetector_resolution: 560\n"
                    "clear_old_state: false\nkeep_lowres_pred: true\n"
                    "store_lowres_pred_as_bool: true\n")
    result = inference.init_liam_sam({"conf_liam": str(yaml), "sam2_checkpoint": str(sam)},
                                    prefer_yml_conf=prefer_yml_conf)
    assert calls[0]["device"] == "cpu"
    assert calls[0]["resolution"] == 560
    assert result.config["image_size"] == 512
    assert result.config["clear_old_state"] is False
    assert result.config["keep_lowres_pred"] is True
    assert result.config["store_lowres_pred_as_bool"] is True


def test_detector_and_sam_resolution_are_independent(constructors):
    calls, sam = constructors
    result = inference.init_liam_sam(config(sam, detector_name="rf-detr-s", detector_resolution=512, sam_resolution=512))
    assert calls[0]["resolution"] == 512
    assert result.config["image_size"] == 512
    assert result.config["image_size_detector"] == 512


@pytest.mark.parametrize("options,match", [
    ({"detector_name": "rf-detr-s", "detector_resolution": 560}, "divisible by 32"),
    ({"sam_resolution": 500}, "divisible by 32"),
    ({"unknown_option": True}, "Unknown tracker"),
    ({"resolution": 1120, "detector_resolution": 560}, "Conflicting aliases"),
    ({"detector_num_classes": 1}, "custom checkpoint"),
    ({"tracked_classes": [-1]}, "nonnegative"),
    ({"detector_name": "unknown"}, "Unsupported detector"),
])
def test_invalid_overrides_fail_before_model_construction(constructors, options, match):
    calls, sam = constructors
    with pytest.raises(ValueError, match=match):
        inference.init_liam_sam(config(sam, **options))
    assert not calls


def test_custom_class_range_and_head_validation(constructors, tmp_path):
    calls, sam = constructors
    detector = tmp_path / "custom.pth"
    torch.save({"model": {"class_embed.bias": torch.zeros(1)}}, detector)
    with pytest.raises(ValueError, match="outside the detector head"):
        inference.init_liam_sam(config(sam, detector_ckpt=str(detector)))
    with pytest.raises(ValueError, match="differs from checkpoint"):
        inference.init_liam_sam(config(sam, detector_ckpt=str(detector), tracked_classes=[0], detector_num_classes=2))
    assert not calls


def test_checkpoint_alias_conflicts():
    with pytest.raises(ValueError, match="Conflicting"):
        inference._resolve_detector_ckpt({"detector_ckpt": "a", "rfdetr_ckpt": "b"})
